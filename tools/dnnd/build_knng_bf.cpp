// Copyright 2024 Lawrence Livermore National Security, LLC and other
// saltatlas Project Developers. See the top-level COPYRIGHT file for details.
//
// SPDX-License-Identifier: MIT

/// \brief Build an exact k-NN graph for a sample of the input points.
/// Each sampled point is sent to every rank. Ranks search their local points,
/// and the sample's owner merges those partial results into its final list.

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <boost/unordered/unordered_node_map.hpp>
#include <ygm/comm.hpp>

#include <saltatlas/common/detail/neighbor.hpp>
#include <saltatlas/dnnd/dnnd.hpp>

using id_t           = uint32_t;
using dist_t         = float;
using feature_elem_t = float;

class knn_heap_t {
 public:
  using neighbor_t = saltatlas::detail::neighbor<id_t, dist_t>;

  // Each point ID occurs once in a local scan and belongs to only one rank,
  // so neither the local nor the merged heap needs duplicate tracking.
  explicit knn_heap_t(std::size_t k) : k_(k) { neighbors_.reserve(k); }

  void try_add(id_t id, dist_t distance) {
    if (neighbors_.size() < k_) {
      neighbors_.emplace_back(id, distance);
      std::push_heap(neighbors_.begin(), neighbors_.end());
    } else if (distance < neighbors_.front().distance) {
      std::pop_heap(neighbors_.begin(), neighbors_.end());
      neighbors_.back() = neighbor_t(id, distance);
      std::push_heap(neighbors_.begin(), neighbors_.end());
    }
  }

  /// \brief Get the current neighbors without modifying the heap.
  /// \return A const reference to the current neighbors, which is not sorted.
  const std::vector<neighbor_t>& get_neighbors() const { return neighbors_; }

  std::vector<neighbor_t> extract_neighbors() const {
    auto sorted = neighbors_;
    std::sort(sorted.begin(), sorted.end());
    return sorted;
  }

 private:
  std::size_t             k_;
  std::vector<neighbor_t> neighbors_;
};

using heap_knng_t = boost::unordered_node_map<id_t, knn_heap_t>;
using knng_t      = saltatlas::dndetail::nn_index<id_t, dist_t>;
using distance_fn_t =
    saltatlas::distance::distance_function_type<std::span<const feature_elem_t>,
                                                dist_t>;
using partitioner_t  = std::function<int(const id_t&)>;
using steady_clock_t = std::chrono::steady_clock;

void show_elapsed(std::string_view stage, steady_clock_t::time_point start,
                  ygm::comm& comm) {
  const auto local_seconds =
      std::chrono::duration<double>(steady_clock_t::now() - start).count();
  const auto seconds = ygm::max(local_seconds, comm);
  comm.cout0() << stage << " elapsed (s): " << seconds << std::endl;
}

struct dence_pstore_t {
  size_t                                dims;
  std::vector<id_t>                     index_to_id;
  std::unordered_map<id_t, std::size_t> id_to_index;
  std::vector<feature_elem_t>           points;
};

struct options {
  std::filesystem::path        dataset_path;
  std::string                  file_format{"wsv"};
  std::string                  distance_name{"l2"};
  std::size_t                  batch_size{1ULL << 10};
  std::size_t                  n_samples{10};
  std::size_t                  knng_k{10};
  std::size_t                  start_batch{1};
  std::optional<std::size_t>   end_batch;
  bool                         start_specified{false};
  std::optional<std::uint32_t> random_seed;
  std::filesystem::path        output_knng_dir_path;
  bool                         verbose{false};
};

bool parse_positive_size(const char* value, std::size_t& result) {
  const std::string_view text(value);
  std::size_t            parsed{};
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (error != std::errc{} || end != text.data() + text.size() || parsed == 0)
    return false;
  result = parsed;
  return true;
}

bool parse_seed(const char* value, std::uint32_t& result) {
  const std::string_view text(value);
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), result);
  return error == std::errc{} && end == text.data() + text.size();
}

bool parse_options(int argc, char** argv, options& opt, bool& help,
                   std::string& error) {
  // YGM may consume its own arguments before this parser runs.
  ::optind = 1;
  ::opterr = 0;
  help     = false;

  int c;
  while ((c = ::getopt(argc, argv, ":d:p:f:n:b:k:o:s:e:r:vh")) != -1) {
    switch (c) {
      case 'd':
        opt.dataset_path = optarg;
        break;
      case 'p':
        opt.file_format = optarg;
        break;
      case 'f':
        opt.distance_name = optarg;
        break;
      case 'n':
        if (!parse_positive_size(optarg, opt.n_samples))
          error = "-n requires a positive integer";
        break;
      case 'b':
        if (!parse_positive_size(optarg, opt.batch_size))
          error = "-b requires a positive integer";
        break;
      case 'k':
        if (!parse_positive_size(optarg, opt.knng_k))
          error = "-k requires a positive integer";
        break;
      case 'o':
        opt.output_knng_dir_path = optarg;
        break;
      case 's':
        if (!parse_positive_size(optarg, opt.start_batch))
          error = "-s requires a positive batch number";
        opt.start_specified = true;
        break;
      case 'e': {
        std::size_t end_batch{};
        if (!parse_positive_size(optarg, end_batch))
          error = "-e requires a positive batch number";
        else
          opt.end_batch = end_batch;
        break;
      }
      case 'r': {
        std::uint32_t seed{};
        if (!parse_seed(optarg, seed))
          error = "-r requires an unsigned 32-bit integer";
        else
          opt.random_seed = seed;
        break;
      }
      case 'v':
        opt.verbose = true;
        break;
      case 'h':
        help = true;
        return true;
      case ':':
        error = std::string("Missing value for -") + char(optopt);
        return false;
      default:
        error = std::string("Unknown option -") + char(optopt);
        return false;
    }
    if (!error.empty()) return false;
  }

  if (opt.dataset_path.empty() || opt.output_knng_dir_path.empty()) {
    error = "An output directory and a dataset path are required";
    return false;
  }

  if (opt.end_batch && *opt.end_batch < opt.start_batch) {
    error = "End batch must be greater than or equal to start batch";
    return false;
  }

  if (saltatlas::distance::convert_to_distance_id(opt.distance_name) ==
      saltatlas::distance::id::invalid) {
    error = "Unsupported distance function: " + opt.distance_name;
    return false;
  }

  return true;
}

template <typename Stream>
void show_help(const char* program, Stream& out) {
  out << "Usage: " << program
      << " -d <dataset_path> -o <output_dir> [-p format] [-f distance] [-n "
         "samples]"
         " [-b batch_size] [-k neighbors] [-r seed] [-s batch_no]"
         " [-e batch_no] [-v] \n"
         "  -d  Dataset path; path to a dataset file or directory\n"
         "  -p  Input format (wsv, tsv, wsv-id, tsv-id, csv, csv-id, bin-id); "
         "default wsv\n"
         "  -f  Distance function; default l2\n"
         "  -n  Global number of points to sample; default 10\n"
         "  -b  Global sample batch size; default 1024\n"
         "  -k  Neighbors per sampled point; default 10\n"
         "  -o  Output directory for knng-<rank>-<batch-no>.txt files\n"
         "  -s  Start at this one-based batch number; requires -r\n"
         "  -e  Stop after this one-based batch number (inclusive); "
         "default is the last batch\n"
         "  -r  Random seed (0 to 4294967295); printed on a fresh run. "
         "Use the same input, options, and rank count when restarting\n"
         "  -v  Verbose point reader output\n"
         "  -h  Show this help\n";
}

struct sample_plan {
  // All ranks use this same shuffled order to form batches.
  std::vector<id_t> global_ids;
};

sample_plan select_samples(const dence_pstore_t& pstore, std::size_t requested,
                           std::size_t n_global_points, std::uint32_t seed,
                           ygm::comm& comm) {
  const auto n_samples = std::min(requested, n_global_points);
  const auto comm_size = comm.size();

  // Every rank needs the same counts so it can compute the same quotas and
  // global batch boundaries without another coordination step.
  std::vector<std::uint64_t> local_rank_sizes(comm_size);
  local_rank_sizes[comm.rank()] = pstore.index_to_id.size();
  const auto rank_sizes         = ygm::all_reduce(
      local_rank_sizes,
      [](std::vector<std::uint64_t>        lhs,
         const std::vector<std::uint64_t>& rhs) {
        for (std::size_t i = 0; i < lhs.size(); ++i) lhs[i] += rhs[i];
        return lhs;
      },
      comm);
  std::vector<std::size_t> quotas(comm_size);
  std::size_t              assigned = 0;
  // First try to divide the requested sample count evenly across ranks.
  for (int r = 0; r < comm_size; ++r) {
    quotas[r] = std::min<std::size_t>(
        rank_sizes[r], n_samples / comm_size + (r < n_samples % comm_size));
    assigned += quotas[r];
  }
  // Some ranks may hold too few points. Give their unused quotas to ranks
  // with spare points so exactly n_samples IDs are selected.
  for (int r = 0; r < comm_size && assigned < n_samples; ++r) {
    const auto extra =
        std::min<std::size_t>(rank_sizes[r] - quotas[r], n_samples - assigned);
    quotas[r] += extra;
    assigned += extra;
  }

  // Sanity check: ensure the assigned quotas sum up to the requested number of
  // samples.
  if (assigned != n_samples || std::accumulate(quotas.begin(), quotas.end(),
                                               std::size_t{0}) != n_samples) {
    throw std::runtime_error(
        "Quota assignment error: sum of quotas does not match requested "
        "samples");
  }

  // The packed IDs are sorted, so the same seed reproduces batches even if
  // the input point store iterates in a different order on a later run.
  std::seed_seq seed_sequence{seed, static_cast<std::uint32_t>(comm.rank())};
  std::mt19937  rng(seed_sequence);
  std::vector<id_t> local_ids = pstore.index_to_id;
  std::shuffle(local_ids.begin(), local_ids.end(), rng);
  local_ids.resize(quotas[comm.rank()]);

  sample_plan plan;
  plan.global_ids.resize(n_samples);
  // Broadcast bounded chunks from each rank in rank order so all ranks form
  // the same global list without exceeding YGM's broadcast message limit.
  constexpr std::size_t ids_per_chunk = 1ULL << 20;
  std::size_t           offset        = 0;
  for (int r = 0; r < comm_size; ++r) {
    for (std::size_t sent = 0; sent < quotas[r];) {
      const auto        chunk_size = std::min(ids_per_chunk, quotas[r] - sent);
      std::vector<id_t> chunk;
      if (comm.rank() == r)
        chunk.assign(local_ids.begin() + sent,
                     local_ids.begin() + sent + chunk_size);
      ygm::bcast(chunk, r, comm);
      std::copy(chunk.begin(), chunk.end(),
                plan.global_ids.begin() + offset + sent);
      sent += chunk_size;
    }
    offset += quotas[r];
  }

  // Mixing ranks in the global order makes each batch draw sampled points
  // from across the dataset while preserving deterministic restarts.
  std::seed_seq global_seed{seed, 0x9e3779b9U};
  std::mt19937  global_rng(global_seed);
  std::shuffle(plan.global_ids.begin(), plan.global_ids.end(), global_rng);

  return plan;
}

using batch_sample_t = std::tuple<id_t, std::vector<feature_elem_t>, int>;

/// Broadcasts the batch of sampled points to all ranks.
/// Returns a vector of tuples containing the sample ID, point, and owner rank.
/// NOTE: The order of the returned samples is random.
std::vector<batch_sample_t> broadcast_batch_samples(
    const sample_plan& plan, const dence_pstore_t& pstore, std::size_t begin,
    std::size_t end, ygm::comm& comm) {
  // The handler uses this rank-local receive buffer without capturing it in
  // the message sent through YGM.
  static std::vector<batch_sample_t> samples;
  samples.clear();

  for (auto i = begin; i < end; ++i) {
    const auto id    = plan.global_ids[i];
    const auto id_it = pstore.id_to_index.find(id);
    if (id_it == pstore.id_to_index.end()) continue;
    const auto                  index = id_it->second;
    const auto                  owner = static_cast<int>(i % comm.size());
    std::vector<feature_elem_t> point;
    const feature_elem_t*       point_ptr =
        pstore.points.data() + index * pstore.dims;
    point.insert(point.end(), point_ptr, point_ptr + pstore.dims);
    for (int r = 0; r < comm.size(); ++r) {
      comm.async(
          r,
          [](const auto& sample_id, const auto& point, int owner_rank) {
            samples.emplace_back(sample_id, point, owner_rank);
          },
          id, point, owner);
    }
  }
  // All sample messages must arrive before any rank searches its points.
  comm.barrier();

  std::vector<batch_sample_t> result = samples;
  samples.clear();
  samples.shrink_to_fit();
  return result;
}

bool dump_knng(const knng_t& knng, const std::filesystem::path& output_dir,
               std::size_t batch_no, ygm::comm& comm);

bool build_knng(const dence_pstore_t& pstore, const sample_plan& plan,
                std::size_t batch_size, std::size_t start_batch,
                std::size_t end_batch, std::size_t knng_k,
                const distance_fn_t&         dist_fn,
                const std::filesystem::path& output_dir, ygm::comm& comm) {
  // The merge handler needs a rank-local object that it can access without
  // capturing a reference from build_knng.
  static heap_knng_t main_knng_heap;

  const std::size_t n_batches = 1 + (plan.global_ids.size() - 1) / batch_size;
  for (std::size_t batch_idx = start_batch - 1; batch_idx < end_batch;
       ++batch_idx) {
    const auto batch_start = steady_clock_t::now();
    comm.cout0() << "Processing batch " << batch_idx + 1 << " of " << n_batches
                 << std::endl;
    const auto begin = batch_idx * batch_size;
    const auto end =
        begin + std::min(batch_size, plan.global_ids.size() - begin);
    main_knng_heap.clear();
    for (auto i = begin; i < end; ++i) {
      const auto id    = plan.global_ids[i];
      const auto owner = static_cast<int>(i % comm.size());
      if (owner == comm.rank()) main_knng_heap.emplace(id, knn_heap_t(knng_k));
    }
    auto samples = broadcast_batch_samples(plan, pstore, begin, end, comm);

    // Shuffle the samples so that many ranks do not work on the same sample
    // point simultaneously, which may cause too much contention on the owner
    // rank's heap.
    std::seed_seq local_seed{comm.rank(), static_cast<int>(batch_idx)};
    std::mt19937  local_rng(local_seed);
    std::shuffle(samples.begin(), samples.end(), local_rng);

    // Each rank computes its best local neighbors for every sampled point.
    // Keeping only k per rank is sufficient for the global top k.
    for (const auto& [id, point, owner] : samples) {
      knn_heap_t local_heap(knng_k);
      for (std::size_t index = 0; index < pstore.index_to_id.size(); ++index) {
        const auto other_id = pstore.index_to_id[index];
        if (id == other_id) continue;
        local_heap.try_add(
            other_id,
            dist_fn(
                std::span<const feature_elem_t>(point.data(), point.size()),
                std::span<const feature_elem_t>(
                    pstore.points.data() + index * pstore.dims, pstore.dims)));
      }

      // Send the local top-k neighbors to the owner rank for merging into the
      // main heap.
      comm.async(
          owner,
          [](const auto& sample_id, const auto& received_neighbors) {
            auto& heap = main_knng_heap.at(sample_id);
            for (const auto& [neighbor_id, distance] : received_neighbors) {
              heap.try_add(neighbor_id, distance);
            }
          },
          id, local_heap.get_neighbors());
    }
    // Finish all merges before converting and dumping this batch.
    comm.barrier();

    knng_t batch_knng;
    for (const auto& [id, knn_heap] : main_knng_heap) {
      for (const auto& neighbor : knn_heap.get_neighbors())
        batch_knng.insert(id, neighbor);
      batch_knng.sort_neighbors(id);
    }
    const bool dumped = dump_knng(batch_knng, output_dir, batch_idx + 1, comm);
    show_elapsed("Batch " + std::to_string(batch_idx + 1), batch_start, comm);
    if (!dumped) return false;
  }
  return true;
}

bool dump_knng(const knng_t& knng, const std::filesystem::path& output_dir,
               std::size_t batch_no, ygm::comm& comm) {
  std::error_code directory_error;
  std::filesystem::create_directories(output_dir, directory_error);
  if (ygm::logical_or(bool(directory_error), comm)) {
    comm.cerr() << "Failed to create output directory: " << output_dir
                << std::endl;
    return false;
  }

  const auto output_path =
      output_dir / ("knng-batch" + std::to_string(batch_no) + "-rank" +
                    std::to_string(comm.rank()) + ".txt");
  comm.cout0() << "Dumping KNN graph batch " << batch_no << " to " << output_dir
               << std::endl;
  const bool local_dump_failed = !knng.dump(output_path, true);
  // A failed write on any rank makes the whole command fail.
  if (ygm::logical_or(local_dump_failed, comm)) {
    comm.cerr0() << "Failed to dump KNN graph" << std::endl;
    return false;
  }
  comm.cout0() << "Finished dumping KNN graph batch " << batch_no << "."
               << std::endl;
  return true;
}

int main(int argc, char** argv) {
  ygm::comm comm(&argc, &argv);

  options     opt;
  bool        help{false};
  std::string error;
  if (!parse_options(argc, argv, opt, help, error)) {
    comm.cerr0() << error << std::endl;
    show_help(argv[0], comm.cerr0());
    return EXIT_FAILURE;
  }
  if (help) {
    show_help(argv[0], comm.cout0());
    return EXIT_SUCCESS;
  }

  const auto comm_size = comm.size();
  // The same partitioner is used to place input points and to route merged
  // neighbor lists back to each sampled point's owner.
  const auto partitioner = [comm_size](const id_t& id) {
    return std::hash<id_t>{}(id) % comm_size;
  };

  std::vector<std::filesystem::path> dataset_paths{
      saltatlas::dndetail::find_file_paths(opt.dataset_path)};

  dence_pstore_t dence_pstore;
  {
    using pstore_t =
        saltatlas::point_store<id_t, saltatlas::feature_vector<feature_elem_t>>;
    pstore_t   pstore;
    const auto read_start = steady_clock_t::now();
    saltatlas::read_points(dataset_paths, opt.file_format, opt.verbose,
                           std::function<int(const id_t&)>(partitioner), pstore,
                           comm);
    show_elapsed("Point read", read_start, comm);

    const auto pack_start = steady_clock_t::now();
    dence_pstore.index_to_id.reserve(pstore.size());
    dence_pstore.id_to_index.reserve(pstore.size());
    dence_pstore.dims = pstore.empty() ? 0 : pstore.begin()->second.size();
    const size_t dims = dence_pstore.dims;
    dence_pstore.points.reserve(pstore.size() * dims);
    for (const auto& entry : pstore)
      dence_pstore.index_to_id.push_back(entry.first);
    std::sort(dence_pstore.index_to_id.begin(), dence_pstore.index_to_id.end());
    for (std::size_t index = 0; index < dence_pstore.index_to_id.size();
         ++index) {
      const auto id = dence_pstore.index_to_id[index];
      dence_pstore.id_to_index.emplace(id, index);
      auto& point = pstore[id];
      if (point.size() != dims) {
        throw std::runtime_error("Inconsistent point dimensions");
      }
      dence_pstore.points.insert(dence_pstore.points.end(), point.data(),
                                 point.data() + dims);

      point.clear();
      point.shrink_to_fit();
    }
    show_elapsed("Point packing", pack_start, comm);
  }

  const auto n_global_points = ygm::sum(dence_pstore.index_to_id.size(), comm);
  if (n_global_points == 0) {
    comm.cerr0() << "No points were loaded" << std::endl;
    return EXIT_FAILURE;
  }
  std::uint32_t seed = opt.random_seed.value_or(0);
  if (!opt.random_seed && comm.rank() == 0) seed = std::random_device{}();
  ygm::bcast(seed, 0, comm);
  comm.cout0() << "Random seed to be used: " << seed << std::endl;

  const auto sample_start = steady_clock_t::now();
  const auto plan =
      select_samples(dence_pstore, opt.n_samples, n_global_points, seed, comm);
  show_elapsed("Sample selection", sample_start, comm);
  const std::size_t n_batches =
      1 + (plan.global_ids.size() - 1) / opt.batch_size;
  if (opt.start_batch > n_batches) {
    comm.cerr0() << "Start batch " << opt.start_batch
                 << " exceeds total batches " << n_batches << std::endl;
    return EXIT_FAILURE;
  }
  const auto end_batch = opt.end_batch.value_or(n_batches);
  if (end_batch > n_batches) {
    comm.cerr0() << "End batch " << end_batch << " exceeds total batches "
                 << n_batches << std::endl;
    return EXIT_FAILURE;
  }
  comm.cout0() << "Total number of points: " << n_global_points << std::endl;
  comm.cout0() << "Number of points to sample: " << plan.global_ids.size()
               << std::endl;
  comm.cout0() << "Random seed: " << seed << std::endl;
  comm.cout0() << "Distance function: " << opt.distance_name << std::endl;
  const auto dist_fn =
      saltatlas::distance::distance_function<std::span<const feature_elem_t>,
                                             dist_t>(opt.distance_name);

  return build_knng(dence_pstore, plan, opt.batch_size, opt.start_batch,
                    end_batch, opt.knng_k, dist_fn, opt.output_knng_dir_path,
                    comm)
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
