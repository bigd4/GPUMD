// SPDX-License-Identifier: GPL-3.0-or-later
#ifdef USE_HOTPP_NATIVE
// Capacity and input guards are required even in release builds.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include "hotpp_native.cuh"
#define HOTPP_NO_GLOBAL_POTENTIAL
#include "offline.h"
#undef HOTPP_NO_GLOBAL_POTENTIAL
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

namespace {
constexpr int block = 128;
constexpr int max_edges = INT32_MAX / 3 - 1; // HotPP indexes 3*edge + component.
using Count = unsigned long long;

int blocks(int n) { return (n + block - 1) / block; }

struct Options {
  bool fixed = false, neighbor_graph = true;
  int reserve = 0, verbose = 1;
  double factor = 1.125;
  size_t workspace = 0;
  std::string elements;
};

std::vector<int> type_map(const char* path, const hotpp::offline::Info& info, Options& opt)
{
  static const std::string elements[] = {
    "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar",
    "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br","Kr",
    "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te","I","Xe",
    "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn","Fr","Ra",
    "Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf","Db",
    "Sg","Bh","Hs","Mt","Ds","Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og"};
  std::ifstream input(path);
  const auto tokens = get_tokens(input);
  if (tokens.size() < 3 || tokens[0] != "hotpp_native" ||
      get_int_from_token(tokens[1], __FILE__, __LINE__) != int(tokens.size()) - 2)
    throw std::runtime_error("Expected hotpp_native <number of types> <symbols...>.");
  std::vector<int> mapping;
  for (size_t t = 2; t < tokens.size(); ++t) {
    auto it = std::find(std::begin(elements), std::end(elements), tokens[t]);
    const int z = int(it - std::begin(elements)) + 1;
    const auto& active = info.atomic_numbers;
    if (it == std::end(elements) || std::find(active.begin(), active.end(), z) == active.end())
      throw std::runtime_error("Element not in the HotPP archive: " + tokens[t]);
    if (std::find(mapping.begin(), mapping.end(), z) != mapping.end())
      throw std::runtime_error("Duplicate HotPP element: " + tokens[t]);
    mapping.push_back(z);
    opt.elements += " " + tokens[t];
  }
  std::string line;
  std::set<std::string> keys;
  while (std::getline(input, line)) {
    const auto words = get_tokens(line.substr(0, line.find('#')));
    if (words.empty()) continue;
    const auto& key = words[0];
    if (words.size() != 2 || !keys.insert(key).second)
      throw std::runtime_error("Invalid or duplicate HotPP option: " + key);
    const auto& value = words[1];
    auto invalid = [&] { return std::runtime_error("Invalid HotPP " + key + ": " + value); };
    auto integer = [&](size_t max) {
      if (value.find_first_not_of("0123456789") != std::string::npos) throw invalid();
      size_t v = 0;
      for (char c : value) {
        const size_t digit = c - '0';
        if (digit > max || v > (max - digit) / 10) throw invalid();
        v = v * 10 + digit;
      }
      return v;
    };
    if (key == "fixed_capacity") {
      opt.fixed = true;
      if (value != "auto") {
        opt.reserve = int(integer(max_edges));
        if (!opt.reserve) throw invalid();
      }
    } else if (key == "capacity_factor") {
      char* end = nullptr;
      opt.factor = std::strtod(value.c_str(), &end);
      if (*end || !std::isfinite(opt.factor) || opt.factor < 1.) throw invalid();
    } else if (key == "workspace_limit_mb") {
      opt.workspace = integer(SIZE_MAX >> 20) << 20;
    } else if (key == "neighbor_graph") {
      opt.neighbor_graph = integer(1);
    } else if (key == "verbose") {
      opt.verbose = int(integer(2));
    } else if (key == "compensated" || key == "compensate") {
      throw std::runtime_error("HotPP compensation is set when exporting the model.");
    } else {
      throw std::runtime_error("Unknown HotPP option: " + key);
    }
  }
  if (opt.reserve && keys.count("capacity_factor"))
    throw std::runtime_error("capacity_factor requires automatic sizing.");
  return mapping;
}

// Fractional cells are at least rc thick. A narrow periodic dimension can
// require several images of the same cell, including images of the center.
struct Grid {
  int bins[3], span[3], periodic[3], count, stencil;
  double h[18];
};

Grid grid_for(const Box& box, double cutoff, int n)
{
  Grid grid{};
  std::copy_n(box.cpu_h, 18, grid.h);
  const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double volume = box.get_volume();
  grid.count = 1;
  grid.stencil = 1;
  for (int d = 0; d < 3; ++d) {
    const double height = volume / box.get_area(d);
    if (!(height > 0) || !std::isfinite(height) || cutoff / height > max_edges)
      throw std::runtime_error("Invalid HotPP box or image range.");
    // Bound scratch for dilute systems. Coarsening a bin never loses a pair.
    const int limit = std::max(1, 8 * n / grid.count);
    grid.periodic[d] = periodic[d];
    grid.bins[d] = int(std::max(1., std::min(double(limit), height / cutoff)));
    grid.span[d] = periodic[d] ? std::max(1, int(std::ceil(cutoff / height))) :
                                 int(grid.bins[d] > 1);
    grid.count *= grid.bins[d];
    const int width = 2 * grid.span[d] + 1;
    if (grid.stencil > max_edges / width)
      throw std::runtime_error("HotPP periodic image search exceeds index range.");
    grid.stencil *= width;
  }
  return grid;
}

__device__ double3 shift(const double* h, double x, double y, double z)
{
  return make_double3(h[0]*x + h[1]*y + h[2]*z,
                      h[3]*x + h[4]*y + h[5]*z,
                      h[6]*x + h[7]*y + h[8]*z);
}

// Pack GPUMD SoA coordinates, map types to Z and histogram in the same launch.
// Keep Cartesian coordinates and image translations in double through subtraction.
__global__ void bin_atoms(
  Grid grid, int n, const double* xyz, const int* type, const int* mapping, int types,
  double3* pos, int64_t* species, int2* slot, int* counts, Count* total)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double x = xyz[i], y = xyz[i+n], z = xyz[i+2*n];
  const auto f = shift(grid.h + 9, x, y, z);
  const double frac[] = {f.x, f.y, f.z};
  double image[3] = {};
  int cell = 0;
  if (type[i] < 0 || type[i] >= types || !isfinite(f.x) || !isfinite(f.y) || !isfinite(f.z)) {
    atomicOr(total, 1ULL << 63);
    pos[i] = make_double3(0., 0., 0.);
  } else {
    for (int d = 2; d >= 0; --d) {
      const int bins = grid.bins[d];
      if (grid.periodic[d]) image[d] = floor(frac[d]);
      // Clamp open coordinates for binning only. Their Cartesian positions
      // are unchanged even when an atom moves outside the displayed box.
      const double u = fmin(1., fmax(0., frac[d] - image[d]));
      cell = cell * bins + min(bins - 1, int(u * bins));
    }
    const double3 t = shift(grid.h, image[0], image[1], image[2]);
    pos[i] = make_double3(x - t.x, y - t.y, z - t.z);
    species[i] = mapping[type[i]];
  }
  slot[i] = make_int2(cell, atomicAdd(counts + cell, 1));
}

__global__ void scatter(int n, const int2* slot, const int* start, int* atoms)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atoms[start[slot[i].x] + slot[i].y] = i;
}

__device__ int wrap(int& index, int bins)
{
  if (bins == 1) {
    const int image = index;
    index = 0;
    return image;
  }
  const int image = (index >= bins) - (index < 0);
  index -= image * bins;
  return image;
}

struct Edges {
  int capacity;
  int64_t *src, *dst;
  double3* offset;
};

// One warp per center. A ballot reserves contiguous slots for a whole tile.
// No per-atom degree limit, reverse search, atomics on individual edges or
// minimum-image assumption. A zero-capacity first pass measures actual demand.
__global__ void neighbors(
  Grid grid, int n, double rc2, const double3* pos, const int2* slot, const int* start,
  const int* atoms, Count* total, Edges out)
{
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (i >= n) return;
  const int lane = threadIdx.x % 32;
  const int nx = grid.bins[0], ny = grid.bins[1], nz = grid.bins[2];
  const int cell = slot[i].x;
  const int cx = cell % nx, cy = cell / nx % ny, cz = cell / (nx * ny);
  const double3 a = pos[i];
  // Visit up to 27 adjacent bins concurrently for the common 3D case.
  // In a small box a lane can visit further translations in successive tiles.
  const int sx = 2 * grid.span[0] + 1, sy = 2 * grid.span[1] + 1;
  for (int base = 0; base < grid.stencil; base += 32) {
    const int bin_id = base + lane;
    int x = cx + bin_id % sx - grid.span[0];
    int y = cy + bin_id / sx % sy - grid.span[1];
    int z = cz + bin_id / (sx * sy) - grid.span[2];
    const int ix = wrap(x, nx), iy = wrap(y, ny), iz = wrap(z, nz);
    const double3 t = shift(grid.h, ix, iy, iz);
    const bool valid = bin_id < grid.stencil && (!ix || grid.periodic[0]) &&
                       (!iy || grid.periodic[1]) && (!iz || grid.periodic[2]);
    const int bin = valid ? x + nx * (y + ny * z) : 0;
    int p = start[bin];
    const int end = valid ? start[bin + 1] : p;
    while (__any_sync(0xffffffff, p < end)) {
      int j = -1;
      bool live = false;
      if (p < end) {
        j = atoms[p++];
        const double3 b = pos[j];
        const double rx = b.x + t.x - a.x, ry = b.y + t.y - a.y, rz = b.z + t.z - a.z;
        live = (i != j || ix || iy || iz) && rx*rx + ry*ry + rz*rz < rc2;
      }
      const unsigned mask = __ballot_sync(0xffffffff, live);
      if (!mask) continue;
      Count first = 0;
      if (!lane) first = atomicAdd(total, Count(__popc(mask)));
      first = __shfl_sync(0xffffffff, first, 0);
      const Count e = first + __popc(mask & ((1u << lane) - 1));
      if (live && e < out.capacity) {
        out.src[e] = i;
        out.dst[e] = j;
        out.offset[e] = t;
      }
    }
  }
}

// When capacity is fixed, check the count and mask unused edges on device.
// The default stream orders this guard before the graph, even in a release build.
__global__ void check_and_pad(const Count* total, int capacity, int64_t* src)
{
  const Count used = *total;
  if (used > capacity) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      assert(!(used >> 63) && "Invalid HotPP coordinates or atom type");
      assert(used <= capacity && "HotPP fixed_capacity exceeded; increase or remove fixed_capacity");
    }
    return;
  }
  const int e = int(used) + blockIdx.x * blockDim.x + threadIdx.x;
  if (e < capacity) src[e] = INT64_MIN;
}

__global__ void pad(int first, int capacity, int64_t* src)
{
  const int e = first + blockIdx.x * blockDim.x + threadIdx.x;
  if (e < capacity) src[e] = INT64_MIN;
}
} // namespace

struct HotppNative::State {
  hotpp::offline::Model model;
  int n, capacity = 0;
  Options opt;
  int captures = 0, neighbor_captures = 0;
  Count used = 0, calls = 0;
  cudaEvent_t begin = nullptr, built = nullptr, ready = nullptr, done = nullptr;
  double neighbor_ms = 0., replay_ms = 0.;
  cudaGraphExec_t neighbor_graph = nullptr;
  Grid last{};
  const int* last_type = nullptr;
  const double* last_xyz = nullptr;
  GPU_Vector<int> mapping, start, atoms;
  GPU_Vector<int2> slot;
  GPU_Vector<Count> total;
  GPU_Vector<unsigned char> scratch;
  GPU_Vector<int64_t> species, src, dst;
  GPU_Vector<double3> pos, offsets;
  hotpp::AtomOutputs bound{};
  std::optional<hotpp::offline::Plan> plan; // destroyed before any referenced buffer

  State(const char* map, const char* archive, int count) : model(archive), n(count)
  {
    const auto& info = model.info();
    if (n <= 0 || size_t(n) * info.width * 51 >= INT32_MAX)
      throw std::runtime_error("Too many atoms for this HotPP model.");
    const auto types = type_map(map, info, opt);
    if (opt.reserve) allocate_edges(opt.reserve);
    mapping.resize(types.size());
    mapping.copy_from_host(types.data());
    total.resize(1);
    slot.resize(n);
    atoms.resize(n);
    pos.resize(n);
    species.resize(n);
    if (opt.verbose) {
      cudaDeviceProp props{};
      int device;
      CHECK(cudaGetDevice(&device));
      CHECK(cudaGetDeviceProperties(&props, device));
      printf("[HotPP] Native CUDA | model %s | version %d | SHA256 %s\n"
             "[HotPP] Elements%s | %d layers | %d channels | cutoff %.8g A\n"
             "[HotPP] GPU %d %s (SM%d%d) | FP32 network | FP64 geometry and outputs\n"
             "[HotPP] Compensated request %s | inline cubic radial tables\n"
             "[HotPP] Capacity %s | workspace limit %zu MiB (0 = auto) | verbose %d\n",
             archive, info.version, info.sha256.c_str(), opt.elements.c_str(), info.depth,
             info.width, info.cutoff, device, props.name, props.major, props.minor,
             info.compensation_requested ? "on" : "off", opt.fixed ? "fixed" : "dynamic",
             opt.workspace >> 20, opt.verbose);
    }
    if (opt.verbose == 2) {
      CHECK(cudaEventCreate(&begin));
      CHECK(cudaEventCreate(&built));
      CHECK(cudaEventCreate(&ready));
      CHECK(cudaEventCreate(&done));
    }
  }

  void memory() const
  {
    const size_t neighbors = (mapping.size() + start.size() + atoms.size()) * sizeof(int) +
      slot.size() * sizeof(int2) + total.size() * sizeof(Count) + scratch.size() +
      (species.size() + src.size() + dst.size()) * sizeof(int64_t) +
      (pos.size() + offsets.size()) * sizeof(double3);
    const double mib = 1048576.;
    printf("[HotPP] Device buffers (MiB) model %.3f | workspace %.3f | neighbors %.3f | total %.3f\n",
           model.device_bytes()/mib, plan->bytes()/mib, neighbors/mib,
           (model.device_bytes() + plan->bytes() + neighbors)/mib);
  }

  void profile()
  {
    CHECK(cudaEventRecord(done));
    CHECK(cudaEventSynchronize(done));
    float build_ms, infer_ms;
    CHECK(cudaEventElapsedTime(&build_ms, begin, built));
    CHECK(cudaEventElapsedTime(&infer_ms, ready, done));
    neighbor_ms += build_ms;
    replay_ms += infer_ms;
    if (calls == 1 || calls % 100 == 0) {
      printf("[HotPP] Call %llu | neighbors %.4f ms | inference %.4f ms | edges %llu/%d (%.2f%%)\n",
             calls, build_ms, infer_ms, used, capacity, 100.*used/capacity);
      if (calls > 1) memory();
    }
  }

  ~State()
  {
    if (begin) {
      if (calls) printf("[HotPP] %llu calls | mean neighbors %.4f ms | mean inference %.4f ms"
                        " | captures inference %d, neighbors %d\n",
                        calls, neighbor_ms/calls, replay_ms/calls, captures, neighbor_captures);
      cudaEventDestroy(begin);
      cudaEventDestroy(built);
      cudaEventDestroy(ready);
      cudaEventDestroy(done);
    }
    if (neighbor_graph) cudaGraphExecDestroy(neighbor_graph);
  }

  void allocate_edges(int count)
  {
    if (opt.verbose && capacity)
      printf("[HotPP] Edge capacity increased from %d to %d\n", capacity, count);
    plan.reset();
    capacity = count;
    src.resize(capacity);
    dst.resize(capacity);
    offsets.resize(capacity);
  }

  Frame frame() const
  {
    Frame f{};
    f.species = species.data();
    f.src = src.data();
    f.dst = dst.data();
    return f;
  }

  Geometry64 geometry() const
  {
    return {reinterpret_cast<const double*>(pos.data()),
            reinterpret_cast<const double*>(offsets.data())};
  }

  void enqueue(Grid grid, const int* type, const double* xyz, cudaStream_t stream)
  {
    const double rc = model.info().cutoff;
    const int cells = grid.count + 1;
    CHECK(cudaMemsetAsync(start.data(), 0, cells * sizeof(int), stream));
    CHECK(cudaMemsetAsync(total.data(), 0, sizeof(Count), stream));
    bin_atoms<<<blocks(n), block, 0, stream>>>(grid, n, xyz, type, mapping.data(), mapping.size(),
                                    pos.data(), species.data(), slot.data(), start.data(), total.data());
    size_t bytes = scratch.size();
    CHECK(cub::DeviceScan::ExclusiveSum(scratch.data(), bytes, start.data(), start.data(), cells, stream));
    scatter<<<blocks(n), block, 0, stream>>>(n, slot.data(), start.data(), atoms.data());

    Edges edges{};
    if (capacity) edges = {capacity, src.data(), dst.data(), offsets.data()};
    neighbors<<<blocks(n * 32), block, 0, stream>>>(grid, n, rc * rc, pos.data(), slot.data(), start.data(),
                                         atoms.data(), total.data(), edges);
    if (opt.fixed && capacity)
      check_and_pad<<<blocks(capacity), block, 0, stream>>>(total.data(), capacity, src.data());
  }

  void build(const Box& box, const int* type, const double* xyz)
  {
    const double rc = model.info().cutoff;
    const auto grid = grid_for(box, rc, n);
    const int cells = grid.count + 1;
    if (start.size() < cells) {
      start.resize(cells);
      size_t bytes = 0;
      CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, start.data(), start.data(), cells));
      if (scratch.size() < bytes) scratch.resize(bytes);
    }
    if (opt.fixed && capacity) {
      if (!opt.neighbor_graph) {
        enqueue(grid, type, xyz, nullptr);
        GPU_CHECK_KERNEL
        return;
      }
      // Fixed-cell MD keeps the same device pointers. Capture after a repeat
      // so a changing barostat can use the ordinary stream without recapture.
      const bool same = type == last_type && xyz == last_xyz &&
        std::equal(grid.h, grid.h + 18, last.h) &&
        std::equal(grid.periodic, grid.periodic + 3, last.periodic);
      if (!same) {
        if (neighbor_graph) {
          CHECK(cudaGraphExecDestroy(neighbor_graph));
          if (opt.verbose) printf("[HotPP] Neighbor graph invalidated by box or buffer change.\n");
        }
        neighbor_graph = nullptr;
        last = grid;
        last_type = type;
        last_xyz = xyz;
        enqueue(grid, type, xyz, nullptr);
      } else {
        if (!neighbor_graph) {
          cudaStream_t stream;
          cudaGraph_t graph;
          CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
          CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          enqueue(grid, type, xyz, stream);
          CHECK(cudaStreamEndCapture(stream, &graph));
          CHECK(cudaGraphInstantiate(&neighbor_graph, graph, 0));
          CHECK(cudaGraphDestroy(graph));
          CHECK(cudaStreamDestroy(stream));
          ++neighbor_captures;
          if (opt.verbose) printf("[HotPP] Neighbor graph captured #%d\n", neighbor_captures);
        }
        CHECK(cudaGraphLaunch(neighbor_graph, nullptr));
      }
      GPU_CHECK_KERNEL
      return;
    }

    for (;;) {
      enqueue(grid, type, xyz, nullptr);
      GPU_CHECK_KERNEL
      // Only the count crosses the PCIe bus. Grow before replay and refill
      // *this* frame on overflow. Never feed a truncated list into the model.
      total.copy_to_host(&used);
      if (used >> 63) throw std::runtime_error("Invalid HotPP coordinates or atom type.");
      if (used > max_edges) throw std::runtime_error("Too many directed HotPP neighbors.");
      if (capacity && used <= capacity) {
        if (used < capacity) pad<<<blocks(capacity - int(used)), block>>>(used, capacity, src.data());
        return;
      }
      const double target = std::max(double(used) + 32., std::floor(used * opt.factor));
      allocate_edges(int(std::min(double(max_edges), target)));
      if (!used) {
        pad<<<blocks(capacity), block>>>(0, capacity, src.data());
        return;
      }
    }
  }

  void evaluate(hotpp::AtomOutputs out, bool timed = false)
  {
    if (!plan || out.energy != bound.energy || out.forces != bound.forces ||
        out.virial != bound.virial) {
      plan.reset();
      hotpp::AtomPlanInfo stats;
      plan.emplace(model.prepare_atoms(frame(), n, capacity, nullptr, geometry(), out,
                                       opt.workspace, stats));
      bound = out;
      ++captures;
      if (opt.verbose) {
        if (opt.fixed && !timed && opt.reserve && captures == 1) total.copy_to_host(&used);
        printf("HotPP CUDA graph: %d atoms, capacity %d directed edges, %zu workspace bytes.\n",
               n, capacity, plan->bytes());
        printf("[HotPP] Inference graph captured #%d | neighbor graph %s\n"
               "[HotPP] Tensor Core body %s | packed matrices %s | recomputation %s"
               " (recovered inputs %d, rolling layers %d)\n",
               captures, !opt.fixed || !opt.neighbor_graph ? "off" : neighbor_graph ? "active" : "pending",
               stats.tensor_body ? "on" : "off", stats.packed_matrices ? "yes" : "no",
               stats.replay_inputs || stats.retained_layers ? "on" : "off",
               stats.replay_inputs, stats.retained_layers);
        if (captures == 1 || !opt.fixed || timed)
          printf("[HotPP] Directed edges %llu | average neighbors %.2f | utilization %.2f%%\n",
                 used, double(used)/n, 100.*used/capacity);
        memory();
      }
    }
    if (timed) CHECK(cudaEventRecord(ready));
    plan->replay(nullptr);
  }
};

HotppNative::HotppNative(const char* map, const char* archive, int atoms)
{
  try {
    state = std::make_unique<State>(map, archive, atoms);
    rc = state->model.info().cutoff;
  } catch (const std::exception& e) {
    PRINT_INPUT_ERROR(e.what());
  }
}

HotppNative::~HotppNative() = default;

void HotppNative::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  const size_t n = state->n;
  if (type.size() != n || position.size() != 3*n || potential.size() != n ||
      force.size() != 3*n || virial.size() != 9*n)
    PRINT_INPUT_ERROR("HotPP requires one complete system with a fixed atom count.");
  try {
    const bool timed = state->opt.verbose == 2;
    if (timed) CHECK(cudaEventRecord(state->begin));
    state->build(box, type.data(), position.data());
    if (timed) CHECK(cudaEventRecord(state->built));
    if (timed && state->opt.fixed) state->total.copy_to_host(&state->used);
    state->evaluate({potential.data(), force.data(), virial.data()}, timed);
    if (timed) {
      ++state->calls;
      state->profile();
    }
  } catch (const std::exception& e) {
    PRINT_INPUT_ERROR(e.what());
  }
}
#endif
