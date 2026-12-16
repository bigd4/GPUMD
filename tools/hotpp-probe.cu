// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone validation target. Include the implementation here so the test can
// inspect the actual device edges and benchmark the same inputs with both plans.
#include "force/hotpp_native.cu"
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
template<class T> std::vector<T> host(GPU_Vector<T>& d)
{
  std::vector<T> v(d.size());
  d.copy_to_host(v.data());
  return v;
}

template<class F> double milliseconds(F run, int steps)
{
  CHECK(cudaDeviceSynchronize());
  auto before = std::chrono::steady_clock::now();
  for (int i = 0; i < steps; ++i) run();
  CHECK(cudaDeviceSynchronize());
  return std::chrono::duration<double, std::milli>(
           std::chrono::steady_clock::now() - before).count() / steps;
}
}

struct HotppNativeProbe {
  static void run(const char* map, const char* archive, int steps)
  {
    int n, frames;
    if (!(std::cin >> n >> frames) || n < 1 || frames < 1) throw std::runtime_error("bad input");
    HotppNative potential(map, archive, n);
    auto& state = *potential.state;
    Box box;
    GPU_Vector<int> type(n);
    GPU_Vector<double> x(3*n), energy(n), force(3*n), virial(9*n);
    auto compute = [&] { potential.compute(box, type, x, energy, force, virial); };
    for (int k = 0; k < frames; ++k) {
      std::cin >> box.pbc_x >> box.pbc_y >> box.pbc_z;
      for (int d = 0; d < 9; ++d) std::cin >> box.cpu_h[d];
      box.get_inverse();
      std::vector<double> xyz(3*n);
      std::vector<int> types(n);
      for (int i = 0; i < n; ++i)
        std::cin >> types[i] >> xyz[i] >> xyz[i+n] >> xyz[i+2*n];
      if (!std::cin) throw std::runtime_error("bad test frame");
      x.copy_from_host(xyz.data());
      type.copy_from_host(types.data());
      // Nonzero initial values also test GPUMD's additive output contract.
      energy.fill(1.);
      force.fill(1.);
      virial.fill(1.);
      compute();
      const auto used = host(state.total)[0];
      std::cout << "frame " << k << ' ' << used << ' ' << state.capacity << '\n';
      if (steps) continue;
      auto pos = host(state.pos);
      auto offsets = host(state.offsets);
      auto src = host(state.src), dst = host(state.dst);
      for (int e = 0; e < state.capacity; ++e) {
        if (e >= used) {
          if (src[e] != INT64_MIN) throw std::runtime_error("stale edge");
          continue;
        }
        const auto a = pos.at(src[e]), b = pos.at(dst[e]), t = offsets[e];
        std::cout << "edge " << src[e] << ' ' << dst[e] << ' ' << b.x + t.x - a.x << ' '
                  << b.y + t.y - a.y << ' ' << b.z + t.z - a.z << '\n';
      }
      const auto pe = host(energy), f = host(force), v = host(virial);
      for (int i = 0; i < n; ++i) {
        std::cout << "atom " << pe[i] - 1.;
        for (int q = 0; q < 3; ++q) std::cout << ' ' << f[i+n*q] - 1.;
        for (int q = 0; q < 9; ++q) std::cout << ' ' << v[i+n*q] - 1.;
        std::cout << '\n';
      }
    }
    if (!steps) return;
    GPU_Vector<float> scale(9), native_f(3*n), native_v(9);
    GPU_Vector<double> native_e(1);
    const float identity[9] = {1,0,0,0,1,0,0,0,1};
    scale.copy_from_host(identity);
    auto frame = state.frame();
    frame.energy = native_e.data();
    frame.forces = native_f.data();
    frame.scaling = scale.data();
    frame.virial = native_v.data();
    auto native = state.model.prepare(frame, n, state.capacity, nullptr, state.geometry());
    auto replay = [&] { native.replay(nullptr); };
    auto sites = [&] { state.evaluate({energy.data(), force.data(), virial.data()}); };
    milliseconds(replay, 10);
    milliseconds(sites, 10);
    milliseconds(compute, 10);
    for (int w = 0; w < 7; ++w) {
      double direct, per_atom, full;
      if (w % 2) {
        full = milliseconds(compute, steps);
        per_atom = milliseconds(sites, steps);
        direct = milliseconds(replay, steps);
      } else {
        direct = milliseconds(replay, steps);
        per_atom = milliseconds(sites, steps);
        full = milliseconds(compute, steps);
      }
      std::cout << "ms " << direct << ' ' << per_atom << ' ' << full << '\n';
    }
  }
};

int main(int argc, char** argv) try
{
  if (argc != 4) throw std::runtime_error("usage: hotpp-probe map archive steps < frames");
  std::cout << std::setprecision(17);
  HotppNativeProbe::run(argv[1], argv[2], std::stoi(argv[3]));
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
