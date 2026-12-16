// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "potential.cuh"
#include <memory>

class HotppNative final : public Potential
{
public:
  HotppNative(const char* map, const char* archive, int atoms);
  ~HotppNative() override;
  using Potential::compute;
  void compute(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial) override;

private:
  friend struct HotppNativeProbe;
  struct State;
  std::unique_ptr<State> state;
};
