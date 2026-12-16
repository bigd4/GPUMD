// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "force/potential.cuh"

class NEP;

// Implemented in the sampling target. No LibTorch dependency in the force driver.
// The source is borrowed for this call only and is never cached across MD steps.
bool gas_after_nep(
  Potential* candidate, const NEP* source, Box& box, const GPU_Vector<int>& type,
  const GPU_Vector<double>& positions, GPU_Vector<double>& potentials,
  GPU_Vector<double>& forces, GPU_Vector<double>& virial);
