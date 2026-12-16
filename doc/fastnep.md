# FastNEP for GPUMD and GPU-Sampling

The optional CUDA path evaluates the complete NEP3, NEP4 or NEP5 energy model using the existing
GPUMD neighbor search and integrator. It needs no new input keywords, weights
or dependencies. Run one of the following from a calculation directory.

```sh
GPUMD_FASTNEP=auto /path/to/gpumd
GPUMD_FASTNEP=auto /path/to/gpu-sampling
```

Both drivers also accept their usual input filenames and options.
The potential file selects the ordered type pairs, radial and angular
orders, independent basis sizes, pair cutoffs, descriptor count and network
width. One or more species are supported up to the GPUMD element limit.
The kernels use the loaded weights, including the shared network in NEP3
and the type-specific bias in NEP5. ZBL uses the original additive kernel.

The fast path covers standard single-GPU, large-cell energy models with
three-body degree 1–8, optionally the degree-2 four-body invariant (degree
at least 2) and then the degree-1 five-body invariant. GPUMD's limits on
basis sizes and descriptor counts still apply. For example, both a 54-input
network with equal cutoffs and a 56-input network with 8 Å and 6 Å cutoffs
use fused evaluation. Other sizes use the same algorithm with runtime loop
bounds. The MIC workspace uses the larger neighbor capacity when enabled.
Small boxes, B projection, partitioned force ranges, non-energy models,
unsupported layouts and the separate multi-GPU implementation keep their
original computation.

| GPUMD_FASTNEP | Behavior for a supported single-GPU force call |
|---|---|
| unset or `0` | Original implementation |
| `1` | Fused kernels with all nine per-atom virial components |
| `auto` or `global` | Fused kernels with automatic virial selection during MD |

The first eligible evaluation prints `FastNEP: fused CUDA kernels active`
with its NEP version, species count and network dimensions. Set
`GPUMD_FASTNEP_TRACE=1` for the virial route on each fused call, including
the initial force evaluation before each run. The legacy `GPUMD_NEP54`
and `GPUMD_NEP54_TRACE` variables remain aliases. Each new variable takes
precedence over its corresponding alias.

## Virial contract

The two drivers check the current integrator, driving force and measurements
before evaluating the force. Normal NVE, NVT and NPT need only the sum of the
potential virial. On these steps a directed edge contributes the negative
outer product of its minimum-image displacement and the energy gradient
with respect to that displacement. Blocks reduce the nine components in
double precision. They add one partial per component to distinct entries in
the existing virial planes. On a total-only step these planes are reduction
scratch and only a full sum over each plane is valid. GPUMD finishes the
reduction for pressure and XYZ headers and still adds its kinetic term.
Additive sampling biases retain their contributions.

For example, `dump_xyz -1 0 100 frames.xyz force potential virial` requests
per-atom values on steps 100, 200 and so on. Other steps use the total if no
other consumer needs per-atom data. Removing `virial` from this example retains
the global tensor in the frame header. Group virials, heat-current sampling
and shock histograms use their own schedules. HNEMD driving and unrecognized
properties retain the per-atom contract. Non-MD force calls keep per-atom
values. A new measurement that reads individual virials must retain that
default or override `needs_per_atom_virial(step)` with its precise schedule.
A new driver should only request reduction after auditing all its consumers.

The fused kernels share basis evaluation across adjacent orders, reuse
angular moment derivatives at a center, and compute radial and angular forces
together. No model approximation or cross-step force reuse is involved.
Floating-point order changes, so trajectories can diverge over time.

## Regression check

```sh
python tests/fastnep/check_fastnep.py --binary /path/to/gpumd
python tests/fastnep/check_fastnep.py --binary /path/to/gpu-sampling
python tests/fastnep/check_layouts.py --binary /path/to/gpumd
python tests/fastnep/check_layouts.py --binary /path/to/gpumd --potential nep.txt --model model.xyz
```

The checkers require NumPy and a CUDA GPU. They generate numerical test data.
Use `check_fastnep.py --potential /path/to/nep.txt` for a check with a matching
Ga/N model. Each run writes a fresh directory with traces, inputs and
comparisons. The test checks pressure, global and per-atom XYZ values, mixed
output intervals, consecutive runs, group measurements, an incomplete final
block, a small box and changed cutoffs. The layout checker tests multiple
species counts and network sizes, unequal and type-dependent cutoffs, ZBL,
partial order groups, and all eight angular degrees. Its optional inputs
must form a compatible large-cell system. It compares total and per-atom
output against the original kernels and checks that the selected path ran.
