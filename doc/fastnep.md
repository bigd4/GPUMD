# FastNEP for GPUMD and GPU-Sampling

The optional CUDA path evaluates the complete NEP4 model and uses the existing
GPUMD neighbor search and integrator. It needs no new input keywords, weights
or dependencies. Run one of the following from a calculation directory.

```sh
GPUMD_NEP54=auto /path/to/gpumd
GPUMD_NEP54=auto /path/to/gpu-sampling
```

Both drivers also accept their usual input filenames and options.
The model must be a two-species NEP4 energy model without ZBL, with both
cutoffs equal to 5 Å for both species, `n_max 8 8`, `basis_size 8 8`,
`l_max 4 2 0` and `ANN 50 0`. The actual coefficients are loaded at runtime.
Small boxes, unsupported models, B projection, partitioned force ranges and
the separate multi-GPU implementation keep their original computation.

| GPUMD_NEP54 | Behavior for a supported single-GPU force call |
|---|---|
| unset or `0` | Original implementation |
| `1` | Fused kernels with all nine per-atom virial components |
| `auto` or `global` | Fused kernels with automatic virial selection during MD |

The activation message is printed on the first eligible large-box evaluation.
Set `GPUMD_NEP54_TRACE=1` only for diagnosis. It reports the virial route for
each fused call, including the initial force evaluation before each run.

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

The fused kernels share radial basis evaluation across three orders, reuse
angular moment derivatives at a center, and compute radial and angular forces
together. No model approximation or cross-step force reuse is involved.
Floating-point order changes, so trajectories can diverge over time.

## Regression check

```sh
python tests/fastnep/check_fastnep.py --binary /path/to/gpumd
python tests/fastnep/check_fastnep.py --binary /path/to/gpu-sampling
```

The checker requires NumPy and a CUDA GPU. It generates numerical test data.
Use `--potential /path/to/nep.txt` for an additional check with a matching
Ga/N model. Each run writes a fresh directory with traces, inputs and
comparisons. The test checks pressure, global and per-atom XYZ values, mixed
output intervals, consecutive runs, group measurements, an incomplete final
block, a small box and an incompatible cutoff.
