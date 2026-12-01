# GPU-Sampling OPES runtime

This development branch provides an independent `OPES` route for pyGAS
TorchScript models and manifest-backed AOTInductor packages. It does not
change the existing `GASMD` or `MetaD` TorchScript dictionary ABI.

## Run syntax

```text
OPES GASCVModel.pt|GASCVModel.pt2 GAScfg.yaml [OPES_STATE.pt]
```

The optional fourth argument names an OPES binary checkpoint.
It overrides `opes_state_path`. The runtime loads it and
writes later exact checkpoints back to the same path.  Copy it before the run
if the source checkpoint must remain immutable. Use the same scientific model,
atom ordering, and matching full-step atomic restart.

Required common `GAScfg.yaml` fields are `n_atoms`, `cv_size`, `neighbor_rc`,
`max_neighbors`, `cv_log_interval`, and `cv_log_path`.  The OPES runtime also
reads:

```yaml
opes_max_kernels: 4096
opes_state_interval: 50000
opes_state_path: OPES_STATE.pt
opes_kernels_path: OPES_KERNELS
opes_stop_on_status: false
opes_stop_status: 0
```

`opes_stop_status: 0` means stop on any nonzero model status.  A nonzero value
selects that exact terminal status.  Before a status stop, the runtime writes
the OPES checkpoint and the ordinary atomic restart.

At each global `opes_state_interval`, a status stop, and the end of each run
segment, OPES writes its binary state together with a full-step atomic file.
A zero interval selects segment-end and stop writes only. The atomic path
appends `.xyz` to the entire state path (default `OPES_STATE.pt.xyz`).
Use this file as the input structure and supply the paired state as the
fourth OPES argument. The atomic file contains species, positions, masses,
velocities, periodic boundaries, cell and group labels; floating-point values
use 17 significant digits. Ordinary `dump_restart` keeps its own interval and
text or binary output format. An ordinary restart can be substituted if it
preserves the same full-step atomic state losslessly.

Checkpoint format 2 stores the bias energy, atomic bias forces and nine virial
components actually applied at the completed step, its index and status, and
the coordinates and cell after completing the integration step. The first pre-integration
evaluation restores these contributions once. At a deposition this reproduces
the force evaluated before the kernel update while retaining the updated
kernels for the next step. Starting another `run` in the same process also
reuses the completed OPES evaluation. Neither refresh deposits or logs the
same step again. The runtime checks the full-step coordinates in atom order
and the cell before GPUMD wraps them for the next force evaluation. The
caller must pair the velocities, atom identities, and independent engine or
ensemble restart state. The checkpoint describes one classical configuration;
it does not record separate bias histories for PIMD beads.

Installation writes both files to temporary paths before replacing the old
pair. During the short replacement interval the previous atomic file is kept
as `<state-path>.xyz.previous`. If the process is interrupted during
replacement and the current atomic file is missing or mismatches the binary
state, use the previous atomic file with that state. After the binary state
has been replaced, the regular pair is already current.

An older checkpoint contains only the model state and next step. It loads
with a warning and uses the older initial force reconstruction, which can
change a trajectory split at a deposition. After a completed step the runtime
writes format 2. An unsupported or incomplete versioned checkpoint raises an
error. The model's eight-tensor state ABI remains version 1.

Format 2 readers access each tensor by name. The writer reuses page-locked
host buffers at checkpoint time and stores fields of the same dtype as
separate views into a shared storage. The 17 keys keep their order, dtype,
shape and values. Earlier format-2 readers can load these archives and this
writer can resume earlier format-2 archives.

## Model contract

The legacy `.pt` model exports `initialize_state(capacity)` and accepts a
`Dict[str, Tensor]` containing positions, cell, directed neighbour pairs,
`opes_step`, compressed-kernel tensors, normalization/adaptive statistics, and
compatibility metadata.  It returns updated state, `bias`, `forces`, flat
nine-component `virial`, `cv_now`, `status`, `committor`, and OPES diagnostics.
The `.pt2` adapter exposes the same values through a fixed ordered-tensor ABI;
its eight state tensors keep the exact `.pt` checkpoint schema. This permits
`.pt` to write `OPES_STATE.pt` for a `.pt2` continuation and vice versa. Use
the pyGAS `pygas-check-gpumd-contract` skill before handing over a model.

The C++ runtime checks atom count, neighbour overflow, kernel capacity,
state ABI version, and checkpoint/model metadata.  All failures are explicit;
the OPES cell list emits unique directed pairs for nonperiodic, mixed-PBC, and
small periodic cells.  Kernel-capacity exhaustion
rolls back the attempted update and preserves the
last paired OPES/atomic checkpoint instead of overwriting it from a half-step
MD state.  Increase `opes_max_kernels` and resume from that matching
`OPES_STATE.pt` plus `OPES_STATE.pt.xyz`; smaller checkpoint tensors are padded.

## Files

- `OPES_COLVAR` is a headered trajectory with CVs, instantaneous bias,
  `extra_bias`, `rct`, `zed`, `neff`, compressed-kernel count, work,
  flooding status, and deposition diagnostics.
- `OPES_KERNELS` records actual pre-compression depositions for audit.  It is
  not sufficient for an exact restart.
- `OPES_STATE.pt` stores the post-update model state, next-step index and
  completed-step OPES contributions for restart.
- `OPES_STATE.pt.xyz` is the companion full-step atomic structure.

For reweighting, use the instantaneous total bias.  `rct` and `zed` are
diagnostics and must not be used as time-dependent offsets.

## Supported scope

The model implements PLUMED-style single-walker `OPES_METAD` and
`OPES_METAD_EXPLORE`, compressed Gaussian kernels, OPES-internal adaptive
sigma state (not the removed pyGAS `AdaptiveSigma` helper), mixed
periodic CVs, exact restart, and flooding hooks.  MPI multiple walkers, the
experimental PLUMED kernel neighbour list, and `OPES_EXPANDED` are not part of
this runtime version.

## Restart regression

`tests/gpusampling/test-opes/check_restart.py` exercises a two-carbon NVE
fixture with a distance CV, deposition every two steps and kernel capacity 8.
Pass the built GPU-Sampling executable with `--binary`, the directory
containing `opes.pt`, `opes.pt2` and its manifest with `--bundle`, a carbon
NEP with `--potential`, and a new directory with `--output`. Supply an
earlier executable with `--baseline` to test migration from old files.
`--binary-dump` additionally exercises lossless BXYZ and ZBXYZ restarts on a
`USE_BXYZ=ON` build. The script records per-field errors in `report.json`.
