# Neighbor lists for GASMD and MetaD

The `neighbor_rc` setting in the sampling configuration controls only the
pairs sent to the bias model. The physical potential still evaluates its own
neighbors. These settings apply to the `GASMD` and `MetaD` keywords.

## Coordinate-only models

For a CV that depends on positions, the cell, or fixed atom indices and
does not need any edges, set the following in the existing configuration.

```yaml
neighbor_rc: 0
```

The sampler skips the CV neighbor buffers, search, capacity reduction and
pair packing. It passes an empty CUDA int64 tensor of shape `[0, 2]` as
`side_array`. The model still runs on every force evaluation. This is an
explicit declaration by the user. A coordination CV or another model
that needs edges can silently give incorrect results with an empty list.
Keep the original `max_neighbors` for a packaged AOTI model so its manifest
capacity still matches, and check that it accepts zero active edges.

## Distance-based models

For positive cutoffs, the sampler can filter the radial list just computed
by NEP or FastNEP. This example requests directed pairs closer than 3 Å.

```yaml
neighbor_rc: 3.0
reuse_nep_neighbors: 1
max_neighbors: 64
```

Reuse is enabled by default. The eligible layout is a two-potential sum
with one full-system, single-GPU NEP energy evaluation immediately before
one sampling model. It requires a fully periodic large cell and coverage
for every species pair. The check reserves room for floating-point errors
and changes in the cell since the global neighbor list was built. At a
cutoff tie, on a small or nonperiodic cell, or without guaranteed coverage,
the sampler uses the independent CV search.

The filter reads the source only during that force call. It recomputes
minimum-image distances for the current positions and cell, applies the
same strict cutoff as the independent search, and writes to separate
storage. `max_neighbors` is the per-center capacity for retained CV pairs.
Overflow raises an error before the model sees the list.

Pair order can differ between searches. Set `reuse_nep_neighbors: 0` to
retain independent construction for models that depend on the original
order, or when scanning a much longer physical list costs more than a
dedicated search. The log prints `[GAS-CV] edges=none`, `NEP-filter`, or
`independent` when the route changes.

## Verification

With a CUDA-enabled PyTorch installation and pytest, run the integration
tests from the repository root.

```bash
GPU_SAMPLING_EXECUTABLE=/path/to/gpu-sampling \
  python -m pytest -q tests/gpusampling/test-metad/test_cv_neighbors.py
```

The scripted test compares sorted directed pairs against an independent
all-pairs calculation at each step of a short triclinic NPT run. It also
exercises empty input, history loading, fallback and invalid capacities.
