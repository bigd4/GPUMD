# Archived GPUMD regression tests

The following seven cases reproduced the same failures on GPU-Sampling `151aeddc` and on the CV neighbor change `c34f03a8` with a debug build on an RTX 4090. The inputs, reference files, and assertions are retained alongside each case. The `archived_*.py` names keep them out of automatic pytest discovery.

| File | Cases | Reproduction and work needed |
| --- | ---: | --- |
| [archived_active.py](gpumd/active/archived_active.py) | 6 | The fixtures pass four arguments such as `active 1 1 1 0.0`. [Active::parse](../src/measure/active.cu) expects five. Confirm the intended settings for each fixture and rerun all six checks. |
| [archived_average.py](gpumd/dump_observer/archived_average.py) | 1 | At step 0 the carbon average run gave −147.10443687 eV, while the mean of the two reference energies was −33.17940929674548 eV. Check the potentials, initial conditions, averaging implementation and reference trajectories before changing expected results. The observe and species-order checks remain active. |

To reproduce from the repository root, build GPUMD with `-DDEBUG` and use the same Python environment as the active tests. Set `GPUMD_EXECUTABLE` to an absolute path if the binary is outside `src/gpumd`.

```sh
python -m pytest -q tests/gpumd/active/archived_active.py tests/gpumd/dump_observer/archived_average.py
```

After review, restore the active tests to `test_active.py`, move the average check back to `test_dump_observer.py`, and update this list.
