"""Archived until the original average-mode reference has been checked."""

from subprocess import run

import numpy as np

from test_dump_observer import CASE, GPUMD, _copy_files, _load_observer_files


def test_average_single_species(tmp_path):
    test_folder = CASE / 'carbon_average'
    files = [
        'C_2022_NEP3.txt',
        'C_2022_NEP3_MODIFIED.txt',
        'model.xyz',
        'reference_observer0.xyz',
        'reference_observer1.xyz',
        'run.in'
    ]
    _copy_files(files, test_folder, tmp_path)
    run(GPUMD, cwd=tmp_path, check=True)
    df, ref_df = _load_observer_files(tmp_path, mode='average')
    atol = 1e-8  # Anything smaller is considered ~0
    rtol = 1e-7
    assert np.all(np.isclose(
        a=df['energy0_exyz'],
        b=df['energy0_thermo'],
        atol=atol,
        rtol=rtol
    )), 'Energies should be consistent between exyz and thermo'

    # Compare to reference

    energy = np.vstack([ref_df['energy_ref0'], ref_df['energy_ref1']]).mean(axis=0)
    forces = np.vstack([ref_df['forces_ref0'], ref_df['forces_ref1']]).mean(axis=0)
    atol = 1e-4  # should be close to reference
    rtol = 1e-3
    print("Energy")
    for f in range(4):
        print(f"Step {f}")
        print("\tPred=Ref".ljust(16), df['energy0_exyz'][f], '?=', energy[f])
        print("\tPred1, pred2".ljust(16), ref_df['energy_ref0'][f], ', ', ref_df['energy_ref1'][f])
        assert np.all(np.isclose(
            a=df['energy0_exyz'][f],
            b=energy[f],
            atol=atol,
            rtol=rtol
        )), 'Energies should match reference; did you compile with DDEBUG?'
        assert np.all(np.isclose(
            a=df['forces0_exyz'][f],
            b=forces[f],
            atol=atol,
            rtol=rtol
        )), 'Forces should match reference; did you compile with DDEBUG?'
