"""GPUMD/GPU-Sampling FastNEP regression. Requires CUDA and NumPy.

Run with --binary /path/to/gpumd or /path/to/gpu-sampling. Use --potential
for a matching NEP4 file, otherwise generate a deterministic numerical fixture.
No training data or external model is required.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


def potential():
    rng = np.random.default_rng(82)
    params = np.r_[rng.normal(0, 0.13, 5601), rng.normal(0, 0.17, 648), np.ones(54)]
    return ("nep4 2 Ga N\ncutoff 5 5 96 96\nn_max 8 8\nbasis_size 8 8\n"
            "l_max 4 2 0\nANN 50 0\n" + "".join(f"{v:.9g}\n" for v in params))


def model(rep, odd=False):
    fcc = np.array([[0,0,0], [0,.5,.5], [.5,0,.5], [.5,.5,0]])
    box = np.eye(3) * (4.5 * rep)
    box[1, 0], box[2, 1] = 0.25, -0.19
    lines = []
    rng = np.random.default_rng(2026)
    for base in np.indices((rep,)*3).reshape(3, -1).T:
        for p in fcc:
            for t, name in enumerate(('Ga', 'N')):
                r = (base+p+.04+.25*t) @ box / rep + rng.normal(0, .025, 3)
                v = rng.normal(0, .001, 3)
                lines.append(name+' '+' '.join(map(str, [*r, *v, t])))
    if odd:
        lines.pop()
    return (f'{len(lines)}\nLattice="'+' '.join(map(str, box.ravel()))+
            '" Properties=species:S:1:pos:R:3:vel:R:3:group:I:1 pbc="T T T"\n' +
            '\n'.join(lines)+'\n')


def fields(path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    assert len(lines) % (n+2) == 0
    rows, tensors = [], []
    for offset in range(0, len(lines), n+2):
        assert int(lines[offset]) == n
        tensors.append([float(x) for x in re.search(r'virial="([^"]+)"', lines[offset+1])[1].split()])
        rows.extend([float(x) for x in s.split()[1:]] for s in lines[offset+2:offset+n+2])
    return np.array(rows), np.array(tensors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--potential', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--bias', type=Path, help='optional 511-atom TorchScript test bias')
    args = parser.parse_args()
    binary = args.binary.absolute()
    root = args.output or Path(tempfile.mkdtemp(prefix='gpumd-fastnep-'))
    root.mkdir(exist_ok=True, parents=True)
    model_text = args.potential.read_text() if args.potential else potential()
    nve = 'ensemble nve\ndump_thermo 1\n'
    npt = 'ensemble npt_ber 300 300 100 1 1 1 0 0 0 200 200 200 100 100 100 1000\ndump_thermo 1\n'
    plain = 'dump_xyz -1 0 1 atm.xyz force potential\n'
    cases = {
        'nve': (nve+plain+'run 5\n', 'TTTTTT'),
        'npt': (npt+plain+'run 5\n', 'TTTTTT'),
        'mixed': (nve+'dump_xyz -1 0 2 atoms.xyz force potential virial\n'
                  'dump_exyz 1 0 1 1\nrun 5\n'+nve+plain+'run 3\n', 'TTATATTTTT'),
        'groups': (nve+'compute 0 3 1 virial jp\nrun 6\n', 'TTTATTA'),
        'nonlocal': (nve+'compute 0 1 1 temperature potential\nrun 3\n', 'TTTT'),
        'small': (nve+plain+'run 3\n', ''),
        'changed_cutoff': (nve+plain+'run 3\n', 'TTTT'),
    }
    if args.bias:
        cases['bias'] = (f'MetaD {args.bias.absolute()} GAScfg.yaml\n'+npt+plain+'run 5\n','TTTTTT')
    summary = {}
    for case, (commands, route) in cases.items():
        obs = {}
        for mode in ('0','1','auto'):
            d = root / case / mode
            d.mkdir(parents=True)
            (d/'model.xyz').write_text(model(2 if case == 'small' else 4, odd=case!='small'))
            pot = model_text
            if case == 'changed_cutoff':
                pot = re.sub(r'(?m)^cutoff\s+\S+\s+\S+', 'cutoff 4.9 4.9', pot)
                assert pot != model_text
            (d/'nep.txt').write_text(pot)
            (d/'run.in').write_text('potential nep.txt\ntime_step 0.1\n'+commands)
            if case=='bias':
                (d/'GAScfg.yaml').write_text('n_atoms: 511\ncv_size: 1\nmax_neighbors: 128\n'
                    'neighbor_rc: 5\ncv_log_interval: 1\ncv_storage_interval: 100\nmax_cv_nums: 100\n')
            run = subprocess.run([binary], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, env=dict(os.environ, GPUMD_FASTNEP=mode,
                                                     GPUMD_FASTNEP_TRACE='1'), timeout=120)
            (d/'run.log').write_text(run.stdout)
            if run.returncode:
                raise RuntimeError(f'{d}\n{run.stdout[-1200:]}')
            actual = ''.join('T' if t=='total' else 'A' for t in
                             re.findall(r'FastNEP virial: (total|per-atom)', run.stdout))
            expected = {'0':'', '1':'A'*len(route), 'auto':route}[mode]
            assert expected == actual, (case,mode,expected,actual)
            parts = {'thermo':np.loadtxt(d/'thermo.out',ndmin=2)}
            if 'compute ' in commands:
                parts['group'] = np.loadtxt(d/'compute.out',ndmin=2)
            if case == 'nonlocal':
                # NVE has no heat baths. Check both trailing columns independently
                # of the comparison between kernels, including the stock path.
                assert parts['group'].shape == (3, 6)
                np.testing.assert_array_equal(parts['group'][:, -2:], np.zeros((3, 2)))
            for file in ('atm.xyz','atoms.xyz','dump.xyz'):
                if file in commands or (file=='dump.xyz' and 'dump_exyz' in commands):
                    parts[file], parts[file+'_W'] = fields(d/file)
            assert all(x.size and np.isfinite(x).all() for x in parts.values())
            obs[mode] = parts
        errors = {}
        for key, arr in obs['auto'].items():
            for mode in ('0','1'):
                ref = obs[mode][key]
                # The comparison includes printed XYZ totals and sums over groups.
                atol = 0.0 if not route else (5e-7 if mode=='1' else
                    (3e-3 if key.endswith('_W') or key=='group' else 2e-4))
                np.testing.assert_allclose(arr, ref, atol=atol, rtol=0, err_msg=f'{case} {key} {mode}')
                errors[mode+'_'+key] = float(np.max(np.abs(arr-ref)))
        summary[case] = dict(trace=route, max_abs=errors)
        print(case, route or 'stock', 'passed',flush=True)
    (root/'checks.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
