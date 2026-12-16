"""Compare the three FastNEP modes on multiple layouts or a supplied system."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from check_fastnep import fields, model


def fixture(types, orders, bases, lmax, width, version=4, cutoffs="5.2 4.1", zbl=False):
    names = "Ga N Si Al O Li B C".split()[:types]
    nr, na = [n+1 for n in orders]
    kr, ka = [k+1 for k in bases]
    l, four, five = lmax
    dim = nr + na*(l + (four == 2) + (five == 1))
    networks = 1 if version == 3 else types
    weights = ((dim+2)*width + (version == 5))*networks + 1
    rng = np.random.default_rng(82 + types)
    params = np.r_[rng.normal(0, .12, weights),
                   rng.normal(0, .16, types*types*(nr*kr + na*ka)), rng.uniform(.5, 1.2, dim)]
    tag = f"nep{version}" + ("_zbl" if zbl else "")
    header = f"{tag} {types} {' '.join(names)}\n"
    if zbl:
        header += "zbl 1 2.5\n"
    header += (f"cutoff {cutoffs} 240 120\nn_max {nr-1} {na-1}\n"
               f"basis_size {kr-1} {ka-1}\nl_max {l} {four} {five}\nANN {width} 0\n")
    pot = header + "".join(f"{v:.9g}\n" for v in params)
    lines = model(6 if cutoffs == "8 6" else 4, odd=True).splitlines()
    for i in range(2, len(lines)):
        lines[i] = names[rng.integers(types)] + " " + lines[i].split(" ", 1)[1]
    return pot, "\n".join(lines) + "\n"


def cases():
    yield "single", fixture(1, (4, 3), (5, 6), (1, 0, 0), 32, version=3)
    yield "ternary", fixture(3, (5, 4), (7, 4), (2, 2, 1), 17,
                             cutoffs="5.4 4.3 4.9 4.1 5.2 3.7")
    yield "nep5", fixture(5, (4, 6), (6, 5), (3, 2, 0), 31, version=5, zbl=True)
    yield "four56", fixture(4, (10, 8), (12, 12), (4, 2, 0), 50, cutoffs="8 6")
    yield "eight54", fixture(8, (8, 8), (8, 8), (4, 2, 0), 24, cutoffs="4.7 4.7")
    yield "generic", fixture(4, (6, 4), (8, 6), (4, 2, 1), 48)
    for l in range(5, 9):
        yield f"l{l}", fixture(3, (12, 8), (16, 12), (l, 2, 1), 23)


def check(binary, root, pot, xyz):
    results = {}
    # GPUMD would otherwise draw different velocities for each launch.
    velocity = "" if ":vel:R:3" in xyz.splitlines()[1] else "velocity 300 seed 1216\n"
    for mode, expected in (("0", ""), ("1", "AAA"), ("auto", "TTA")):
        d = root / mode
        d.mkdir(parents=True)
        (d/"nep.txt").write_text(pot)
        (d/"model.xyz").write_text(xyz)
        (d/"run.in").write_text(
            f"potential nep.txt\n{velocity}time_step 0.001\nensemble nve\ndump_thermo 1\n"
            "dump_xyz -1 0 1 all.xyz force potential\n"
            "dump_xyz -1 0 2 site.xyz force potential virial\nrun 2\n")
        env = {k: v for k, v in os.environ.items() if k not in ("GPUMD_FASTNEP", "GPUMD_FASTNEP_TRACE")}
        env.update(GPUMD_NEP54=mode, GPUMD_NEP54_TRACE="1")
        run = subprocess.run([binary], cwd=d, text=True, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=150)
        (d/"run.log").write_text(run.stdout)
        if run.returncode:
            raise RuntimeError(f"{d}\n{run.stdout[-1500:]}")
        trace = re.findall(r"FastNEP virial: (total|per-atom)", run.stdout)
        assert "".join("T" if t == "total" else "A" for t in trace) == expected, (d, trace)
        rows, total = fields(d/"all.xyz")
        site, _ = fields(d/"site.xyz")
        n = int(xyz.splitlines()[0])
        assert rows.shape == (2*n, 7) and site.shape == (n, 16)
        results[mode] = dict(force=rows[:, 3:6], energy=rows[:, 6], site=site[:, 7:],
                             total_per_atom=total/n, thermo=np.loadtxt(d/"thermo.out"))
    errors = {}
    for key, value in results["auto"].items():
        ref = results["0"][key]
        assert all(np.isfinite(r[key]).all() for r in results.values())
        np.testing.assert_allclose(value, results["1"][key], atol=1e-7, rtol=1e-9, err_msg=key)
        np.testing.assert_allclose(value, ref, atol=2e-4, rtol=2e-5, err_msg=key)
        errors[key] = {"rmse": float(np.sqrt(np.mean((value-ref)**2))),
                       "max": float(np.max(np.abs(value-ref)))}
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--potential", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if bool(args.model) != bool(args.potential):
        parser.error("--model and --potential must be supplied together")
    root = args.output or Path(tempfile.mkdtemp(prefix="fastnep-layouts-"))
    data = cases() if not args.model else [
        ("supplied", (args.potential.read_text(), args.model.read_text()))]
    summary = {}
    for label, (pot, xyz) in data:
        summary[label] = check(args.binary.absolute(), root/label, pot, xyz)
        print(label, "passed", summary[label]["force"], flush=True)
        (root/"layouts.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
