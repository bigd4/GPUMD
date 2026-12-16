"""Benchmark a trusted .hotpp archive, one XYZ/POSCAR and a local CUDA build.

The C++ probe accepts GPUMD type indices. It measures native CUDA graph replay,
the same network with GPUMD outputs, then the entire potential including
neighbor reconstruction. MD throughput comes from the actual executable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from ase.io import read, write


def benchmark(args):
    a = read(args.structure, format=args.format)
    symbols = sorted(set(a.get_chemical_symbols()))
    lines = [f"{len(a)} 1", " ".join(map(str, a.pbc.astype(int))),
             " ".join(map(str, a.cell.array.T.ravel()))]
    for element, r in zip(a.get_chemical_symbols(), a.positions):
        lines.append(" ".join([str(symbols.index(element)), *map(str, r)]))
    model = args.archive.resolve()
    build = args.build.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/"map.in").write_text(f"hotpp_native {len(symbols)} " + " ".join(symbols) +
                                     ("\n" if args.dynamic else "\nfixed_capacity auto\n"))
        (folder/"model.hotpp").symlink_to(model)
        probe = subprocess.run([build/"hotpp-probe", "map.in", "model.hotpp", str(args.steps)],
                               text=True, cwd=tmp, input="\n".join(lines)+"\n",
                               stdout=subprocess.PIPE, check=True).stdout
        phases = np.array([[float(v) for v in line.split()[1:]]
                           for line in probe.splitlines() if line.startswith("ms ")])
        assert phases.shape == (7, 3) and (phases > 0).all()
        used, capacity = map(int, re.search(r"frame 0 (\d+) (\d+)", probe).groups())
        workspace = int(re.search(r"(\d+) workspace bytes", probe).group(1))
        # Seed explicit velocities so that repeats start in the same state.
        rng = np.random.default_rng(913)
        velocities = rng.normal(size=(len(a),3)) * np.sqrt(8.617333262e-5*300/a.get_masses()[:,None])
        velocities -= np.average(velocities, axis=0, weights=a.get_masses())
        a.arrays["vel"] = velocities * .09822694788464063
        write(folder/"model.xyz", a, format="extxyz", columns=["symbols","positions","vel"],
              write_results=False, write_info=False)
        def window(steps):
            # Thermo reads back the final step, fencing the GPU before GPUMD
            # stops its CPU timer. Do this even in the discarded warm-up.
            return f"ensemble nve\ndump_thermo {steps}\nrun {steps}\n"
        text = f"potential map.in model.hotpp\ntime_step {args.dt}\n"
        (folder/"run.in").write_text(text + window(30) + 7*window(args.steps))
        md = subprocess.run([build/args.executable], cwd=tmp, text=True,
                            stdout=subprocess.PIPE, check=True).stdout
        runs = re.findall(r"Time used for this run = ([0-9.eE+-]+) second", md)
        assert len(runs) == 8 and md.count("HotPP CUDA graph:") >= 1
        thermo = np.loadtxt(folder/"thermo.out", ndmin=2)
        assert thermo.shape[0] == 8 and np.isfinite(thermo).all()
        ms = np.array(runs[1:], dtype=float)*1000/args.steps
        result = dict(atoms=len(a), edges=used, capacity=capacity,
                      workspace_bytes=workspace, archive_bytes=model.stat().st_size,
                      model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                      structure_sha256=hashlib.sha256(args.structure.read_bytes()).hexdigest(),
                      dynamic=args.dynamic, steps=args.steps, dt_fs=args.dt, executable=args.executable,
                      md_captures=md.count("HotPP CUDA graph:"))
        for key, values in zip(("native","per_atom","potential","md"), [*phases.T,ms]):
            result[key] = dict(median_ms=float(np.median(values)),
                               p95_ms=float(np.percentile(values,95)),
                               atom_steps_s=float(1000*len(a)/np.median(values)),
                               windows_ms=values.tolist())
        result["potential_throughput_fraction"] = (result["native"]["median_ms"] /
                                                   result["potential"]["median_ms"])
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("structure", type=Path)
    p.add_argument("--format")
    p.add_argument("--executable", choices=("gpumd", "gpu-sampling"), default="gpu-sampling")
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--dt", type=float, default=.01, help="MD timing step in fs")
    cfg = p.parse_args()
    if cfg.steps <= 0 or not 0 < cfg.dt < float("inf"):
        p.error("steps and dt must be positive and finite")
    print(json.dumps(benchmark(cfg), indent=2))
