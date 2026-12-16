"""Check the GPUMD HotPP CUDA bridge against ASE and eager FP64 autograd.

Run with a HotPP native_cuda checkout on PYTHONPATH (including its unittests).
No external datasets or saved model objects are required.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list
from hotpp.native_cuda.archive import export_model
from hotpp.utils import EnvPara
from unittests.test_fused_trajectory import _model


def frames():
    # Same N, different active edges and boxes. Exercise an empty graph,
    # strict cutoff, growth and shrinkage, mixed PBC and periodic self images.
    a = Atoms("GaNGaNGaNNGa", positions=[[6*i, 0, 0] for i in range(8)],
              cell=[57, 17, 16], pbc=False)
    yield a.copy()
    a.positions[1, 0] = 5.
    yield a.copy()
    a.positions[1, 0] = 2.3
    yield a.copy()
    a.set_cell([[4.2, .3, -.1], [.8, 5.1, .2], [-.4, .5, 4.7]])
    a.set_scaled_positions([[x, y, z] for x in (.12, .62) for y in (.15, .62) for z in (.08, .53)])
    a.pbc = True
    yield a.copy()
    a.positions[0] += 3 * a.cell[0] - 5 * a.cell[2]
    yield a.copy()
    a.pbc = [True, False, True]
    yield a.copy()
    a.set_cell([[17., .5, -.1], [1.2, 13.2, -.8], [-1., 2., 12.3]])
    a.pbc = True
    yield a[[1, 0, 6, 3, 2, 5, 4, 7]]


def encode(images, symbols):
    lines = [f"{len(images[0])} {len(images)}"]
    for a in images:
        lines.append(" ".join(map(str, a.pbc.astype(int))))
        lines.append(" ".join(map(str, a.cell.array.T.flat)))
        for s, r in zip(a.get_chemical_symbols(), a.positions):
            lines.append(" ".join([str(symbols.index(s)), *map(str, r)]))
    return "\n".join(lines) + "\n"


def check_frame(model, atoms, edges, result):
    i, j, d, shift = neighbor_list("ijDS", atoms, float(model.cutoff))
    assert len(edges) == len(i)
    # Compare directed pairs with their lattice images, including multiplicity.
    def ordered(table):
        return table[np.lexsort(table.round(9).T[::-1])]
    if len(i):
        np.testing.assert_allclose(ordered(edges), ordered(np.column_stack((i, j, d))),
                                   atol=2e-12, rtol=0)
    n = len(atoms)
    pos = torch.tensor(atoms.positions, requires_grad=True)
    offsets = torch.tensor(shift @ atoms.cell.array, requires_grad=True)
    inputs = dict(coordinate=pos, offset=offsets,
                  atomic_number=torch.tensor(atoms.numbers, dtype=torch.long),
                  idx_i=torch.tensor(i), idx_j=torch.tensor(j), n_atoms=torch.tensor([n]),
                  batch=torch.zeros(n, dtype=torch.long))
    sites = model(inputs, ["site_energy"], create_graph=False)["site_energy_p"]
    if len(i):
        dx, dg = torch.autograd.grad(sites.sum(), (pos, offsets))
        # GPUMD's many-body stress belongs to the destination of each edge.
        v = np.zeros((n, 3, 3))
        np.add.at(v, j, -d[:, :, None] * dg.numpy()[:, None, :])
        ref_f = -dx.numpy()
    else:
        ref_f, v = np.zeros((n, 3)), np.zeros((n, 3, 3))
    ref_v = v.reshape(n, 9)[:, [0, 4, 8, 1, 2, 5, 3, 6, 7]]
    expected = np.column_stack((sites.detach().numpy().ravel(), ref_f, ref_v))
    assert np.isfinite(result).all() and np.isfinite(expected).all()
    error = np.abs(result - expected)
    limits = [1.e-4] + [1.e-3]*12
    assert (error <= limits).all(), error.max(axis=0)
    return dict(edges=len(i), site_max=float(error[:, 0].max()),
                force_max=float(error[:, 1:4].max()), virial_max=float(error[:, 4:].max()))


def validate(probe, model, images, path, symbols, compensated, mode=""):
    path.mkdir(parents=True, exist_ok=True)
    archive, mapping = path/"model.hotpp", path/"map.in"
    if not archive.exists():
        export_model(model, archive, compensated=compensated)
    mapping.write_text(f"hotpp_native {len(symbols)} " + " ".join(symbols) + "\n" + mode)
    fixture = encode(images, symbols)
    cmd = [str(probe), str(mapping), str(archive), "0"]
    proc = subprocess.run(cmd, text=True, input=fixture, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    if "verbose 0" in mode:
        assert "HotPP" not in proc.stdout
    elif "verbose 2" in mode:
        assert "mean neighbors" in proc.stdout and "mean inference" in proc.stdout
        assert "Device buffers (MiB)" in proc.stdout
        assert "Neighbor graph captured" not in proc.stdout
    else:
        assert "Tensor Core body" in proc.stdout and "mean inference" not in proc.stdout
        if not mode:
            assert "Edge capacity increased" in proc.stdout and "captured #2" in proc.stdout
    groups = []
    for line in proc.stdout.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "frame":
            groups.append(([], [], int(fields[3])))
        elif fields[0] in ("edge", "atom"):
            groups[-1][int(fields[0] == "atom")].append(list(map(float, fields[1:])))
    assert len(groups) == len(images)
    model = model.double()
    checks = []
    for image, (edges, atoms, capacity) in zip(images, groups):
        result = check_frame(model, image, np.array(edges), np.array(atoms))
        checks.append(dict(capacity=capacity, **result))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(913)
    EnvPara.ELEMENTS = [7, 31]
    EnvPara.ELEMENT_MODE = "none"
    EnvPara.CONV_MODE = "node_j"
    EnvPara.EDGE_UPDATE_MODE = "no_update"
    EnvPara.SHARE_RADIAL_PARA = False
    EnvPara.FLOAT_PRECISION = torch.float32
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for width in (16, 32, 64, 128):
            model = _model(width)
            checks = validate(args.probe, model, list(frames()), Path(tmp)/str(width),
                              ["Ga", "N"], width in (32, 64))
            assert [x["edges"] for x in checks[:3]] == [0, 0, 2]
            assert checks[3]["capacity"] > checks[2]["capacity"]
            assert checks[-1]["capacity"] == checks[3]["capacity"]
            results[width] = checks
            if width == 32:
                images = list(frames())
                peak = max(r["edges"] for r in checks)
                fixed = validate(args.probe, model, images, Path(tmp)/"32",
                                 ["Ga", "N"], True, f"fixed_capacity {peak}\nverbose 0\n")
                assert all(r["capacity"] == peak for r in fixed)
                # Start with a dense frame and replay with updated coordinates and cell.
                auto = validate(args.probe, model, images[3:], Path(tmp)/"32",
                                ["Ga", "N"], True, "fixed_capacity auto\ncapacity_factor 1.5\n"
                                "neighbor_graph 0\nworkspace_limit_mb 64\nverbose 2 # profile\n")
                assert auto[0]["capacity"] == int(peak * 1.5)
                assert all(r["capacity"] >= peak for r in auto)
                results["fixed"] = fixed
                results["fixed_auto"] = auto
                for text, expected in [
                    ("hotpp_native 2 Ga N\nfixed_capacity 1\n", "fixed_capacity exceeded"),
                    ("hotpp_native 2 Ga N\nverbose 3\n", "Invalid HotPP verbose"),
                    ("hotpp_native 2 Ga N\nverbose 1\nverbose 0\n", "duplicate HotPP"),
                    ("hotpp_native 2 Ga N\ncapacity_factor nan\n", "Invalid HotPP capacity_factor"),
                    ("hotpp_native 2 Ga N\nworkspace_limit_mb 1\n", "workspace needs"),
                    ("hotpp_native 2 Ga N\ncompensated 1\n", "when exporting"),
                    ("hotpp_native 2 Ga Ga\n", "Duplicate HotPP element"),
                    ("hotpp_native 2 Ga O\n", "Element not in the HotPP archive"),
                ]:
                    folder = Path(tmp)/"32"
                    mapping = folder/"bad.in"
                    mapping.write_text(text)
                    proc = subprocess.run([str(args.probe), str(mapping), str(folder/"model.hotpp"), "0"],
                                          text=True, input=encode(images, ["Ga", "N"]), capture_output=True)
                    assert proc.returncode and expected in proc.stdout + proc.stderr, proc.stderr
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
