"""Compare complete and split two-carbon OPES trajectories using real GPUMD.

Requires a matched .pt/.pt2 OPES bundle (distance CV, PACE=2, capacity 8,
two atoms, eight neighbour slots per atom), its manifest, and a carbon NEP.
Use an empty output directory. The optional baseline binary tests old files.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch


INITIAL = (
    '2\nLattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3 pbc="T T T"\n'
    'C 5 6 6 12.011 0.004 0.001 0\nC 6 6 6 12.011 -0.004 -0.001 0\n'
)


def state(folder):
    return torch.jit.load(str(folder / "OPES_STATE.pt"), map_location="cpu").state_dict()


def table(folder, name):
    return np.loadtxt(folder / name, ndmin=2)


def atoms(folder, name="OPES_STATE.pt.xyz"):
    return np.loadtxt(folder / name, skiprows=2, usecols=(1, 2, 3, 5, 6, 7), ndmin=2)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for key in ("binary", "bundle", "potential", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--binary-dump", action="store_true",
                        help="Exercise ordinary binary dumps when GPUMD has USE_BXYZ=1")
    parser.add_argument("--status-fixture", type=Path,
                        help="Optional ready-to-run OPES flooding fixture with terminal status 1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    audit = {}

    def run(name, suffix, steps, previous=None, interval=0, dump=1, baseline=False,
            restart=None, expect_error=None, binary_dump=None, initial=None,
            ensemble="nve", capacity=8):
        folder = args.output / name
        folder.mkdir()
        if previous is None:
            (folder / "model.xyz").write_text(initial or INITIAL)
        else:
            shutil.copyfile(previous / (restart or "OPES_STATE.pt.xyz"), folder / "model.xyz")
            shutil.copyfile(previous / "OPES_STATE.pt", folder / "OPES_STATE.pt")
        artifact = args.bundle.resolve() / ("opes." + suffix)
        config = (
            "n_atoms: 2\ncv_size: 1\nneighbor_rc: 3\nmax_neighbors: 8\n"
            "cv_log_interval: 1\ncv_storage_interval: 1\ncv_log_path: OPES_COLVAR\n"
            f"opes_max_kernels: {capacity}\nopes_state_path: OPES_STATE.pt\nopes_state_interval: {interval}\n"
        )
        (folder / "GAScfg.yaml").write_text(config)
        run_in = (
            f"potential {args.potential.resolve()}\ntime_step 0.1\n"
            f"OPES {artifact} GAScfg.yaml" + (" OPES_STATE.pt" if previous else "") + "\n"
        )
        for count in steps:
            if binary_dump:
                run_in += f"output_format {binary_dump} precision lossless\n"
            run_in += f"ensemble {ensemble}\ndump_restart {dump}\nrun {count}\n"
        (folder / "run.in").write_text(run_in)
        exe = args.baseline if baseline else args.binary
        with (folder / "gpumd.log").open("w") as out:
            result = subprocess.run([str(exe.resolve())], cwd=folder, stdout=out, stderr=subprocess.STDOUT)
        log = (folder / "gpumd.log").read_text(errors="replace")
        if expect_error:
            assert result.returncode != 0 and expect_error in log, log[-2500:]
        elif result.returncode:
            raise RuntimeError(f"{name}: {result.returncode}\n{log[-3500:]}")
        return folder

    def compare(name, full, end, first=None):
        reference, actual = state(full), state(end)
        assert set(reference) == set(actual)
        assert int(actual["next_step"]) == 21 and int(actual["applied_step"]) == 20
        assert int(actual["opes_checkpoint_version"]) == 2
        errors = {}
        for key, ref in reference.items():
            torch.testing.assert_close(actual[key], ref, rtol=1e-10, atol=1e-10)
            errors[key] = float((actual[key] - ref).abs().max())
        for file in ("OPES_COLVAR", "OPES_KERNELS"):
            target = table(end, file)
            if first is not None:
                target = np.vstack((table(first, file), target))
            ref = table(full, file)
            np.testing.assert_array_equal(target[:, 0], ref[:, 0])
            np.testing.assert_allclose(target, ref, rtol=1e-10, atol=1e-10)
            errors[file] = float(np.abs(target - ref).max())
        reference_atoms, actual_atoms = atoms(full), atoms(end)
        np.testing.assert_allclose(actual_atoms, reference_atoms, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(actual["restart_positions"].numpy(), actual_atoms[:, :3])
        errors["position"] = float(np.abs(actual_atoms[:, :3] - reference_atoms[:, :3]).max())
        errors["velocity"] = float(np.abs(actual_atoms[:, 3:] - reference_atoms[:, 3:]).max())
        audit[name] = errors
        print("passed", name, errors["position"], errors["velocity"], flush=True)

    full = {kind: run(kind + "-full", kind, [20]) for kind in ("pt", "pt2")}
    compare("uninterrupted-backends", full["pt"], full["pt2"])
    for cut in (7, 8):
        for src in ("pt", "pt2"):
            first = run(f"{src}-first-{cut}", src, [cut], interval=cut if cut == 8 else 0)
            packet = state(first)
            assert int(packet["applied_step"]) == cut and int(packet["next_step"]) == cut + 1
            header = (first / "OPES_COLVAR").read_text().splitlines()[0].split()[2:]
            last = table(first, "OPES_COLVAR")[-1]
            assert bool(last[header.index("deposited")]) == (cut == 8)
            np.testing.assert_allclose(float(packet["applied_bias"]), last[header.index("bias")])
            np.testing.assert_allclose(float(packet["applied_force"].norm(dim=1).mean()),
                                       last[header.index("mean_bias_force")])
            for dst in ("pt", "pt2"):
                name = f"{src}-to-{dst}-{cut}"
                end = run(name, dst, [20-cut], first)
                compare(name, full[src], end, first)
    evaluator = torch.jit.load(str(args.bundle / "opes.pt"), map_location="cpu")
    for src in ("pt", "pt2"):
        before = state(args.output / f"{src}-first-7")
        after = state(args.output / f"{src}-first-8")
        inputs = {key: value.clone() for key, value in before.items()
                  if key.startswith("opes_") and key != "opes_checkpoint_version"}
        inputs.update(positions=after["restart_positions"].clone(), cell=after["restart_cell"].clone(),
                      side_array=torch.tensor([[0, 1], [1, 0]]), opes_step=torch.tensor(8))
        calculated = evaluator(inputs)
        errors = {}
        for applied, raw in (("applied_bias", "bias"), ("applied_force", "forces"), ("applied_virial", "virial")):
            torch.testing.assert_close(after[applied], calculated[raw], rtol=1e-10, atol=1e-10)
            errors[applied] = float((after[applied] - calculated[raw].detach()).abs().max())
        audit[f"{src}-predeposit-output"] = errors
    multi = run("multi-run", "pt", [8, 12], interval=7)
    compare("multi-run", full["pt"], multi)
    off = run("off-cycle-13", "pt", [13], interval=10, dump=10)
    assert int(state(off)["applied_step"]) == 13
    assert not np.array_equal(atoms(off), atoms(off, "restart.xyz"))
    resumed = run("off-cycle-resume", "pt", [7], off)
    compare("off-cycle-final", full["pt"], resumed, off)
    run("wrong-atomic-step", "pt", [1], off, restart="restart.xyz",
        expect_error="geometry does not match")
    if args.binary_dump:
        for kind in ("bxyz", "zbxyz"):
            binary = run(f"{kind}-dump", "pt2", [8], interval=8, dump=8, binary_dump=kind)
            for file in ("OPES_STATE.pt.xyz", f"restart.{kind}"):
                label = f"{kind}-resume-{file}"
                end = run(label, "pt", [12], binary, restart=file)
                compare(label, full["pt2"], end, binary)
    else:
        audit["binary-dump"] = "not_run; requires --binary-dump and a USE_BXYZ=1 build"
    npt = "npt_ber 300 300 100 1 100 1000"
    barostat = run("barostat-8", "pt", [8], interval=8, ensemble=npt)
    assert not torch.equal(state(barostat)["restart_cell"], torch.eye(3, dtype=torch.float64) * 12)
    accepted = run("barostat-resume", "pt", [1], barostat, ensemble=npt)
    assert int(state(accepted)["applied_step"]) == 9
    audit["barostat-full-step-geometry"] = "matched; next step evaluated"
    fast = INITIAL.replace("0.004 0.001", "0.6 0.001").replace("-0.004 -0.001", "-0.6 -0.001")
    failed = run("capacity", "pt", [8], initial=fast, interval=1, capacity=1,
                 expect_error="OPES kernel capacity exceeded")
    last_valid = int(state(failed)["applied_step"])
    assert 2 <= last_valid < 8
    assert int(table(failed, "OPES_COLVAR")[-1, 0]) == last_valid
    resumed = run("capacity-expand", "pt", [8-last_valid], failed)
    assert int(state(resumed)["applied_step"]) == 8
    audit["capacity-preservation"] = {"last_paired_step": last_valid}
    for name, key, value, reason in (
        ("unknown-format", "opes_checkpoint_version", torch.tensor(99), "Unsupported OPES checkpoint format"),
        ("bad-step", "applied_step", torch.tensor(42), "Inconsistent OPES checkpoint"),
        ("bad-shape", "applied_force", torch.zeros((2, 2)), "Invalid OPES checkpoint tensor"),
    ):
        damaged = args.output / (name + "-input")
        damaged.mkdir()
        shutil.copyfile(off / "OPES_STATE.pt.xyz", damaged / "OPES_STATE.pt.xyz")
        altered = state(off)
        altered[key] = value
        module = torch.nn.Module()
        for field, tensor in altered.items():
            module.register_parameter(field, torch.nn.Parameter(tensor, requires_grad=False))
        torch.jit.script(module).save(str(damaged / "OPES_STATE.pt"))
        run(name, "pt", [1], damaged, expect_error=reason)
        audit[name] = "rejected"
    if args.baseline:
        old = run("legacy-8", "pt", [8], baseline=True, interval=8, dump=8)
        assert "opes_checkpoint_version" not in state(old)
        old_end = run("legacy-8-resume", "pt", [12], old, restart="restart.xyz")
        assert "Legacy checkpoint" in (old_end / "gpumd.log").read_text()
        assert int(state(old_end)["opes_checkpoint_version"]) == 2
        assert int(state(old_end)["next_step"]) == 21
        audit["legacy-upgrade"] = {
            "position_difference_from_full": float(np.abs(atoms(old_end)[:, :3] - atoms(full["pt"])[:, :3]).max())
        }
    if args.status_fixture:
        fixture = args.status_fixture
        stop = args.output / "status-stop"
        stop.mkdir()
        for filename in ("model.xyz", "GASCVModel.pt", "GAScfg.yaml", "nep-alanine.txt", "run.in"):
            shutil.copyfile(fixture / filename, stop / filename)
        with (stop / "gpumd.log").open("w") as out:
            subprocess.run([str(args.binary.resolve())], cwd=stop,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        saved = state(stop)
        assert int(saved["applied_status"]) == 1 and int(saved["applied_step"]) == 1
        assert (stop / "restart.xyz").read_bytes() == (stop / "OPES_STATE.pt.xyz").read_bytes()
        audit["status-stop"] = {"applied_step": 1, "status": 1}
    audit["binary_sha256"] = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    (args.output / "report.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
