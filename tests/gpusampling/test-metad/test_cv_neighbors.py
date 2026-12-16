"""Exercise the GASMD side_array contract on the installed GPU-Sampling binary."""

import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict

import pytest

torch = pytest.importorskip("torch")
CASE = Path(__file__).resolve().parent
ROOT = CASE.parents[2]


class PairCheck(torch.nn.Module):
    """Independent, all-pairs MIC check on the current frame of the small fixture."""

    def __init__(self, cutoff: float):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        edges = data["side_array"]
        pos = data["positions"]
        cell = data["cell"]
        assert edges.dim() == 2 and edges.size(1) == 2
        assert edges.dtype == torch.int64 and edges.device == pos.device
        n = pos.size(0)
        if self.cutoff == 0.0:
            assert edges.size(0) == 0
        else:
            dr = pos[:, None, :] - pos[None, :, :]
            dr = dr - torch.round(dr @ torch.linalg.inv(cell)) @ cell
            mask = dr.square().sum(2) < self.cutoff * self.cutoff
            mask.fill_diagonal_(False)
            pairs = torch.nonzero(mask)
            assert bool(torch.all(edges >= 0)) and bool(torch.all(edges < n))
            actual = torch.sort(edges[:, 0] * n + edges[:, 1])[0]
            assert torch.equal(actual, pairs[:, 0] * n + pairs[:, 1])
            assert edges.size(0) > 0
        data["cv_now"] = torch.stack([pos[0, 0], cell[0, 0]])
        data["bias"] = pos.new_zeros(())
        data["forces"] = torch.zeros_like(pos)
        data["virial"] = pos.new_zeros((9,))
        return data


def run_case(path, cutoff, *, reuse=1, capacity=22, fast="auto", restart=False, small=False):
    binary = Path(os.environ.get("GPU_SAMPLING_EXECUTABLE", ROOT / "src" / "gpu-sampling")).resolve()
    shutil.copyfile(CASE / "nep-alanine.txt", path / "nep.txt")
    rows = (CASE / "model.xyz").read_text().splitlines()
    # Some z coordinates cross the periodic face of this triclinic cell.
    size = 14 if small else 26
    rows[1] = (
        f'Lattice="{size} 0 0 0.25 {size} 0 0.1 -0.15 {size}" '
        'Properties=species:S:1:pos:R:3 pbc="T T T"'
    )
    (path / "model.xyz").write_text("\n".join(rows) + "\n")
    torch.jit.script(PairCheck(float(cutoff))).save(str(path / "check.pt"))
    (path / "cv.yaml").write_text(
        f"neighbor_rc: {cutoff}\nmax_neighbors: {capacity}\nreuse_nep_neighbors: {reuse}\n"
        "cv_size: 2\ncv_storage_interval: 2\ncv_log_interval: 1\nmax_cv_nums: 10\n"
    )
    history = ""
    if restart:
        (path / "history.txt").write_text("0 0 0\n")
        history = " history.txt"
    (path / "run.in").write_text(
        f"potential nep.txt\nvelocity 300 seed 42\ntime_step 0.1\nGASMD check.pt cv.yaml{history}\n"
        "ensemble npt_mttk temp 300 300 tri 0 0\ndump_thermo 2\nrun 4\n"
    )
    return subprocess.run(
        [str(binary)], cwd=path, env=dict(os.environ, GPUMD_FASTNEP=fast),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
    )


@pytest.mark.parametrize(
    "cutoff,options,route",
    [
        (0, {"capacity": 0}, "none"),
        (0, {"restart": True}, "none"),
        (3, {"fast": "0"}, "NEP-filter"),
        (3, {"fast": "auto"}, "NEP-filter"),
        (3, {"reuse": 0}, "independent"),
        (3, {"small": True}, "independent"),
        (5, {}, "independent"),
        (6, {}, "independent"),
    ],
)
def test_cv_neighbors(tmp_path, cutoff, options, route):
    result = run_case(tmp_path, cutoff, **options)
    assert result.returncode == 0, result.stdout
    assert f"[GAS-CV] edges={route} " in result.stdout
    assert len((tmp_path / "GASCVlog.txt").read_text().splitlines()) == 5
    assert len((tmp_path / "GASGaussian.txt").read_text().splitlines()) == 2


@pytest.mark.parametrize(
    "cutoff,options,message",
    [
        (-1, {}, "neighbor_rc must be finite"),
        (3, {"capacity": 0}, "Invalid GASMD"),
        (3, {"capacity": 1}, "exceeded max_neighbors"),
        (3, {"capacity": 1, "reuse": 0}, "exceeded max_neighbors"),
        (3, {"reuse": 2}, "reuse_nep_neighbors expects"),
    ],
)
def test_bad_cv_neighbors(tmp_path, cutoff, options, message):
    result = run_case(tmp_path, cutoff, **options)
    assert result.returncode != 0
    assert message in result.stdout, result.stdout
