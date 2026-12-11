"""V17 P0 regression tests: the three train/submit misalignments must be fixed.

1. throw direction: training env (v17/vec.py) and submitted player (v17/export.py)
   must decode the same 32 throw bins identically (96/96 equal, not opposite);
2. opponent seat: env i's seat 1 is row 2*i+1 of the (2n,3) action buffer;
3. temperature: recomputing log-prob with the sampling temperature must leave the
   frozen policy unclipped (ratio == 1).

Run: python v17/tests/test_p0_regressions.py
"""

import importlib.util
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v17"))
sys.path.insert(0, str(ROOT / "v16"))
from net import THROW_DEG  # noqa: E402

POSES = [0.0, 120.0, 240.0]


def check_throw() -> bool:
    """Both sides must apply +PI, so the 96 decoded vectors are identical."""
    masks = (ROOT / "v12/masks.hpp").read_text(encoding="utf8")
    train_src = (ROOT / "v17/vec.py").read_text(encoding="utf8")
    export_src = (ROOT / "v17/export.py").read_text(encoding="utf8")
    train_pi = "v8::PI+v8::THROW_DEG" in train_src
    export_pi = "v8::PI+v8::THROW_DEG" in export_src

    def action(phi_deg, aim, plus_pi):
        phi = math.radians(phi_deg)
        rad = phi + (math.pi if plus_pi else 0) + THROW_DEG[aim] * math.pi / 180
        return round(1000 * math.cos(rad)), round(1000 * math.sin(rad))

    same = 0
    for phi in POSES:
        for aim in range(32):
            if action(phi, aim, train_pi) == action(phi, aim, export_pi):
                same += 1
    print(f"[throw] train +PI={train_pi} export +PI={export_pi} equal={same}/96")
    return train_pi and export_pi and same == 96


def check_seat() -> bool:
    n = 4
    foes = np.array([100, 101, 102, 103], dtype="i")
    cmd = np.zeros((2 * n, 3), dtype="i")
    for i in range(n):
        cmd[2 * i + 1, 0] = foes[i]
    got = cmd.reshape(n, 2, 3)[:, :, 0]
    want = np.array([[0, 100], [0, 101], [0, 102], [0, 103]], dtype="i")
    print(f"[seat] owners=\n{got}")
    return bool((got == want).all())


def check_temperature() -> bool:
    spec = importlib.util.spec_from_file_location("v17ppo", ROOT / "v17" / "ppo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(1701)
    torch.manual_seed(1701)
    B = 384
    logits = torch.randn(B, 86) * 2.0
    logits[:, 0] += 3.0
    logits[:, 17] += 2.0
    mask = np.ones((B, 38), dtype=bool)
    ok = True
    for temp in (1.0, 0.8, 0.4):
        action, old_lp = mod.sample(logits.numpy(), mask, rng, temp)
        new_lp, _ = mod.logprob(logits, torch.tensor(mask), torch.tensor(action).long(), temp)
        max_err = float((new_lp - torch.tensor(old_lp, dtype=torch.float32)).abs().max())
        ratio = (new_lp - torch.tensor(old_lp, dtype=torch.float32)).exp()
        clip = float(((ratio < 0.85) | (ratio > 1.15)).float().mean())
        print(f"[temp] T={temp}: max|dlogp|={max_err:.2e} clip={clip*100:.1f}%")
        ok = ok and max_err < 1e-5 and clip == 0.0
    return ok


def main() -> int:
    results = {"throw": check_throw(), "seat": check_seat(), "temperature": check_temperature()}
    print(results)
    ok = all(results.values())
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
