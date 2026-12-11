"""V17 P0: verify the temperature mismatch in the PPO update.

v15/ppo.py samples with `logits / temp` but recomputes log-probabilities with the
raw `logits`. With frozen weights the ratio should be exactly 1, but the
temperature gap puts many samples outside the PPO clip range, so the first
update is already "clipped" even though nothing changed.

Run: python v17/tests/test_temperature.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v15"))

# import the exact functions from the trainer under test
import importlib.util

spec = importlib.util.spec_from_file_location("v15ppo", ROOT / "v15" / "ppo.py")
v15ppo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v15ppo)

sample, logprob = v15ppo.sample, v15ppo.logprob

# Build a batch of logits that mimics a peaked policy (86-dim heads).
rng = np.random.default_rng(0)
torch.manual_seed(0)
B = 384
logits = torch.randn(B, 86) * 2.0
logits[:, 0] += 3.0        # bias move toward a common direction
logits[:, 17] += 2.0       # bias act toward A_NONE
mask = np.ones((B, 38), dtype=bool)


def clip_fraction(temp: float) -> float:
    action, old_lp = sample(logits.numpy(), mask, rng, temp)
    a = torch.tensor(action).long()
    new_lp, _ = logprob(logits, torch.tensor(mask), a)
    ratio = (new_lp - torch.tensor(old_lp, dtype=torch.float32)).exp()
    return float(((ratio < 0.85) | (ratio > 1.15)).float().mean())


for temp in (0.8, 0.4):
    frac = clip_fraction(temp)
    print(f"temp={temp}: clip fraction = {frac*100:.1f}%  (frozen weights, should be 0%)")

buggy = clip_fraction(0.4) > 0.05
print("PASS (bug reproduced)" if buggy else "FAIL (no bug)")
raise SystemExit(0 if buggy else 1)
