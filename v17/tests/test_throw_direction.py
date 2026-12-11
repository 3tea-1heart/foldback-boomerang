"""V17 P0: verify the throw-direction mismatch between the training env and the
submitted player. The training env (v15/vec.py -> masks.hpp) decodes
    rad = phi + THROW_DEG[aim]
while the submitted player (export.py -> masks.hpp + PI) decodes
    rad = phi + PI + THROW_DEG[aim]
so every (orientation, aim) pair should point in the opposite direction.

Run: python v17/tests/test_throw_direction.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v16"))
from net import THROW_DEG  # 32 throw bins

POSES = [0.0, 120.0, 240.0]  # three enemy->me orientations (degrees)


def action(phi_deg: float, aim: int, plus_pi: bool) -> tuple[int, int]:
    phi = math.radians(phi_deg)
    rad = phi + (math.pi if plus_pi else 0.0) + THROW_DEG[aim] * math.pi / 180.0
    return round(1000 * math.cos(rad)), round(1000 * math.sin(rad))


def main() -> int:
    total = opposite = 0
    for phi in POSES:
        for aim in range(32):
            train = action(phi, aim, plus_pi=False)   # v15/vec.py: masks.hpp as-is
            submit = action(phi, aim, plus_pi=True)   # export.py: masks.hpp + PI
            total += 1
            # opposite direction iff both components are negated (allowing rounding)
            is_opposite = (train[0] == -submit[0] and train[1] == -submit[1])
            opposite += int(is_opposite)
            if aim == 0 and phi == 0.0:
                print(f"  example aim=0 phi=0: train={train} submit={submit}")
    print(f"opposite: {opposite}/{total}")
    ok = opposite == total
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
