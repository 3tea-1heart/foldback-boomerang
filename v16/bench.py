"""Benchmark V14 candidates against the blind + develop opponent panels.

Reuses the V13 arena pool (v11/v12/community-v13 + BLIND/DEVELOP) so every
model faces identical map/seed/seat fixtures. The blind panel never appeared
in V14 sampling, fitting or checkpoint selection.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "v13"))
from league import arena, BLIND, DEVELOP  # noqa: E402

if __name__ == "__main__":
    arena.main()
