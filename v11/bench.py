"""Use common map/seed/seat fixtures for every model; evaluate separate opponent panels."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "v10"))
import arena

arena.POOL["v10"] = ROOT / "v10/work/consensus.cpp"
for name in ("pressure", "balanced", "survive"):
    arena.POOL[name] = HERE / "models" / name / "player.cpp"
for path in (ROOT / "downloads/community-v11").glob("*/bot.cpp"):
    arena.POOL[path.parent.name] = path

if __name__ == "__main__":
    arena.main()
