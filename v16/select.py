"""Select the V14 champion checkpoint purely on the blind (unseen) panel.

Exports each candidate (SFT baseline + PPO snapshots) with style=-1, then runs
the 6 blind opponents over 3 held-out seeds x 6 maps x both seats (216 games)
and reports the score. The winner is copied to v14/candidate/.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "v13"))
from league import arena, BLIND  # noqa: E402
from export import export  # noqa: E402

BLIND_SEEDS = [139011, 139012, 139013]


def score_dir(d):
    rows = [r for p in sorted(Path(d).glob("*.csv")) for r in csv.DictReader(open(p))]
    return sum(float(r["score"]) for r in rows), len(rows)


def bench(cpp, out, foes, seeds, workers):
    sys.argv = ["arena", str(cpp), str(out), "--opponents", *foes, "--seeds", *map(str, seeds), "--workers", str(workers)]
    arena.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates", nargs="+", help=".npz checkpoints (SFT baseline or PPO snapshots)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--foes", nargs="+", default=BLIND)
    a = ap.parse_args()

    results = {}
    ckpt_map = {}
    for ckpt in a.candidates:
        ckpt = Path(ckpt).resolve()
        name = str(ckpt.relative_to(ROOT)).replace("\\", "/").replace(".npz", "").replace("/", "_")
        ckpt_map[name] = ckpt
        work = HERE / "blind" / name
        cpp = work / "player.cpp"
        export(ckpt, cpp, style=-1, masked=True)
        bench(cpp, work / "games", a.foes, BLIND_SEEDS, a.workers)
        score, n = score_dir(work / "games")
        assert n == 12 * len(BLIND_SEEDS) * len(a.foes), n
        results[name] = score
        print(f"{name}: {score:g}/{n}", flush=True)
    champ = max(results, key=results.get)
    print("CHAMPION", champ, results, flush=True)
    # copy champion to candidate/
    dst = HERE / "candidate"
    dst.mkdir(exist_ok=True)
    src_cpp = HERE / "blind" / champ / "player.cpp"
    shutil.copyfile(src_cpp, dst / "player.cpp")
    shutil.copyfile(ckpt_map[champ], dst / "weights.npz")
    sha = hashlib.sha256(src_cpp.read_bytes()).hexdigest()
    (dst / "selection.json").write_text(json.dumps(
        {"winner": champ, "blind": results, "blind_games": n, "seeds": BLIND_SEEDS, "sha256": sha}, indent=2))


if __name__ == "__main__":
    main()
