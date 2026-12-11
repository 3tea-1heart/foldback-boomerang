"""Rank PPO checkpoints by win rate against a development panel.

V11 is never a training opponent (it cannot be linked into the batched vector
env without deadlocking), so win rate against it is a clean development signal
for checkpoint selection. The sealed six-bot blind panel stays untouched and is
only used for the final verdict.

    python v17/pick.py 'v17/ppo_anchored/u*/weights.npz' --seeds 138611 138612
"""
import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "v13"))
sys.path.insert(0, str(ROOT / "v12"))
sys.path.insert(0, str(ROOT / "v11"))


def bench(player, out, opponents, seeds, workers):
    subprocess.run([sys.executable, str(ROOT / "v13/league.py"), "bench", str(player), str(out),
                    "--opponents", *opponents, "--seeds", *[str(s) for s in seeds],
                    "--workers", str(workers)], cwd=str(ROOT), check=True,
                   stdout=subprocess.DEVNULL)
    total = games = 0.0
    per = {}
    for name in opponents:
        rows = list(csv.DictReader((Path(out) / f"{name}.csv").open()))
        score = sum(float(r["score"]) for r in rows)
        per[name] = (score, len(rows))
        total += score
        games += len(rows)
    return total, int(games), per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pattern", help="glob for weights.npz files")
    p.add_argument("--opponents", nargs="+", default=["v11"])
    p.add_argument("--seeds", nargs="+", type=int, default=[138611, 138612])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    files = sorted(Path().glob(args.pattern))
    if not files:
        raise SystemExit(f"no match for {args.pattern}")

    tmp = Path(tempfile.mkdtemp(prefix="pick_"))
    results = []
    try:
        for w in files:
            cpp = tmp / (w.parent.name + ".cpp")
            subprocess.run([sys.executable, str(HERE / "export.py"), str(w), str(cpp),
                            "--style", "-1"], check=True, stdout=subprocess.DEVNULL)
            out = tmp / (w.parent.name + "_bench")
            total, games, per = bench(cpp, out, args.opponents, args.seeds, args.workers)
            results.append((total / games, total, games, w, per))
            print(f"{w.parent.name:>8}  {total:g}/{games}  {100 * total / games:5.1f}%  "
                  + "  ".join(f"{k}:{v[0]:g}/{v[1]}" for k, v in per.items()), flush=True)
    finally:
        print("\n=== ranking ===")
        for rate, total, games, w, _ in sorted(results, reverse=True):
            print(f"{100 * rate:5.1f}%  {total:g}/{games}  {w}")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
