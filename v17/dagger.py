"""DAgger data collection: the student plays, V11 labels every state it visits.

This is the mechanism that can actually pass V11 instead of merely imitating it
on V11's own state distribution. Pure behaviour cloning is limited by covariate
shift: once the student drifts off the expert manifold it has no labels there.
DAgger fixes the distribution, so the expert signal lands exactly where the
student is weak.

Usage:
    python v17/dagger.py --student v17/candidate/player.cpp \
        --expert v11/frozen/player.cpp --opponents apex hyperion opus strong \
        --start 300000 --count 4 --beta 20 --workers 8
"""
import argparse
import concurrent.futures
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "v12"))
from build import corrected_header  # noqa: E402
sys.path.insert(0, str(ROOT / "v11"))
from bench import arena  # noqa: E402

SOURCE = HERE / "dagger.cpp"


def linked(objs):
    """Link more than the three objects arena.linked() assumes."""
    key = arena.hashtext("|".join(x.name for x in objs).encode())[:20]
    exe = arena.BUILD / (key + ".exe")
    if not exe.exists():
        tmp = exe.with_suffix(f".{os.getpid()}.exe")
        subprocess.run(["g++", *[x.name for x in objs], "-static", "-o", tmp.name],
                       cwd=arena.BUILD, check=True)
        try:
            os.link(tmp, exe)
        except FileExistsError:
            pass
        tmp.unlink()
    return exe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student", type=Path, required=True, help="exported player.cpp driving the game")
    p.add_argument("--expert", type=Path, default=ROOT / "v11/frozen/player.cpp")
    p.add_argument("--opponents", nargs="+", default=["apex", "hyperion", "opus", "strong"])
    p.add_argument("--start", type=int, default=300000)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--beta", type=int, default=0, help="percent of expert-driven actions")
    p.add_argument("--noise", type=int, default=-1, help="default: (seed%3)*3 like collect")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tag", default="dagger")
    args = p.parse_args()

    features = corrected_header() + "\n" + (ROOT / "v13/physics.hpp").read_text(encoding="utf8")
    src = SOURCE.read_text(encoding="utf8").replace("/* FEATURES */", features)
    driver = arena.compile_object(src)
    student = arena.adapter(args.student.resolve(), "ours")
    labeler = arena.adapter(args.expert.resolve(), "expert")

    env = {k: v for k, v in os.environ.items()
           if k.upper() in {"WINDIR", "SYSTEMROOT", "TEMP", "TMP", "PATH", "SYSTEMDRIVE"}}

    for opponent in args.opponents:
        exe = linked([driver, student, labeler, arena.adapter(arena.POOL[opponent], "other")])
        dest = HERE / f"{args.tag}-{opponent}"
        dest.mkdir(exist_ok=True, parents=True)
        key = hashlib.sha256((src + student.name + labeler.name + exe.name).encode()).hexdigest()
        marker = dest / "collector.sha256"
        if marker.exists() and marker.read_text() != key:
            raise ValueError(f"changed collector in {dest}")
        marker.write_text(key)
        index = dest / "games.csv"
        done = set()
        if index.exists():
            with index.open() as f:
                done = {r["key"] for r in csv.DictReader(f)}

        def play(job):
            m, seed, seat, name = job
            partial = dest / (name + ".part")
            noise = args.noise if args.noise >= 0 else (seed % 3) * 3
            result = subprocess.check_output(
                [str(exe), "maps/" + m + ".txt", str(seed), str(seat),
                 str(partial), str(noise), str(args.beta)],
                cwd=arena.KIT, env=env, timeout=200)
            winner, t, n, driven = map(int, result.split()[:4])
            if not n or partial.stat().st_size != 1028 * n:
                raise ValueError(name)
            partial.replace(dest / (name + ".dat"))
            return name, m, seed, seat, winner, t, n

        jobs = [(m, s, i, f"{m}_{s}_{i}")
                for s in range(args.start, args.start + args.count)
                for m in arena.MAPS for i in (0, 1)]
        with index.open("a", newline="") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow("key map seed seat winner ticks samples".split())
            with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
                for row in pool.map(play, [j for j in jobs if j[-1] not in done]):
                    writer.writerow(row)
                    f.flush()
        print(opponent, len(jobs), flush=True)


if __name__ == "__main__":
    main()
