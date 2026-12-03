"""bench.py variant that renames global symbols so two copies of the same
bot (e.g. V7 vs V7-boost) can be linked into one process."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(r"C:\Users\VICTUS\AppData\Local\Temp\arena")
if not (ROOT / "kit").is_dir():
    ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / "kit"
BUILD = KIT / "runs" / ".v8bench"
MAPS = json.loads((KIT / "config.json").read_text())["maps"]


def compile_unit(source, label):
    key = hashlib.sha256(source.encode() + (KIT / "dart.hpp").read_bytes()).hexdigest()[:16]
    cpp = BUILD / (label + key + ".cpp")
    obj = cpp.with_suffix(".o")
    if not obj.is_file():
        cpp.write_text(source, encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", "-O2", "-I", "../..", "-c", cpp.name, "-o", obj.name],
                       cwd=BUILD, check=True)
    return obj


def adapter(path, tag, profile=None):
    body = path.read_text(encoding="utf-8-sig")
    if profile is not None:
        old = "int chooseProfile(const GameInfo&) const { return 0; }"
        assert old in body, "chooseProfile signature missing"
        body = body.replace(old, old.replace("return 0;", f"return {profile};"))
    # isolate global symbols for same-source duels
    uniq = tag
    body = body.replace("namespace foldback", f"namespace foldback_{uniq}")
    body = body.replace("namespace astra_planner", f"namespace astra_planner_{uniq}")
    body = body.replace("struct Duelist", f"struct Duelist_{uniq}")
    body = body.replace("DART_MAIN(Duelist)", f"DART_MAIN(Duelist_{uniq})")
    body = body.replace("foldback::", f"foldback_{uniq}::")
    body = body.replace("astra_planner::", f"astra_planner_{uniq}::")
    header = '#include "dart.hpp"\n#undef DART_MAIN\n'
    bind = (f"static T instance; static bool fresh=true; dart::current_info()=&gi;"
            f" if(fresh){{dart::call_init(instance,gi,0); fresh=false;}} return instance.decide(o);")
    wrapper = f"#define DART_MAIN(T) dart::Action {tag}(const dart::GameInfo& gi,const dart::Obs& o) {{{bind}}}\n"
    return compile_unit(header + wrapper + body, tag)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("player", type=pathlib.Path)
    parser.add_argument("opponent", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--profile", type=int, choices=range(6))
    args = parser.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    duel_src = (ROOT / "training" / "duel.cpp").read_text()
    duel_src = duel_src.replace('#include "features.hpp"',
                                (ROOT / "training" / "features.hpp").read_text())
    objs = [adapter(args.player, "ours", args.profile), adapter(args.opponent, "other"),
            compile_unit(duel_src, "duel")]
    key = hashlib.sha256(" ".join(p.name for p in objs).encode()).hexdigest()[:16]
    binary = BUILD / (key + (".exe" if os.name == "nt" else ""))
    if not binary.exists():
        subprocess.run(["g++", *[p.name for p in objs], "-static", "-o", binary.name],
                       cwd=BUILD, check=True)

    def fight(job):
        map_id, seed, seat = job
        cmd = [str(binary), str(pathlib.Path("maps") / (map_id + ".txt")), str(seed), str(seat)]
        out = subprocess.check_output(cmd, cwd=KIT, timeout=120)
        winner, ticks, our_cause, opp_cause = map(int, out.split()[:4])
        return (map_id, seed, seat, winner, ticks, our_cause, opp_cause,
                .5 if winner < 0 else float(winner == seat))

    jobs = [(m, s, side) for s in args.seeds for m in MAPS for side in (0, 1)]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool, args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["map", "seed", "seat", "winner", "steps", "cause_self", "cause_enemy", "score"])
        score = 0
        for row in pool.map(fight, jobs):
            writer.writerow(row)
            f.flush()
            score += row[-1]
    print(f"{args.output}: {score}/{len(jobs)}")


if __name__ == "__main__":
    main()
