"""Fast 1v1 paired evaluation. For time limits and final verification use kit/play.py."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / "kit"
BUILD = KIT / "runs" / ".training"
MAPS = json.loads((KIT / "config.json").read_text())["maps"]

def publish(tmp, destination):
    # All workers produce identical content for one cache key. Keep the first complete file.
    try:
        os.link(tmp,destination)
    except FileExistsError:
        pass
    finally:
        tmp.unlink(missing_ok=True)

def compile_unit(source, label, extra=b""):
    key = hashlib.sha256(source.encode() + extra + (KIT / "dart.hpp").read_bytes()).hexdigest()[:16]
    cpp = BUILD / (label + key + ".cpp")
    obj = cpp.with_suffix(".o")
    if not obj.is_file():
        cpp=cpp.with_suffix(f".{os.getpid()}.cpp")
        cpp.write_text(source, encoding="utf-8")
        tmp = obj.with_suffix(f".{os.getpid()}.o")
        subprocess.run(["g++", "-std=c++17", "-O2", "-I", "../..", "-c", cpp.name, "-o", tmp.name], cwd=BUILD, check=True)
        publish(tmp,obj)
    return obj

def adapter(path, tag, profile=None, opening=None):
    # DART_MAIN supplies the Bot type used by this entrant.
    body = path.read_text(encoding="utf-8-sig")
    if profile is not None:
        old="int chooseProfile(const GameInfo&) const { return 0; }"
        assert old in body
        body=body.replace(old,old.replace("return 0;",f"return {profile};"))
    if opening is not None:
        old="int openingMode() const { return 0; }"
        assert old in body
        body=body.replace(old,old.replace("return 0;",f"return {opening};"))
    header = '#include "dart.hpp"\n#undef DART_MAIN\n'
    bind = f"static T instance; static bool fresh=true; dart::current_info()=&gi; if(fresh) {{dart::call_init(instance,gi,0); fresh=false;}} return instance.decide(o);"
    wrapper = f"#define DART_MAIN(T) dart::Action {tag}(const dart::GameInfo& gi,const dart::Obs& o) {{{bind}}}\n"
    return compile_unit(header + wrapper + body, tag)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("player", type=pathlib.Path)
    parser.add_argument("opponent", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--opening",type=int,choices=range(8))
    parser.add_argument("--profile",type=int,choices=range(6))
    parser.add_argument("--samples",type=pathlib.Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument('--recall-metrics', action='store_true')
    args = parser.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    objs = [adapter(args.player, "ours",args.profile,args.opening), adapter(args.opponent, "other"),
            compile_unit((ROOT/"training"/"duel.cpp").read_text().replace('#include "features.hpp"',(ROOT/"training"/"features.hpp").read_text()), "duel")]
    key = hashlib.sha256(" ".join(p.name for p in objs).encode()).hexdigest()[:16]
    binary = BUILD / (key + (".exe" if os.name=="nt" else ""))
    if not binary.exists():
        tmp = BUILD / (key + f".{os.getpid()}.exe")
        subprocess.run(["g++", *[p.name for p in objs], "-static", "-o", tmp.name], cwd=BUILD, check=True)
        publish(tmp,binary)
    if args.samples:
        args.samples.mkdir(parents=True,exist_ok=True)
    def fight(job):
        map_id, seed, seat = job
        cmd = [str(binary), str(pathlib.Path("maps")/(map_id+".txt")), str(seed), str(seat)]
        env=os.environ.copy()
        if args.samples:
            env["ARENA_SAMPLES"]=str((args.samples/f"{map_id}-{seed}-{seat}.dat").resolve())
        if args.recall_metrics:
            env["ARENA_RECALL_METRICS"]="1"
        else:
            env.pop("ARENA_RECALL_METRICS",None)
        winner, ticks, our_cause, opp_cause, *metrics = map(int, subprocess.check_output(cmd, cwd=KIT, env=env, timeout=60).split())
        return (map_id, seed, seat, winner, ticks, our_cause, opp_cause, *metrics, .5 if winner<0 else float(winner==seat))
    jobs = [(m, s, side) for s in args.seeds for m in MAPS for side in (0,1)]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool, args.output.open("w",newline="") as f:
        writer=csv.writer(f)
        metrics = ["recall_starts","recall_completions","death_channel","blocks","throws"] if args.recall_metrics else []
        writer.writerow(["map","seed","seat","winner","steps","cause_self","cause_enemy",*metrics,"score"])
        score=0
        for row in pool.map(fight,jobs):
            writer.writerow(row)
            f.flush()
            score+=row[-1]
    print(f"{args.output}: {score}/{len(jobs)}")
if __name__ == "__main__":
    main()

