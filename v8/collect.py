"""V8 SFT data collector: pits teacher bots against an opponent pool and
writes (features, action labels) binary samples. Uses the same adapters as
public-release/training/bench.py so any single-file bot compiles into the same
process. Pure stdlib. Requires w64devkit g++ on PATH (set by caller or here)."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Windows gcc (w64devkit) trips on the non-ASCII project path; use the ASCII
# junction C:\Users\VICTUS\AppData\Local\Temp\arena when present.
_ASCII = pathlib.Path(os.environ.get("V8_ASCII_ROOT", r"C:\Users\VICTUS\AppData\Local\Temp\arena"))
if _ASCII.is_dir() and (_ASCII / "kit" / "dart.hpp").is_file() and os.name == "nt":
    ROOT = _ASCII
V8 = ROOT / "v8"
KIT = ROOT / "kit"
BUILD = KIT / "runs" / ".v8collect"
MAPS = json.loads((KIT / "config.json").read_text())["maps"]
W64 = pathlib.Path(r"C:\Users\VICTUS\AppData\Local\Temp\w64k\bin")

# ---- teacher pool (strong official bots; their actions become labels) ----
TEACHERS = {
    "astra-t": ROOT / "official/boomerang-team/bots/gpt-6.2-astra/player.cpp",
    "sol-t": ROOT / "official/boomerang-team/bots/gpt-6.2-sol/player.cpp",
    "fable-t": ROOT / "official/boomerang-team/bots/claude-fable-5.2/player.cpp",
    "hydrogen-t": ROOT / "official/boomerang-team/bots/gemini-4-hydrogen/player.cpp",
    "carbon-t": ROOT / "official/boomerang-team/bots/gemini-4-carbon/player.cpp",
    "strong": KIT / "sparring/strong.cpp",
}
# ---- opponent pool (sparring partners, both sampled sides labelled) ----
# entries: tag -> (path, extra_include_dirs)
OMNIDART_BOTS = ROOT / "downloads/omnidart/source/bots"
OPPONENTS = {
    "astra-t": (ROOT / "official/boomerang-team/bots/gpt-6.2-astra/player.cpp", ()),
    "sol-t": (ROOT / "official/boomerang-team/bots/gpt-6.2-sol/player.cpp", ()),
    "fable-t": (ROOT / "official/boomerang-team/bots/claude-fable-5.2/player.cpp", ()),
    "hydrogen-t": (ROOT / "official/boomerang-team/bots/gemini-4-hydrogen/player.cpp", ()),
    "carbon-t": (ROOT / "official/boomerang-team/bots/gemini-4-carbon/player.cpp", ()),
    "opus-t": (ROOT / "official/boomerang-team/bots/claude-opus-5.5/player.cpp", ()),
    "grok-t": (ROOT / "official/boomerang-team/bots/grok-4.7/player.cpp", ()),
    "glm-t": (ROOT / "official/boomerang-team/bots/glm-5.3/player.cpp", ()),
    "deepseek-t": (ROOT / "official/boomerang-team/bots/deepseek-v4.1-flash/player.cpp", ()),
    "kimi-t": (ROOT / "official/boomerang-team/bots/kimi-k3.1-pro/player.cpp", ()),
    "astra": (ROOT / "official/boomerang/bots/gpt-6.2-astra/player.cpp", ()),
    "fable": (ROOT / "official/boomerang/bots/claude-fable-5.2/player.cpp", ()),
    "sol": (ROOT / "official/boomerang/bots/gpt-6.2-sol/player.cpp", ()),
    "carbon": (ROOT / "official/boomerang/bots/gemini-4-carbon/player.cpp", ()),
    "hydrogen": (ROOT / "official/boomerang/bots/gemini-4-hydrogen/player.cpp", ()),
    "opus": (ROOT / "official/boomerang/bots/claude-opus-5.5/player.cpp", ()),
    "grok": (ROOT / "official/boomerang/bots/grok-4.7/player.cpp", ()),
    "glm": (ROOT / "official/boomerang/bots/glm-5.3/player.cpp", ()),
    "deepseek": (ROOT / "official/boomerang/bots/deepseek-v4.1-flash/player.cpp", ()),
    "kimi": (ROOT / "official/boomerang/bots/kimi-k3.1-pro/player.cpp", ()),
    "qwen": (ROOT / "official/boomerang/bots/qwen4-max/player.cpp", ()),
    "mimo": (ROOT / "official/boomerang/bots/mimo-v2.6-pro/player.cpp", ()),
    "doubao": (ROOT / "official/boomerang/bots/doubao-seed-evolving/player.cpp", ()),
    "weak": (KIT / "sparring/weak.cpp", ()),
    "mid": (KIT / "sparring/mid.cpp", ()),
    "strong": (KIT / "sparring/strong.cpp", ()),
    "v7": (ROOT / "player.cpp", ()),
    "hyperion": (ROOT / "downloads/hyperion/bot/player.cpp", ()),
    "omnidart-v1": (OMNIDART_BOTS / "v1_tactical.cpp", ()),
}

RECORD_BYTES = 256 * 4 + 4  # float feat[256] | move | act | aim | opp_act

import threading
_LOCK = threading.Lock()


def publish(tmp, destination):
    try:
        os.link(tmp, destination)
    except FileExistsError:
        pass
    finally:
        tmp.unlink(missing_ok=True)


def compile_unit(source, label, extra=b"", incs=()):
    key = hashlib.sha256(source.encode() + extra + (KIT / "dart.hpp").read_bytes() +
                         "|".join(str(i) for i in incs).encode()).hexdigest()[:16]
    cpp = BUILD / (label + key + ".cpp")
    obj = cpp.with_suffix(".o")
    if obj.is_file():
        return obj
    my = f".{os.getpid()}.{threading.get_ident()}"
    cpp_t = cpp.with_suffix(my + ".cpp")
    obj_t = obj.with_suffix(my + ".o")
    if not obj_t.is_file():
        cpp_t.write_text(source, encoding="utf-8")
        cmd = ["g++", "-std=c++17", "-O2", "-I", str(V8), "-I", "../.."]
        for inc in incs:
            cmd += ["-I", str(inc)]
        cmd += ["-c", str(cpp_t), "-o", str(obj_t)]
        subprocess.run(cmd, cwd=BUILD, check=True)
    with _LOCK:
        if not obj.is_file():
            try:
                os.link(obj_t, obj)
            except FileExistsError:
                pass
    return obj


def adapter(path, tag, incs=()):
    body = path.read_text(encoding="utf-8-sig")
    header = '#include "dart.hpp"\n#undef DART_MAIN\n'
    bind = (f"static T instance; static bool fresh=true; dart::current_info()=&gi;"
            f" if(fresh){{dart::call_init(instance,gi,0); fresh=false;}} return instance.decide(o);")
    wrapper = f"#define DART_MAIN(T) dart::Action {tag}(const dart::GameInfo& gi,const dart::Obs& o) {{{bind}}}\n"
    return compile_unit(header + wrapper + body, tag, incs=incs)


def build_binary(teacher_tag, opp_tag):
    opp_path, opp_incs = OPPONENTS[opp_tag]
    objs = [adapter(TEACHERS[teacher_tag], "ours"),
            adapter(opp_path, "other", opp_incs),
            compile_unit((V8 / "collect.cpp").read_text(encoding="utf-8"), "collect",
                         (V8 / "features.hpp").read_bytes())]
    key = hashlib.sha256(" ".join(p.name for p in objs).encode()).hexdigest()[:16]
    binary = BUILD / (key + (".exe" if os.name == "nt" else ""))
    if binary.exists():
        return binary
    my = f".{os.getpid()}.{threading.get_ident()}"
    tmp = BUILD / (key + my + (".exe" if os.name == "nt" else ""))
    if not tmp.exists():
        subprocess.run(["g++", *[p.name for p in objs], "-static", "-o", str(tmp)],
                       cwd=BUILD, check=True)
    with _LOCK:
        if not binary.exists():
            try:
                os.link(tmp, binary)
            except FileExistsError:
                pass
    return binary


def fight(job):
    teacher_tag, opp_tag, map_id, seed, seat, out_dir, sample_every = job
    try:
        binary = build_binary(teacher_tag, opp_tag)
    except subprocess.CalledProcessError:
        return (teacher_tag, opp_tag, map_id, seed, seat, -1, -3, False)
    out = out_dir / f"{teacher_tag}-{opp_tag}-{map_id}-{seed}-{seat}.dat"
    if out.exists():
        return (teacher_tag, opp_tag, map_id, seed, seat, 0, 0, True)
    cmd = [str(binary), str(pathlib.Path("maps") / (map_id + ".txt")), str(seed), str(seat),
           str(out), str(sample_every)]
    try:
        res = subprocess.run(cmd, cwd=KIT, capture_output=True, text=True, timeout=90)
        counts = res.stdout.strip().split()
        n = int(counts[0]) if counts else -1
        if res.returncode != 0 or n <= 0:
            out.unlink(missing_ok=True)  # crash / zero frames: do not cache
            return (teacher_tag, opp_tag, map_id, seed, seat, -1, res.returncode, False)
        return (teacher_tag, opp_tag, map_id, seed, seat, n, res.returncode, False)
    except subprocess.TimeoutExpired:
        out.unlink(missing_ok=True)
        return (teacher_tag, opp_tag, map_id, seed, seat, -1, -2, False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, default=V8 / "data")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--sample-every", type=int, default=2)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--teachers", nargs="+", default=list(TEACHERS.keys()))
    parser.add_argument("--opponents", nargs="+", default=list(OPPONENTS.keys()))
    parser.add_argument("--max-jobs", type=int, default=0)
    args = parser.parse_args()
    # ensure w64devkit g++ on PATH
    env = os.environ.copy()
    env["PATH"] = str(W64) + os.pathsep + env["PATH"]
    os.environ["PATH"] = env["PATH"]
    BUILD.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in args.seeds:
        for map_id in MAPS:
            for seat in (0, 1):
                for t in args.teachers:
                    for o in args.opponents:
                        if t == o:
                            continue
                        jobs.append((t, o, map_id, seed, seat, args.out, args.sample_every))
    if args.max_jobs:
        jobs = jobs[: args.max_jobs]
    total = 0
    skipped = 0
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for res in pool.map(fight, jobs):
            t, o, m, seed, seat, n, rc, existed = res
            if existed:
                skipped += 1
            elif rc == 0:
                total += n
            else:
                print("FAIL", res)
    print(f"done: {total} records written, {skipped} cached, {len(jobs)} jobs")


if __name__ == "__main__":
    main()
