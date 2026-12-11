"""Build the V15 batched referee DLL with embedded external opponent bots.

Each external bot is namespace-wrapped with a per-map instance cache (so the
six rotating maps each get their own model, fixing the shared-terrain bug of
the arena adapter in a batched setting). The DLL exposes the same interface as
V14 (obs/mask/priv/labels) plus an external-opponent mode.
"""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "v12"))
from build import corrected_header  # noqa: E402

# External opponent bots (name -> source path). These are the "real" sparring pool.
# V17 P2 tried adding V11 / a 5th bot, but 256-env OpenMP runs deadlock at step 3
# (per-map terrain caches x threads). Keep the 4 stable bots that P1/P3 verified.
EXT_BOTS = [
    ("hyperion", ROOT / "downloads/hyperion/bot/player.cpp"),
    ("apex", ROOT / "downloads/apex-boomerang-v5/player.cpp"),
    ("opus", ROOT / "downloads/opus-net/player.cpp"),
    ("strong", ROOT / "kit/sparring/strong.cpp"),
]

WORK = ROOT / "kit/runs/.v17"

# Adversarial league override: `V17_EXT_POOL="apex=path,..."` swaps the pool
# without editing this file. The DLL cache key includes the sources, so runs with
# different pools coexist. PPO trains against the bots we actually lose to
# (rlmlp/sol56/return2/undertow) while a separate unseen-family panel grades it.
_pool = os.environ.get("V17_EXT_POOL")
if _pool:
    EXT_BOTS = [(n, ROOT / p) for n, p in (part.split("=", 1) for part in _pool.split(","))]


def bot_source(path, tag):
    """Wrap a bot source with a per-map instance cache -> dart::Action extN(gi,o)."""
    src = Path(path).read_text(encoding="utf-8-sig")
    prelude = '''#include "dart.hpp"
#include <bits/stdc++.h>
#if defined(_WIN32)
#include <windows.h>
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#undef DART_MAIN
#define DART_MAIN(T) dart::Action execute(const dart::GameInfo& gi,const dart::Obs& o) { \\
    static std::vector<std::pair<const dart::Map*,T>> models; \\
    static std::mutex mtx; \\
    std::lock_guard<std::mutex> lock(mtx); \\
    dart::current_info()=&gi; \\
    auto it=std::find_if(models.begin(),models.end(),[&](auto&p){return p.first==&gi.M();}); \\
    if(it==models.end()){ models.emplace_back(&gi.M(),T{}); it=models.end()-1; \\
        dart::call_init(it->second,gi,0); } \\
    return it->second.decide(o); }
'''
    return prelude + "namespace entrant_" + tag + " {\n" + src + "\n}\n" + \
        f"dart::Action {tag}(const dart::GameInfo& gi,const dart::Obs& o){{return entrant_{tag}::execute(gi,o);}}\n"


def compile_obj(source, key):
    obj = WORK / (key + ".o")
    if not obj.exists():
        cpp = WORK / (key + ".cpp")
        cpp.write_text(source, encoding="utf8")
        subprocess.run(["g++", "-std=c++17", "-O2", "-w", "-fmax-errors=3", "-I", "../..",
                        "-c", cpp.name, "-o", obj.name], cwd=WORK, check=True)
    return obj


def library():
    head = corrected_header()
    head = head.replace("Terrain terrain;", "const Terrain* cachedMap=nullptr;")
    head = head.replace("build_terrain(gi.cfg, gi.M(), terrain);", "")
    head = head.replace("terrain.phaseOf", "cachedMap->phaseOf").replace("terrain.at", "cachedMap->at").replace("terrain.phases", "cachedMap->phases")
    features = head + "\n" + (HERE / "../v13/physics.hpp").read_text(encoding="utf8")
    decls = "\n".join(f"extern dart::Action {n}(const dart::GameInfo&, const dart::Obs&);" for n, _ in EXT_BOTS)
    array = ("using ExtFn = dart::Action(*)(const dart::GameInfo&, const dart::Obs&);\n"
             "static const ExtFn EXT[] = {" + ", ".join("&" + n for n, _ in EXT_BOTS) + "};")
    ext_block = decls + "\n" + array
    # V17 P0: the submitted player adds +PI (see export.py masks()); the training
    # env must decode identically or the two sides throw 180 deg apart (96/96).
    masks_src = (ROOT / "v12/masks.hpp").read_text(encoding="utf8").replace(
        "double rad=phi+v8::THROW_DEG", "double rad=phi+v8::PI+v8::THROW_DEG")
    src = (HERE / "vec.cpp").read_text(encoding="utf8").replace("/* ENCODER */", features).replace(
        "/* MASKS */", masks_src).replace(
        "/* EXT_BOTS */", ext_block)
    key = hashlib.sha256((src + (ROOT / "kit/dart.hpp").read_text(encoding="utf8")
                          + "".join(bot_source(p, n) for n, p in EXT_BOTS)).encode()).hexdigest()[:15]
    WORK.mkdir(parents=True, exist_ok=True)
    dll = WORK / (key + ".dll")
    if not dll.exists():
        (WORK / (key + ".cpp")).write_text(src, encoding="utf8")
        objs = [compile_obj(bot_source(p, n), hashlib.sha256(bot_source(p, n).encode()).hexdigest()[:15]) for n, p in EXT_BOTS]
        cmd = ["g++", "-std=c++17", "-O2", "-I", "../..", "-shared", "-fopenmp", "-static",
               key + ".cpp", *[o.name for o in objs], "-o", key + ".dll"]
        subprocess.run(cmd, cwd=WORK, check=True)
    return dll


class Vec:
    def __init__(self, n, seed):
        self.lib = ct.CDLL(str(library()))
        point = np.ctypeslib.ndpointer
        f = point(dtype=np.float32, flags="C_CONTIGUOUS")
        u = point(dtype=np.uint8, flags="C_CONTIGUOUS")
        integer = point(dtype=np.int32, flags="C_CONTIGUOUS")
        self.lib.vec_init.argtypes = [ct.c_char_p, ct.c_int, ct.c_uint, f, u, f, f]
        self.lib.vec_step.argtypes = [integer, f, u, f, f, f, integer]
        self.lib.vec_step.restype = None
        self.x = np.empty((n, 2, 256), "f")
        self.mask = np.empty((n, 2, 38), "u1")
        self.priv = np.empty((n, 2, 64), "f")
        self.labels = np.empty((n, 2, 9), "f")
        self.reward = np.empty(n, "f")
        self.ends = np.empty((n, 4), "i")
        prev = Path.cwd()
        try:
            os.chdir(ROOT)
            if self.lib.vec_init(b"kit/maps", n, seed, self.x, self.mask, self.priv, self.labels):
                raise ValueError("Map initialization")
        finally:
            os.chdir(prev)

    def step(self, commands):
        self.lib.vec_step(commands, self.x, self.mask, self.priv, self.labels, self.reward, self.ends)


if __name__ == "__main__":
    import time
    env = Vec(64, 13117)
    act = np.zeros((64, 2, 3), "i")
    act[:, :, 0] = -1
    t = time.monotonic()
    over = 0
    for _ in range(60):
        env.step(act)
        over += int((env.ends[:, 0] != -2).sum())
    print(round(3840 / (time.monotonic() - t)), "steps/s", over, "episodes",
          np.isfinite(env.x).all(), np.isfinite(env.labels).all(), flush=True)
