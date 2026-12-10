"""Build and load the batched official referee with V14 channels.

Adds the V13 deployment feature parity (contact::add) plus a 64-dim
zero-delay privileged channel and 9-dim 4-step-ahead aux labels per seat.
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
from build import corrected_header


def library():
    head = corrected_header()
    head = head.replace("Terrain terrain;", "const Terrain* cachedMap=nullptr;")
    head = head.replace("build_terrain(gi.cfg, gi.M(), terrain);", "")
    head = head.replace("terrain.phaseOf", "cachedMap->phaseOf").replace("terrain.at", "cachedMap->at").replace("terrain.phases", "cachedMap->phases")
    features = head + "\n" + (HERE / "../v13/physics.hpp").read_text(encoding="utf8")
    src = (HERE / "vec.cpp").read_text(encoding="utf8").replace("/* ENCODER */", features).replace(
        "/* MASKS */", (HERE.parent / "v12/masks.hpp").read_text(encoding="utf8"))
    key = hashlib.sha256((src + (ROOT / "kit/dart.hpp").read_text(encoding="utf8")).encode()).hexdigest()[:15]
    work = ROOT / "kit/runs/.v14"
    work.mkdir(parents=True, exist_ok=True)
    dll = work / (key + ".dll")
    if not dll.exists():
        (work / (key + ".cpp")).write_text(src, encoding="utf8")
        cmd = ["g++", "-std=c++17", "-O2", "-I", "../..", "-shared", "-fopenmp", "-static", key + ".cpp", "-o", key + ".dll"]
        subprocess.run(cmd, cwd=work, check=True)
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
    env = Vec(96, 13117)
    act = np.zeros((96, 2, 3), "i")
    act[:, :, 0] = -1
    t = time.monotonic()
    over = 0
    for _ in range(150):
        env.step(act)
        over += int((env.ends[:, 0] != -2).sum())
    print(round(14400 / (time.monotonic() - t)), "games steps/s", over, "episodes",
          np.isfinite(env.x).all(), "labels finite", np.isfinite(env.labels).all(),
          "priv finite", np.isfinite(env.priv).all(), flush=True)
