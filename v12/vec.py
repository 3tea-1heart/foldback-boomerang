"""Build and load the batched official referee, caching terrain tables across episodes."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
from build import corrected_header

def library():
    head=corrected_header()
    head=head.replace("Terrain terrain;","const Terrain* cachedMap=nullptr;")
    head=head.replace("build_terrain(gi.cfg, gi.M(), terrain);","")
    head=head.replace("terrain.phaseOf","cachedMap->phaseOf").replace("terrain.at","cachedMap->at").replace("terrain.phases","cachedMap->phases")
    src=(HERE/"vec.cpp").read_text().replace("/* ENCODER */",head).replace("/* MASKS */",(HERE/"masks.hpp").read_text())
    key=hashlib.sha256((src+(ROOT/"kit/dart.hpp").read_text(encoding="utf8")).encode()).hexdigest()[:15]
    work=ROOT/"kit/runs/.v12";work.mkdir(parents=True,exist_ok=True)
    dll=work/(key+".dll")
    if not dll.exists():
        (work/(key+".cpp")).write_text(src,encoding="utf8")
        subprocess.run(["g++","-std=c++17","-O2","-I","../..","-shared","-fopenmp","-static",key+".cpp","-o",key+".dll"],cwd=work,check=True)
    return dll

class Vec:
    def __init__(self,n,seed):
        self.lib=ct.CDLL(str(library()))
        point=np.ctypeslib.ndpointer
        f=point(dtype=np.float32,flags="C_CONTIGUOUS");u=point(dtype=np.uint8,flags="C_CONTIGUOUS")
        integer=point(dtype=np.int32,flags="C_CONTIGUOUS")
        self.lib.vec_init.argtypes=[ct.c_char_p,ct.c_int,ct.c_uint,f,u]
        self.lib.vec_step.argtypes=[integer,f,u,f,integer];self.lib.vec_step.restype=None
        self.x=np.empty((n,2,256),"f");self.mask=np.empty((n,2,38),"u1")
        self.reward=np.empty(n,"f");self.ends=np.empty((n,4),"i")
        # ASCII relative path avoids the Windows narrow-stream path conversion.
        prev=Path.cwd()
        try:
            os.chdir(ROOT)
            if self.lib.vec_init(b"kit/maps",n,seed,self.x,self.mask):raise ValueError("Map initialization")
        finally:os.chdir(prev)
    def step(self,commands):
        self.lib.vec_step(commands,self.x,self.mask,self.reward,self.ends)

if __name__=="__main__":
    import time
    env=Vec(96,13117)
    act=np.zeros((96,2,3),"i");act[:,:,0]=-1
    t=time.monotonic();over=0
    for _ in range(150):env.step(act);over+=int((env.ends[:,0]!=-2).sum())
    print(round(14400/(time.monotonic()-t)),"games steps/s",over,"episodes",np.isfinite(env.x).all(),flush=True)
