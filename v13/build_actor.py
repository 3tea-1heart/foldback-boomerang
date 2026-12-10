"""Export the same V13 policy used during fitting as a standalone C++17 file."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"v12"))
from build import corrected_header,payload

def masks():
    return (ROOT/"v12/masks.hpp").read_text(encoding="utf8").replace(
        "double rad=phi+v8::THROW_DEG","double rad=phi+v8::PI+v8::THROW_DEG")

def export(weights,dest,style=-1,masked=True):
    p=np.load(weights,allow_pickle=False)
    width=p["0.weight"].shape[0]
    if width%4 or p["2.weight"].shape!=(width,width) or p["4.weight"].shape!=(86,width):
        raise ValueError("Invalid V13 dimensions")
    template=(HERE/"actor.hpp").read_text(encoding="utf8")
    values={"WIDTH":str(width),"STYLE":str(style),"FLOOR_MASK":str(masked).lower(),"PACK":payload(p)}
    for tag in ["mean","inv"]:
        values[tag.upper()]=",".join(format(float(v),".9g") for v in p[tag])
    for k,v in values.items():template=template.replace("/* "+k+" */",v)
    head='#include "dart.hpp"\n#include <algorithm>\n#include <array>\n#include <cmath>\n#include <cstring>\n#include <queue>\n#include <vector>\n#if defined(__SSE2__)\n#include <emmintrin.h>\n#endif\n'
    src=head+corrected_header()+(HERE/"physics.hpp").read_text(encoding="utf8")+masks()+template
    if len(src)>262144 or len(src.encode("utf8"))>1048576:raise ValueError("Submission too large")
    dest.parent.mkdir(exist_ok=True,parents=True);dest.write_text(src,encoding="utf8",newline="\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("weights",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--style",type=int,choices=(-1,0,1,2),default=-1);p.add_argument("--direct",action="store_true")
    a=p.parse_args();export(a.weights,a.output,a.style,not a.direct)
