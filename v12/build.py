"""Build the new actor from the project's released V11 action network and corrected encoder."""
import argparse
from pathlib import Path
import re
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def corrected_header():
    h=(ROOT/"v8/features.hpp").read_text(encoding="utf8")
    h=h.replace("gi.M().inside(ex2, ey2)", "gi.M().inside(cell_index(ex2), cell_index(ey2))")
    h=h.replace("double(warn - o.t)", "double(wave_fall_step(c, int(warn)) - o.t)")
    h=h.replace("fallen >= 0 ? (double(fallen - o.t) / 40.0) : -1.0",
                "fallen < gi.M().nwave ? (double(wave_fall_step(c, int(fallen)) - o.t) / 40.0) : -1.0")
    return re.sub(r"^#(?:include|pragma).*?$|//[^\n]*","",h,flags=re.M)

def payload(params):
    blob=bytearray()
    for layer in (0,2,4):
        w=params[f"{layer}.weight"]; b=params[f"{layer}.bias"]
        scale=np.maximum(np.max(np.abs(w),axis=1),1e-9)/127
        blob.extend(np.rint(w/scale[:,None]).clip(-127,127).astype("i1").tobytes())
        blob.extend(scale.astype("<f4").tobytes());blob.extend(b.astype("<f4").tobytes())
    acc=bits=0; chars=[]
    for v in blob:
        acc|=v<<bits; bits+=8
        if bits>=15:
            chars.append(chr(0x3400+(acc&32767)));acc>>=15;bits-=15
    if bits:chars.append(chr(0x3400+acc))
    return "".join(chars)

def build(params,guarded,correct=True):
    guide="guarded" if guarded else "direct"
    src=(ROOT/"v11/policy"/guide/"player.cpp").read_text(encoding="utf8")
    if "#include <array>" not in src:
        src=src.replace('#include "dart.hpp"','#include "dart.hpp"\n#include <array>',1)
    if correct:src=src[:src.index("namespace v8 {")]+corrected_header()+src[src.index("namespace actionnet {"):]
    width=params["0.weight"].shape[0]
    assert params["2.weight"].shape==(width,width) and params["4.weight"].shape==(86,width)
    src=src.replace("256,160,160,86",f"256,{width},{width},86")
    src=src.replace("first[160],second[160]",f"first[{width}],second[{width}]")
    if "toward_foe" in params:
        src=src.replace("if(a.act==A_THROW)angle+=v8::THROW_DEG","if(a.act==A_THROW)angle+=3.141592653589793+v8::THROW_DEG")
    return re.sub(r'R"POL\(.*?\)POL"',lambda _: 'R"POL('+payload(params)+')POL"',src,count=1,flags=re.S)

def export(weights,folder):
    p=np.load(weights)
    folder.mkdir(exist_ok=True,parents=True)
    for name,guard in (("direct",False),("guarded",True)):
        (folder/(name+".cpp")).write_text(build(p,guard),encoding="utf8",newline="\n")
    source=build(p,False)
    source=source.replace("namespace actionnet {",(HERE/"masks.hpp").read_text()+"\nnamespace actionnet {",1)
    if "toward_foe" in p:
        source=source.replace("double rad=phi+v8::THROW_DEG","double rad=phi+3.141592653589793+v8::THROW_DEG")
    begin=source.index("auto best=[&](int start,int n)")
    end=source.index("return a;",begin)+len("return a;")
    source=source[:begin]+"""movement::Choices m(info(),o);
    auto top=[&](int offset,int count,const uint8_t* allowed) {
        int result=0;float best=-1e30f;
        for(int i=0;i<count;++i)if((!allowed || allowed[i]) && y[offset+i]>best){best=y[offset+i];result=i;}
        return result;
    };
    int mb=top(0,17,m.move), kind=top(17,5,m.act),aim=0;
    if(kind==A_THROW)aim=top(22,32,nullptr);
    if(kind==A_MELEE)aim=top(54,16,nullptr);
    if(kind==A_DASH)aim=top(70,16,m.dash);
    return m.decode(mb,kind,aim);"""+source[end:]
    assert len(source)<262144
    (folder/"masked.cpp").write_text(source,encoding="utf8",newline="\n")

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("weights",type=Path);a.add_argument("directory",type=Path)
    args=a.parse_args();export(args.weights,args.directory)
