"""Run paired option experiments with the actual text observation boundary and isolated entrant symbols."""
import argparse
import concurrent.futures as futures
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetch_pool import BOTS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
KIT=ROOT/"kit"
BUILD=KIT/"runs/.v10"
MAPS=json.loads((KIT/"config.json").read_text())["maps"]
BASE=ROOT/"official/boomerang-team/bots"
POOL={n:ROOT/"downloads/community-v10"/n/"bot.cpp" for n in BOTS}
POOL.update(v9=ROOT/"v9/finals/player.cpp",v8=ROOT/"v8/v7_combo.cpp",
    hyperion=ROOT/"downloads/hyperion/bot/player.cpp",apex=ROOT/"downloads/apex-boomerang-v5/player.cpp",
    opus=ROOT/"downloads/opus-net/player.cpp",omni3=ROOT/"downloads/omnidart/submissions/v2_omnidart-v3.cpp",
    astra=BASE/"gpt-6.2-astra/player.cpp",fable=BASE/"claude-fable-5.2/player.cpp",sol=BASE/"gpt-6.2-sol/player.cpp",
    strong=KIT/"sparring/strong.cpp",rush=ROOT/"v9/rush.cpp")

def hashtext(data): return hashlib.sha256(data).hexdigest()

def compile_object(source):
    key=hashtext(source.encode()+(KIT/"dart.hpp").read_bytes())[:20]
    obj=BUILD/(key+".o")
    if not obj.exists():
        tag=f"{key}.{os.getpid()}.{threading.get_ident()}"
        cpp=BUILD/(tag+".cpp"); cpp.write_text(source,encoding="utf8")
        tmp=BUILD/(tag+".o")
        subprocess.run(["g++","-std=c++17","-O2","-w","-fmax-errors=3","-I","../..","-c",cpp.name,"-o",tmp.name],cwd=BUILD,check=True)
        try: os.link(tmp,obj)
        except FileExistsError: pass
        tmp.unlink(); cpp.unlink()
    return obj

def adapter(path,tag):
    # The two bots share the official engine types and no user-defined symbols.
    source=path.read_text(encoding="utf-8-sig")
    prelude='''#include "dart.hpp"
#include <bits/stdc++.h>
#ifdef _WIN32
#include <windows.h>
#include <immintrin.h>
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#undef DART_MAIN
#define DART_MAIN(T) dart::Action execute(const dart::GameInfo& gi,const dart::Obs& o) { \\
 static T model; static bool fresh=true; dart::current_info()=&gi; \\
 if(fresh){dart::call_init(model,gi,0);fresh=false;} return model.decide(o); }
'''
    namespace="entrant_"+tag
    return compile_object(prelude+"\nnamespace "+namespace+" {\n"+source+"\n}\n"+
        f"dart::Action {tag}(const dart::GameInfo& gi,const dart::Obs& o){{return {namespace}::execute(gi,o);}}\n")

def game_object():
    src=(ROOT/"training/duel.cpp").read_text(encoding="utf8")
    src=src.replace('#include "features.hpp"',(ROOT/"training/features.hpp").read_text(encoding="utf8"))
    start=src.index("        acts[seat]=ours")
    end=src.index("        bool channel=",start)
    src=src[:start]+'''        for(int side=0;side<2;++side) {
            auto view=game.observe(side);
            std::istringstream stream(dart::protocol_step(view));
            dart::Obs transmitted;
            if(!dart::read_obs(stream,gi[side],transmitted)) return 6;
            acts[side]=(side==seat?ours:other)(gi[side],transmitted);
            if(!dart::action_in_range(acts[side],config)) return 7;
        }
'''+src[end:]
    return compile_object(src)

def linked(actor,enemy,engine):
    objs=[actor,enemy,engine]
    key=hashtext("|".join(x.name for x in objs).encode())[:20]
    exe=BUILD/(key+".exe")
    if not exe.exists():
        tmp=exe.with_suffix(f".{os.getpid()}.exe")
        subprocess.run(["g++",*[x.name for x in objs],"-static","-o",tmp.name],cwd=BUILD,check=True)
        try: os.link(tmp,exe)
        except FileExistsError: pass
        tmp.unlink()
    return exe

def main():
    p=argparse.ArgumentParser()
    p.add_argument("player",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--opponents",nargs="+",required=True,choices=sorted(POOL))
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--options",nargs="+",type=int,default=[0])
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--maps",nargs="+",default=MAPS,choices=MAPS)
    args=p.parse_args()
    BUILD.mkdir(exist_ok=True,parents=True); args.out.mkdir(exist_ok=True,parents=True)
    identity=hashtext(args.player.read_bytes())
    mark=args.out/"actor.sha256"
    if mark.exists() and mark.read_text()!=identity: raise ValueError("Output folder belongs to a different player")
    mark.write_text(identity)
    actor=adapter(args.player,"ours"); engine=game_object()
    env={k:v for k,v in os.environ.items() if k.upper() in {"SYSTEMROOT","WINDIR","TEMP","TMP","PATH","SYSTEMDRIVE"}}
    for name in args.opponents:
        exe=linked(actor,adapter(POOL[name],"other"),engine)
        out=args.out/(name+".csv")
        done=set()
        if out.exists():
            with out.open() as f:
                for row in csv.DictReader(f): done.add((row["map"],int(row["seed"]),int(row["seat"]),int(row["option"])))
        def fight(job):
            m,s,seat,arm=job
            cmd=[str(exe),"maps/"+m+".txt",str(s),str(seat)]
            lines=subprocess.check_output(cmd,cwd=KIT,env=dict(env,BOOM_OPTION=str(arm)),timeout=180).decode().splitlines()
            winner,ticks,self_cause,foe_cause=map(int,lines[-1].split())
            features=next((line[6:] for line in lines[:-1] if line.startswith("STYLE ")),"")
            if features and len(features.split())!=22: raise ValueError("Invalid opening feature count")
            return (*job,winner,ticks,self_cause,foe_cause,.5 if winner<0 else int(winner==seat),features)
        jobs=[(m,s,k,opt) for s in args.seeds for m in args.maps for k in (0,1) for opt in args.options if (m,s,k,opt) not in done]
        with out.open("a",newline="") as f, futures.ThreadPoolExecutor(args.workers) as pool:
            w=csv.writer(f)
            if not f.tell(): w.writerow("map seed seat option winner steps self_cause foe_cause score features".split())
            for row in pool.map(fight,jobs):
                w.writerow(row); f.flush()
        print(name,len(jobs),"games",flush=True)
if __name__=="__main__": main()
