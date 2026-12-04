"""Collect an equal cross-play round with the real observation protocol, then label local and ladder games."""
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
from fit import split
from bench import arena

def recorder():
    src=(ROOT/"training/duel.cpp").read_text()
    start=src.index("    const char* dataFile=")
    src=src[:start]+"""    while(!game.over) {
        dart::Action acts[2];
        for(int side=0;side<2;++side) {
            std::istringstream wire(dart::protocol_step(game.observe(side)));
            dart::Obs obs;
            if(!dart::read_obs(wire,gi[side],obs)) return 6;
            acts[side]=(side==seat?ours:other)(gi[side],obs);
            if(!dart::action_in_range(acts[side],config)) return 7;
        }
        std::cout<<dart::replay_actions(game.t,acts,2,config);
        game.step(acts);
    }
    std::cout<<"END "<<game.t<<" "<<game.winner<<"\\n";
}
"""
    return arena.compile_object(src.replace('#include "features.hpp"',''))

def main():
    paths=HERE/"league-replays"; paths.mkdir(exist_ok=True)
    cf=HERE/"counter-data"; cf.mkdir(exist_ok=True)
    build=ROOT/"kit/runs/.v11"; build.mkdir(exist_ok=True,parents=True)
    exe=build/"counter.exe"
    subprocess.run(["g++","-std=c++17","-O2","-static","-I","kit","v11/counter.cpp",
                    "-o","kit/runs/.v11/counter.exe"],cwd=ROOT,check=True)
    registry={}
    for mid,r in json.loads((HERE/"matches.json").read_text()).items():
        path=HERE/"private-replays"/(mid+".txt.gz")
        if path.exists():
            registry[mid]={**r,"split":split(r["foe"]),"source":"ladder"}
    def label(item):
        mid,r=item; file=cf/(mid+".bin")
        path=(HERE/"private-replays" if r["source"]=="ladder" else paths)/(mid+".txt.gz")
        if file.exists(): return
        tmp=file.with_suffix(".part")
        subprocess.run([str(exe),"maps/"+r["map"]+".txt",str(r["seed"]),str(r["seat"]),str(tmp)],
                       cwd=ROOT/"kit",input=gzip.decompress(path.read_bytes()),check=True)
        tmp.replace(file)
    with concurrent.futures.ThreadPoolExecutor(7) as pool:
        list(pool.map(label,registry.items()))
    if "--ladder-only" not in sys.argv:
        engine=recorder()
        env={k:v for k,v in os.environ.items() if k.upper() in {"SYSTEMROOT","WINDIR","TEMP","TMP","PATH","SYSTEMDRIVE"}}
        for model in ("balanced","pressure","survive"):
            own=arena.adapter(arena.POOL[model],"ours")
            for opp in ("balanced","pressure","survive","v9","apex","hyperion"):
                foe=arena.adapter(arena.POOL[opp],"other")
                duel=arena.linked(own,foe,engine)
                jobs=[(m,seed,seat) for seed in (11301,11302) for m in arena.MAPS for seat in (0,1)]
                def play(job):
                    m,seed,seat=job
                    mid=f"{model}-{opp}-{m}-{seed}-{seat}"
                    dest=paths/(mid+".txt.gz")
                    if not dest.exists():
                        trace=subprocess.check_output([str(duel),"maps/"+m+".txt",str(seed),str(seat)],
                            cwd=ROOT/"kit",env=env,timeout=180)
                        dest.write_bytes(gzip.compress(trace))
                    last=gzip.decompress(dest.read_bytes()).splitlines()[-1].split()
                    assert last[0]==b"END"
                    winner=int(last[2]); ticks=int(last[1])
                    r=dict(map=m,seed=seed,seat=seat,version=model,foe=opp,split="train",source="league",
                           score=.5 if winner<0 else int(winner==seat),winner=winner,steps=ticks)
                    label((mid,r))
                    return mid,r
                with concurrent.futures.ThreadPoolExecutor(8) as pool:
                    registry.update(pool.map(play,jobs))
                print(model,opp,len(jobs),flush=True)
    (HERE/"counter-manifest.json").write_text(json.dumps(registry,indent=1))
    print(len(registry),"labelled games",flush=True)

if __name__=="__main__":
    main()
