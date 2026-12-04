"""Run greedy paired validation or collect stochastic PPO episodes against open opponents."""
import concurrent.futures
import csv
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
sys.path.insert(0,str(ROOT/"v11"));from bench import arena
arena.POOL["v11"]=ROOT/"v11/frozen/player.cpp"

def pack(weights,path,quant):
    data=np.load(weights);width=data["0.weight"].shape[0]
    with path.open("wb") as f:
        np.array(width,"<i4").tofile(f)
        for layer in (0,2,4):
            w=data[f"{layer}.weight"]
            if quant:
                scale=np.maximum(np.abs(w).max(1),1e-9)/127
                w=np.rint(w/scale[:,None]).clip(-127,127)*scale[:,None]
            w.astype("<f4").tofile(f);data[f"{layer}.bias"].astype("<f4").tofile(f)

def run(weights,dest,opps,seeds,sample=False,workers=8):
    dest=dest.resolve();dest.mkdir(parents=True,exist_ok=True)
    mark=dest/"actor.sha256";key=hashlib.sha256(weights.read_bytes()+bytes([int(sample)])).hexdigest()
    if mark.exists() and mark.read_text()!=key:raise ValueError("Different policy in output")
    mark.write_text(key)
    binary=dest/"network.bin";pack(weights,binary,not sample)
    src=(HERE/"challenge.cpp").read_text().replace("/* ENCODER */",corrected_header()).replace("/* MASKS */",(HERE/"masks.hpp").read_text())
    driver=arena.compile_object(src)
    empty=arena.compile_object("static_assert(true);")
    env={k:v for k,v in os.environ.items() if k.upper() in {"WINDIR","SYSTEMROOT","PATH","TEMP","TMP","SYSTEMDRIVE"}}
    for opp in opps:
        exe=arena.linked(driver,arena.adapter(arena.POOL[opp],"other"),empty)
        output=dest/(opp+".csv")
        with output.open() if output.exists() else open(os.devnull) as f:
            done={r["key"] for r in csv.DictReader(f)}
        def play(game):
            m,s,i,k=game;trace=dest/(k+".roll")
            cmd=[str(exe),"maps/"+m+".txt",str(s),str(i),str(binary),str(trace.with_suffix(".part")) if sample else "-",str(seeds[0])]
            winner,ticks,cause,enemy_cause=map(int,subprocess.check_output(cmd,cwd=ROOT/"kit",env=env,timeout=120).split())
            if sample:trace.with_suffix(".part").replace(trace)
            return k,m,s,i,winner,ticks,cause,enemy_cause,.5 if winner<0 else int(winner==i)
        jobs=[(m,s,i,f"{opp}_{m}_{s}_{i}") for s in seeds for m in arena.MAPS for i in (0,1)]
        with output.open("a",newline="") as f,concurrent.futures.ThreadPoolExecutor(workers) as pool:
            w=csv.writer(f)
            if not f.tell():w.writerow("key map seed seat winner steps self_cause foe_cause score".split())
            for row in pool.map(play,[j for j in jobs if j[-1] not in done]):w.writerow(row);f.flush()
    if not sample:binary.unlink(missing_ok=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("weights",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--opponents",nargs="+",required=True);p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--sample",action="store_true");args=p.parse_args()
    run(args.weights,args.output,args.opponents,args.seeds,args.sample)
