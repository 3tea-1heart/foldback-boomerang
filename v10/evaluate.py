"""Fit both planner families, select on development games, then benchmark the locked source."""
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
def run(script,*args):
    subprocess.run([sys.executable,str(HERE/script),*map(str,args)],check=True)

def count(path):
    if not path.is_file(): return 0
    with path.open() as f: return sum(1 for _ in csv.DictReader(f))

def points(folder):
    result={}
    for f in folder.glob("*.csv"):
        with f.open() as stream:
            rows=list(csv.DictReader(stream))
        result[f.stem]=(sum(float(r["score"]) for r in rows),len(rows))
    return result

DEV=("v9","hyperion","apex","astra")
TEST=("sword","spin","neonml","riptide","xiaobai","arc","hyperion","apex","v9")

def candidate(name,opps,n,arms):
    dataset=HERE/"train"/name
    end=time.monotonic()+1800
    while any(count(dataset/(opp+".csv"))!=n for opp in opps):
        if time.monotonic()>end: raise RuntimeError("Incomplete training "+name)
        time.sleep(10)
    folder=HERE/"models"/name
    run("fit.py",dataset,folder,"--arms",*arms)
    run("build.py",folder/"player.cpp","--planner",name,"--selector",folder/"router.inc")
    run("arena.py",folder/"player.cpp",HERE/"dev"/name,"--opponents",*DEV,"--seeds",9011,9012,9013,9014,"--workers",6)
    return folder/"player.cpp"

def main():
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        team=pool.submit(candidate,"team",("vortex","hyperion","apex","rush","undertow","astra","sol","v9"),768,range(8))
        qualifier=pool.submit(candidate,"qualifier",("hyperion","vortex","apex","v9"),504,(0,1,2,4,5,6,7))
        sources={"team":team.result(),"qualifier":qualifier.result(),"team-anchor":HERE/"work/team-anchor.cpp"}
    scores={s:points(HERE/"dev"/s) for s in sources}
    for panel in scores.values():
        assert set(panel)==set(DEV) and all(n==48 for _,n in panel.values())
    winner=max(sources,key=lambda s:sum(v for v,_ in scores[s].values()))
    out=HERE/"final"; out.mkdir(exist_ok=True)
    shutil.copyfile(sources[winner],out/"player.cpp")
    (out/"selection.json").write_text(json.dumps({"winner":winner,"development":scores,"sha256":hashlib.sha256((out/"player.cpp").read_bytes()).hexdigest()},indent=2))
    print("Locked",winner,scores,flush=True)
    run("arena.py",out/"player.cpp",HERE/"test/v10","--opponents",*TEST,"--seeds",*range(9201,9207),"--workers",10)
    with (out/"preflight.json").open("w",encoding="utf8") as f:
        subprocess.run([sys.executable,str(HERE.parent/"kit/play.py"),"--source",str(out/"player.cpp"),"--preflight","--json"],stdout=f,check=True)
    print("Finished",points(HERE/"test/v10"),flush=True)
if __name__=="__main__": main()
