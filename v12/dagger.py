"""Collect expert labels at states visited by a changing student on the official engine."""
import argparse
import concurrent.futures
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"v11"));from bench import arena

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("student",type=Path);ap.add_argument("dest",type=Path)
    ap.add_argument("--seeds",type=int,nargs="+",required=True);ap.add_argument("--beta",type=int,required=True)
    ap.add_argument("--opp",nargs="+",default=["apex","hyperion","rush","v9","riptide","strong"])
    args=ap.parse_args();folder=args.dest.resolve();folder.mkdir(parents=True,exist_ok=True)
    student=args.student.read_text(encoding="utf8")
    student=student.replace("struct Actor {","struct Actor {\nfloat inputFrame[256];",1)
    student=student.replace("forward(x,y);","std::copy_n(x,256,inputFrame);forward(x,y);",1)
    teacher=(ROOT/"v11/frozen/player.cpp").read_text(encoding="utf8")
    key=hashlib.sha256((student+teacher+str(args.beta)).encode()).hexdigest()
    mark=folder/"source.sha256"
    if mark.exists() and mark.read_text()!=key:raise ValueError("Different mixture in output directory")
    mark.write_text(key)
    actors='#undef DART_MAIN\n#define DART_MAIN(T)\nnamespace learner {\n'+student+'\n}\nnamespace professor {\n'+teacher+'\n}'
    driver=arena.compile_object((HERE/"collect.cpp").read_text().replace("/* ACTORS */",actors))
    env={k:v for k,v in os.environ.items() if k.upper() in {"WINDIR","SYSTEMROOT","PATH","TEMP","TMP","SYSTEMDRIVE"}}
    for opponent in args.opp:
        other=arena.adapter(arena.POOL[opponent],"other")
        exe=arena.linked(driver,other,arena.compile_object("static_assert(true);"))
        file=folder/(opponent+".csv")
        finished=set()
        if file.exists():
            with file.open() as f:finished={row["key"] for row in csv.DictReader(f)}
        def play(job):
            m,seed,seat,key=job
            sample=folder/(key+".dat")
            result=subprocess.check_output([str(exe),"maps/"+m+".txt",str(seed),str(seat),str(args.beta),str(sample.with_suffix(".part"))],
                                          cwd=ROOT/"kit",env=env,timeout=120)
            sample.with_suffix(".part").replace(sample)
            return key,m,seed,seat,*map(int,result.split())
        jobs=[(m,s,i,f"{opponent}_{m}_{s}_{i}") for s in args.seeds for m in arena.MAPS for i in (0,1)]
        with file.open("a",newline="") as f,concurrent.futures.ThreadPoolExecutor(8) as pool:
            w=csv.writer(f)
            if not f.tell():w.writerow(("key","map","seed","seat","winner","ticks","cause"))
            for row in pool.map(play,[j for j in jobs if j[-1] not in finished]):w.writerow(row);f.flush()
        print(opponent,len(jobs),"fixtures",flush=True)

if __name__=="__main__":main()
