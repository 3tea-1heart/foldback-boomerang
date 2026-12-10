"""Local training and matched evaluation on the unmodified official game protocol."""
import argparse
import base64
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "v12"))
from build import corrected_header
sys.path.insert(0, str(ROOT / "v11"))
from bench import arena

REV = "89e10b51899eed0836ebea72b15adf5cac3c4df0"
SLUGS = {"antigravity":"will-ming__neon-antigravity-75m", "neonweb":"will-ming__neon-web-75m",
         "rlmlp":"xu-pixel__rl-boomerang-mlp", "paw":"lenaislkatshin__neon-paw",
         "return2":"naihe0__return-arc", "sol56":"k4cvf7w682-svg__gpt-5-6-sol"}
arena.POOL.update({k: ROOT/"downloads/community-v13"/k/"bot.cpp" for k in SLUGS})
arena.POOL.update(v11=ROOT/"v11/frozen/player.cpp",v12=ROOT/"v12/candidate/player.cpp")
TRAIN = ["apex","hyperion","v9","rush","riptide","strong"]
TEACHERS = ["apex","hyperion","opus"]
# These families have no trajectories, opponents or labels in V13 fitting or development.
BLIND = ["rlmlp","paw","return2","sol56","omni3","undertow"]
DEVELOP = ["v11","v12","spin","antigravity"]

def fetch():
    repo="https://api.github.com/repos/chen-006/meow-ai-arena"
    def read(url):
        with urlopen(Request(url,headers={"User-Agent":"Foldback-local-sparring"}),timeout=35) as r:
            return r.read()
    tree=json.loads(read(f"{repo}/git/trees/{REV}?recursive=1"))["tree"]
    manifest={}
    for alias,slug in SLUGS.items():
        for item in tree:
            base=f"community/boomerang/{slug}/"
            if not item["path"].startswith(base):continue
            name=item["path"][len(base):]
            if name not in {"bot.cpp","NOTES.md","meta.json"}:continue
            path=arena.POOL[alias].parent/name
            path.parent.mkdir(exist_ok=True,parents=True)
            raw=path.read_bytes() if path.exists() else b""
            digest=lambda s:hashlib.sha1(b"blob "+str(len(s)).encode()+b"\0"+s).hexdigest()
            if digest(raw)!=item["sha"]:
                raw=base64.b64decode(json.loads(read(item["url"]))["content"])
                if digest(raw)!=item["sha"]:raise ValueError(name)
                path.write_bytes(raw)
            if name=="bot.cpp":
                manifest[alias]={"source":item["path"],"sha256":hashlib.sha256(raw).hexdigest(),"commit":REV}
        print(alias,flush=True)
    if set(manifest)!=set(SLUGS):raise RuntimeError("Incomplete sparring download")
    (HERE/"sparring.json").write_text(json.dumps(manifest,indent=2))

def collect(start,count,workers,teachers,opponents):
    directory=HERE/"data";directory.mkdir(exist_ok=True)
    features=corrected_header()+"\n"+(HERE/"physics.hpp").read_text(encoding="utf8")
    src=(HERE/"collect.cpp").read_text(encoding="utf8").replace("/* FEATURES */",features)
    arena.BUILD.mkdir(parents=True,exist_ok=True)
    driver=arena.compile_object(src)
    env={k:v for k,v in os.environ.items() if k.upper() in {"WINDIR","SYSTEMROOT","TEMP","TMP","PATH","SYSTEMDRIVE"}}
    for teacher in teachers:
        expert=arena.adapter(arena.POOL[teacher],"ours")
        for opponent in opponents:
            exe=arena.linked(driver,expert,arena.adapter(arena.POOL[opponent],"other"))
            dest=directory/f"{teacher}-{opponent}"
            dest.mkdir(exist_ok=True)
            key=hashlib.sha256((src+expert.name+exe.name).encode()).hexdigest()
            marker=dest/"collector.sha256"
            if marker.exists() and marker.read_text()!=key:raise ValueError(f"Changed collector in {dest}")
            marker.write_text(key)
            index=dest/"games.csv"
            with index.open() if index.exists() else open(os.devnull) as f:
                done={r["key"] for r in csv.DictReader(f)}
            def play(job):
                m,seed,seat,name=job
                partial=dest/(name+".part")
                result=subprocess.check_output([str(exe),"maps/"+m+".txt",str(seed),str(seat),
                    str(partial),str((seed%3)*3)],cwd=arena.KIT,env=env,timeout=160)
                winner,t,n=map(int,result.split())
                if not n or partial.stat().st_size!=1028*n:raise ValueError(name)
                partial.replace(dest/(name+".dat"))
                return name,m,seed,seat,winner,t,n
            jobs=[(m,s,i,f"{m}_{s}_{i}") for s in range(start,start+count) for m in arena.MAPS for i in (0,1)]
            with index.open("a",newline="") as f,concurrent.futures.ThreadPoolExecutor(workers) as pool:
                w=csv.writer(f)
                if not f.tell():w.writerow("key map seed seat winner ticks samples".split())
                for row in pool.map(play,[j for j in jobs if j[-1] not in done]):
                    w.writerow(row);f.flush()
            print(teacher,opponent,len(jobs),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="task",required=True)
    sub.add_parser("fetch")
    p=sub.add_parser("collect");p.add_argument("--start",type=int,default=130100)
    p.add_argument("--count",type=int,default=8);p.add_argument("--workers",type=int,default=8)
    p.add_argument("--teachers",nargs="+",default=TEACHERS);p.add_argument("--opponents",nargs="+",default=TRAIN)
    sub.add_parser("bench",add_help=False)
    if sys.argv[1:2]==["bench"]:
        sys.argv.pop(1);arena.main()
    else:
        args=ap.parse_args()
        if args.task=="fetch":fetch()
        else:collect(args.start,args.count,args.workers,args.teachers,args.opponents)
