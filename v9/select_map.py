"""Choose a value expert per map from paired development games, with shrinkage."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
MAPS={"twinlakes":424,"yinyang":344,"stonecircle":256,"skybridge":416,"ruins":220,"icefloes":312}
OPPONENTS=("v8","astra","strong","apex","hyperion")

def scores(folder):
    result={}
    for opp in OPPONENTS:
        with (folder/(opp+".csv")).open() as f:
            for r in csv.DictReader(f):
                result[(opp,r["map"],int(r["seed"]),int(r["seat"]))]=float(r["score"])
    return result

def select(root,out,confirm=False):
    paths={n:(root/gen/(n+".inc"),root/tune/n) for gen,tune,n in [
        ("gen1","tune","tactics"),("gen2","tune2","earlywin"),
        ("gen2","tune2","survive"),("gen2","tune2","result")]}
    ref=scores(root/"baseline")
    ratings={}
    for name,(_,path) in paths.items():
        vals=scores(path)
        assert vals.keys()==ref.keys() and len(vals)==240
        bymap={}
        for m in MAPS:
            deltas=[np.mean([v-ref[k] for k,v in vals.items() if k[:2]==(opp,m)]) for opp in OPPONENTS]
            bymap[m]=float(np.mean(deltas))
        mean=np.mean(list(bymap.values()))
        ratings[name]={m:.60*d+.40*mean for m,d in bymap.items()}
    choices={}
    for m in MAPS:
        top=max(paths,key=lambda n:ratings[n][m])
        choices[m]=top if ratings[top][m]>.025 else "v8"
    if confirm:
        candidate=scores(root/"select/map")
        reference=scores(root/"select/v8")
        assert candidate.keys()==reference.keys() and len(reference)==360
        for m in MAPS:
            if sum(s-reference[k] for k,s in candidate.items() if k[1]==m)<=0:
                choices[m]="v8"
    used=sorted(set(choices.values())-{"v8"})
    source=(root/"gen1/tactics-1600.cpp").read_text(encoding="utf8")
    k=source.index("namespace tactics {")
    end=source.index("inline float leafValue",k)
    stop=source.index("\n",end)
    replacement="".join(paths[n][0].read_text() for n in used)
    replacement+="\ninline float leafValue(const dart::Game& g,int seat,int expert) {\n"
    replacement+="    if(expert==0) return 0;\n    auto row=leaf::describe(g,seat);\n    switch(expert) {\n"
    for i,n in enumerate(used,1):
        replacement+=f"        case {i}: return {n}::value(row);\n"
    replacement+="        default: return 0;\n    }\n}\n"
    source=source[:k]+replacement+source[stop:]
    source=source.replace("float rootValue=0;","int valueExpert=0;\n    float rootValue=0;")
    block="switch(pitCount) {\n"
    for m,n in choices.items():
        if n!="v8": block+=f"        case {MAPS[m]}: valueExpert={1+used.index(n)}; break; // {m}: {n}\n"
    block+="        default: valueExpert=0;\n        }\n        "
    source=source.replace("gi=&game; profile=chooseProfile(game);",block+"gi=&game; profile=chooseProfile(game);")
    source=source.replace("leafValue(g,us)","leafValue(g,us,valueExpert)").replace("leafValue(now,us)","leafValue(now,us,valueExpert)")
    source=source.replace("if(style==0 && sight>=0 && tick-sight<15)","if(valueExpert && style==0 && sight>=0 && tick-sight<15)")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(source,encoding="utf8",newline="\n")
    out.with_suffix(".json").write_text(json.dumps(dict(ratings=ratings,choices=choices),indent=2))
    print(choices)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--confirm",action="store_true")
    args=p.parse_args(); select(args.root,args.out,args.confirm)
