"""Select on development fixtures, train three readouts on sibling matches, then freeze for blind play."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from league import arena, BLIND, DEVELOP
from build_actor import export

def matches(actor,out,foes,seeds):
    sys.argv=["arena",str(actor),str(out),"--opponents",*foes,"--seeds",*map(str,seeds),"--workers","8"]
    arena.main()
    rows=[r for foe in foes for r in csv.DictReader((out/(foe+".csv")).open())]
    if len(rows)!=12*len(seeds)*len(foes):raise RuntimeError("Incomplete schedule")
    return sum(float(r["score"]) for r in rows)

def wait_model(width):
    file=HERE/"fit"/str(width)/"style2.cpp"
    while not file.exists():time.sleep(3)

def save(path,data):
    path.write_text(json.dumps(data,indent=2),encoding="utf8")

def main():
    dev={};base=HERE/"fit";work=HERE/"league";work.mkdir(exist_ok=True)
    for width in (192,448):
        wait_model(width)
        for style in (-1,0,1,2):
            key=f"{width}_{style}"
            dev[key]=matches(base/str(width)/f"style{style}.cpp",work/"dev"/key,DEVELOP,[131991,131992])
            save(work/"dev.json",dev)
    width=int(max(dev,key=dev.get).split("_")[0])
    data=dict(np.load(base/str(width)/"weights.npz"))
    # A common fitted backbone starts three siblings. Optimize readout biases by paired terminal scores.
    rng=np.random.default_rng(139515);learned={};trace={}
    for k in range(3):arena.POOL[f"sibling{k}"]=base/str(width)/f"style{k}.cpp"
    for style in range(3):
        scores={};arms=[]
        foes=[f"sibling{(style+1)%3}",f"sibling{(style+2)%3}","neonweb","rush","hyperion"]
        perturb=np.zeros(86,"f")
        perturb[17:22]=rng.normal(0,.52,5)
        angles=np.arange(16)*np.pi/8
        perturb[1:17]=np.cos(angles)*rng.normal(0,.36)
        perturb[70:86]=np.cos(angles)*rng.normal(0,.30)
        for sign in (0,1,-1):
            out=work/"returns"/f"s{style}_{sign}";out.mkdir(exist_ok=True,parents=True)
            path=out/"weights.npz";np.savez_compressed(path,**{**data,"4.bias":data["4.bias"]+sign*perturb})
            cpp=out/"player.cpp";export(path,cpp,style)
            scores[sign]=matches(cpp,out/"games",foes,[132615,132616]);arms.append((scores[sign],sign,path,cpp))
        best=max(arms,key=lambda a:a[0]);key=f"league_{style}"
        learned[key]=(best[2],best[3],style)
        trace[key]={"score_by_sign":scores,"selected":best[1],"fixtures_per_sign":120}
        save(work/"returns.json",trace)
    pool={k:(base/k.split("_")[0]/"weights.npz",base/k.split("_")[0]/("style"+k.split("_")[1]+".cpp"),int(k.split("_")[1])) for k in dev}
    pool.update(learned)
    for k,(weights,cpp,style) in learned.items():
        dev[k]=matches(cpp,work/"dev"/k,DEVELOP,[131991,131992])
    winner=max(dev,key=dev.get);weights,cpp,style=pool[winner]
    dest=HERE/"candidate";dest.mkdir(exist_ok=True)
    shutil.copyfile(weights,dest/"weights.npz");shutil.copyfile(cpp,dest/"player.cpp")
    export(weights,dest/"direct.cpp",style,False)
    sha=hashlib.sha256(cpp.read_bytes()).hexdigest()
    save(dest/"selection.json",{"winner":winner,"style":style,"dev":dev,"dev_games":96,"sha256":sha})
    print("FROZEN",winner,sha,flush=True)
    for variant in ("player","direct"):
        matches(dest/(variant+".cpp"),HERE/"blind"/variant,BLIND,[139011,139012,139013])
    matches(dest/"player.cpp",HERE/"duel",["v11","v12"],[138611,138612,138613,138614])

if __name__=="__main__":main()
