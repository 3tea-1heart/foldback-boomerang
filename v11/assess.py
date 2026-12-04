"""Compare one point per win and half per draw, pairing map, seed, seat and opponent."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

HERE=Path(__file__).resolve().parent
def load(folder):
    matches={}
    for path in sorted(folder.glob("*.csv")):
        for r in csv.DictReader(path.open()):
            matches[path.stem,r["map"],int(r["seed"]),int(r["seat"])]=float(r["score"])
    return matches

def compare(rows,baseline):
    if rows.keys()!=baseline.keys(): raise ValueError("Incomplete paired panel")
    blocks=collections.defaultdict(list)
    for (opp,m,seed,seat),score in rows.items():
        blocks[opp,seed].append(score-baseline[opp,m,seed,seat])
    data=np.array([np.mean(a) for a in blocks.values()])
    rng=np.random.default_rng(111)
    ci=np.percentile(data[rng.integers(len(data),size=(10000,len(data)))].mean(1)*100,[2.5,97.5])
    return {"points":sum(rows.values()),"n":len(rows),"delta_points":sum(rows.values())-sum(baseline.values()),
            "delta_pp":round(100*float(data.mean()),2),"paired_ci_pp":ci.round(2).tolist()}

def main():
    arg=argparse.ArgumentParser();arg.add_argument("panel",choices=["dev","blind"]);opts=arg.parse_args()
    folder=HERE/opts.panel
    series={p.name:load(p) for p in sorted(folder.iterdir()) if p.is_dir()}
    n=288 if opts.panel=="dev" else 576
    assert all(len(r)==n for r in series.values()), {k:len(v) for k,v in series.items()}
    result={}
    for model,rows in series.items():
        result[model]=dict(v9=compare(rows,series["v9"]),v10=compare(rows,series["v10"]),
            opponents={op:sum(v for (o,*_),v in rows.items() if o==op) for op in sorted({k[0] for k in rows})})
    if opts.panel=="dev":
        assert len(series)==10
        # Exclude baseline entrants; avoid preferring wins concentrated in a single opponent.
        def objective(name):
            delta=np.array([v-result["v9"]["opponents"][op] for op,v in result[name]["opponents"].items()])
            return delta.sum()+.45*np.sort(delta)[:2].sum()
        picked=max((k for k in series if k not in ("v9","v10")),key=objective)
        stage,leaf=("second",picked[7:]) if picked.startswith("second-") else ("models",picked)
        if picked in ("direct","hybrid"): stage="policy"
        dest=HERE/"frozen";dest.mkdir(exist_ok=True)
        src=HERE/stage/leaf/"player.cpp"
        shutil.copyfile(src,dest/"player.cpp")
        (dest/"selection.json").write_text(json.dumps(dict(branch=picked,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                   development_objective=float(objective(picked))),indent=2))
        print("frozen",picked,flush=True)
    (HERE/(opts.panel+"-scores.json")).write_text(json.dumps(result,indent=2))
    for name,v in result.items(): print(name,v["v9"],flush=True)

if __name__=="__main__": main()
