"""Describe comparable ladder strata and the last observable state before each sampled loss."""
import collections
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def main():
    records=json.loads((HERE/"matches.json").read_text())
    common={}
    for version in ("v9","v10"):
        group=collections.defaultdict(list)
        for r in records.values():
            if r["version"]==version:
                group[r["foe_version"],r["map"],r["seat"]].append(r["score"])
        common[version]=group
    keys=common["v9"].keys()&common["v10"].keys()
    report={"records":collections.Counter(r["version"] for r in records.values()),"strata":len(keys),
            "stratified_score":{v:float(np.mean([np.mean(g[k]) for k in keys])) for v,g in common.items()}}
    losses=collections.defaultdict(collections.Counter)
    for path in (HERE/"private-replays").glob("*.gz"):
        r=records[path.name.split(".")[0]]
        if r["score"]!=0: continue
        lines=gzip.decompress(path.read_bytes()).splitlines()
        states=[l.split(b"|") for l in lines if l.startswith(b"S ")]
        seat=r["seat"]; foe=1-seat
        result=[l.split() for l in lines if l.startswith(b"RESULT ")][seat]
        cause=int(result[4]); dead=int(result[3])
        losses[r["version"]]["cause_"+str(cause)]+=1
        if cause==1 and dead>=5:
            # dead_t is the resolving step. Replays store the pre-action S state.
            obs=states[dead-4]
            seen_dart=int(obs[3+foe].split()[0]); last_own=int(states[dead][1+seat].split()[6])
            losses[r["version"]]["dart_observed_"+str(seen_dart)]+=1
            losses[r["version"]]["my_state_"+str(last_own)]+=1
    report["losses"]=losses
    (HERE/"review.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=="__main__": main()
