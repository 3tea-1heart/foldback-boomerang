"""Replay a preselected panel of our historical ranked games on the official server."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fit import split
sys.path.insert(0,str(HERE.parent/"kit"))
import rank_cli

def fixtures():
    used=set(json.loads((HERE/"sample.json").read_text()))
    records=json.loads((HERE/"matches.json").read_text())
    rng=random.Random(11904)
    picked=[]; opponents={}
    for version in ("v9","v10"):
        candidates=[(mid,r) for mid,r in sorted(records.items()) if mid not in used and r["version"]==version
                    and split(r["foe"])=="test" and r["available"] and not r["faults"]]
        rng.shuffle(candidates)
        for i,m in enumerate(("skybridge","stonecircle","ruins","twinlakes","icefloes","yinyang","skybridge","ruins")):
            mid,r=max(candidates,key=lambda item:(-opponents.get(item[1]["foe"],0),
                           2*(item[1]["map"]==m)+(item[1]["seat"]==i%2)))
            candidates.remove((mid,r))
            opponents[r["foe"]]=1+opponents.get(r["foe"],0)
            picked.append({"match":mid,**r})
    return picked

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");args=parser.parse_args()
    sheet=HERE/"rematch-panel.json"
    if not sheet.exists(): sheet.write_text(json.dumps(fixtures(),indent=2))
    if not args.run: return
    player=(HERE/"frozen/player.cpp").read_text(encoding="utf8")
    sha=hashlib.sha256(player.encode()).hexdigest()
    dest=HERE/"server-tests";dest.mkdir(exist_ok=True)
    for r in json.loads(sheet.read_text()):
        file=dest/(r["match"]+".json")
        if file.exists():
            if json.loads(file.read_text())["sha256"]!=sha: raise ValueError("Candidate changed")
            continue
        body=dict(lang="cpp17",source=player,opponent_bot_id=r["foe"],replay_match_id=r["match"])
        cached=dest/(r["match"]+".response")
        if cached.exists(): t=json.loads(cached.read_text(encoding="utf8"))
        else: t=rank_cli.call("POST","/api/rank/test-games?wait=25",body)
        while t["status"] in ("queued","running"):
            t=rank_cli.call("GET",f"/api/rank/test-games/{t['test_game_id']}?wait=25")
        cached.write_text(json.dumps(t,ensure_ascii=False),encoding="utf8")
        res=t.get("result") or {}
        if t["status"] not in ("done","completed","finished","success") or "winner_seat" not in res:
            print("Unexpected result",str({k:v for k,v in t.items() if k not in ("logs","source")})[:1400],flush=True)
            raise RuntimeError(t["status"])
        seat=r["seat"]
        if int(t["seed"])!=r["seed"] or t["map_id"]!=r["map"]: raise ValueError("Fixture mismatch")
        winner=res["winner_seat"]
        save=dict(sha256=sha,test_game_id=t["test_game_id"],status=t["status"],map=t["map_id"],seed=t["seed"],seat=seat,
                  score=.5 if winner==-1 else int(winner==seat),historical_score=r["score"],baseline=r["version"],
                  result={k:v for k,v in res.items() if k not in ("step_cpu_ms_x10","logs")})
        file.write_text(json.dumps(save,indent=2,ensure_ascii=False),encoding="utf8")
        print(r["version"],r["map"],r["score"],save["score"],flush=True)

if __name__=="__main__": main()
