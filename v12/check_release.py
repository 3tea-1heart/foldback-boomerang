"""Freeze the last ablation by development score, then ask the server to replay own V11 fixtures."""
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"kit"))
import rank_cli
def read(folder):
    return [r for f in folder.glob("*.csv") for r in csv.DictReader(f.open())]
def fixtures():
    version="v_8b23d36c0282"
    data=rank_cli.call("GET","/api/rank/matches?version_id="+version+"&page_size=100",auth=False)
    rows=data["matches"];rng=random.Random(126150);rng.shuffle(rows)
    picked=[];opponents=set()
    for i,m in enumerate(("twinlakes","ruins","skybridge","stonecircle","icefloes","yinyang","icefloes","ruins")):
        options=[]
        for r in rows:
            seat=next(s for s in r["seats"] if s["version_id"]==version)
            foe=r["seats"][1-seat["seat"]]
            if r["replay_available"] and not seat["faults_count"]:
                options.append((r,seat,foe))
        r,s,foe=max(options,key=lambda v:(v[2]["bot_id"] not in opponents,v[0]["map_id"]==m,v[1]["seat"]==i%2))
        opponents.add(foe["bot_id"]);rows.remove(r)
        picked.append(dict(match=r["match_id"],opp=foe["bot_id"],foe_version=foe["version_id"],
             seed=r["seed"],map=r["map_id"],seat=s["seat"],old=s["score"]))
    return picked
def main():
    pub=HERE/"candidate";pub.mkdir(exist_ok=True)
    panel=pub/"server-panel.json"
    if not panel.exists():panel.write_text(json.dumps(fixtures(),indent=2))
    while not (HERE/"final/selection.json").exists() or len(read(HERE/"aim/dev"))!=192:time.sleep(2)
    sel=json.loads((HERE/"final/selection.json").read_text())
    base=sum(sel["scores"][sel["best"]].values());aim=sum(float(r["score"]) for r in read(HERE/"aim/dev"))
    source=HERE/("aim" if aim>base else "final")
    shutil.copyfile(source/"masked.cpp",pub/"player.cpp")
    shutil.copyfile(source/"direct.cpp",pub/"direct.cpp")
    shutil.copyfile(source/"weights.npz",pub/"weights.npz")
    player=(pub/"player.cpp").read_text(encoding="utf8");sha=hashlib.sha256(player.encode()).hexdigest()
    (pub/"selection.json").write_text(json.dumps(dict(base=base,aim=aim,choice=source.name,sha256=sha),indent=2))
    print("frozen",source.name,base,aim,flush=True)
    for r in json.loads(panel.read_text()):
        path=pub/(r["match"]+".json")
        if path.exists():
            assert json.loads(path.read_text())["sha256"]==sha
            continue
        body=dict(lang="cpp17",source=player,opponent_bot_id=r["opp"],replay_match_id=r["match"])
        t=rank_cli.call("POST","/api/rank/test-games?wait=25",body)
        while t["status"] in ("queued","running"):
            t=rank_cli.call("GET",f"/api/rank/test-games/{t['test_game_id']}?wait=25")
        result=t.get("result") or {}
        if "winner_seat" not in result:raise RuntimeError((t["status"],t.get("compile_diag")))
        assert (t["opponent_version_id"],t["replay_of_match_id"],t["map_id"],t["seed"],result["player_seat"])==(r["foe_version"],r["match"],r["map"],r["seed"],r["seat"])
        score=.5 if result["winner_seat"]==-1 else int(result["winner_seat"]==r["seat"])
        faults=result["seats"][r["seat"]]["faults_count"]
        result=dict(**r,sha256=sha,test_game_id=t["test_game_id"],score=score,faults=faults)
        path.write_text(json.dumps(result,indent=2));print("server",r["map"],r["old"],score,faults,flush=True)
if __name__=="__main__":main()
