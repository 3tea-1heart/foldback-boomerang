"""Run the exact frozen source through official preflight and matched unranked server tests."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"kit"))
import rank_cli

def main():
    dest=HERE/"candidate"
    while not (dest/"selection.json").exists():time.sleep(2)
    src=(dest/"player.cpp").read_text(encoding="utf8")
    sha=hashlib.sha256(src.encode()).hexdigest()
    assert sha==json.loads((dest/"selection.json").read_text())["sha256"]
    pre=dest/"preflight.json"
    if not pre.exists():
        output=subprocess.check_output([sys.executable,"play.py","--source",str(dest/"player.cpp"),"--preflight","--json"],cwd=ROOT/"kit",timeout=180)
        report=json.loads(output);assert report["ok"];pre.write_bytes(output)
    rows=json.loads((HERE/"panel.json").read_text())
    for row in rows:
        path=dest/(row["match"]+".json")
        if path.exists():
            assert json.loads(path.read_text())["sha256"]==sha
            continue
        req=dict(lang="cpp17",source=src,opponent_bot_id=row["opp"],replay_match_id=row["match"])
        t=rank_cli.call("POST","/api/rank/test-games?wait=25",req)
        while t["status"] in ("queued","running"):
            t=rank_cli.call("GET","/api/rank/test-games/"+t["test_game_id"]+"?wait=25")
        res=t.get("result") or {}
        if "winner_seat" not in res:raise RuntimeError((t["status"],t.get("compile_diag")))
        keys=t["opponent_version_id"],t["map_id"],t["seed"],res["player_seat"],t["replay_of_match_id"]
        assert keys==(row["foe_version"],row["map"],row["seed"],row["seat"],row["match"])
        score=.5 if res["winner_seat"]==-1 else int(res["winner_seat"]==row["seat"])
        data=dict(**row,sha256=sha,test_game_id=t["test_game_id"],score=score,faults=res["seats"][row["seat"]]["faults_count"])
        path.write_text(json.dumps(data,indent=2));print(t["test_game_id"],row["old"],score,flush=True)

if __name__=="__main__":main()
