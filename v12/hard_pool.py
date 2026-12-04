"""Collect fresh on-policy episodes against external sparring and the historic champion."""
import csv
import json
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from challenge import run
def main():
    index=HERE/"selection/result.json"
    while not index.exists():time.sleep(2)
    parent=HERE/json.loads(index.read_text())["weights"]
    for u in range(1,13):
        work=HERE/"hard"/f"r{u:02d}";work.mkdir(parents=True,exist_ok=True)
        if u>1:parent=work.parent/f"r{u-1:02d}"/"weights.npz"
        while not parent.exists():time.sleep(2)
        pool=["v11","apex","hyperion","sword",("rush" if u%2 else "strong"),("riptide" if u%2 else "v9")]
        run(parent,work/"episodes",pool,[12501+u*3,12502+u*3],sample=True)
        fixtures=[]
        for f in (work/"episodes").glob("*.csv"):
            with f.open() as stream:fixtures.extend(csv.DictReader(stream))
        report=dict(weights=str(parent.relative_to(HERE)),games=len(fixtures),points=sum(float(r["score"]) for r in fixtures),
                    frames=sum(int(r["steps"]) for r in fixtures))
        tmp=work/"collected.part";tmp.write_text(json.dumps(report));tmp.replace(work/"collected.json")
        print(u,report,flush=True)
if __name__=="__main__": main()
