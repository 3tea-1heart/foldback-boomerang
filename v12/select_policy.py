"""Pick a policy checkpoint on development fixtures, then confirm the top three on new seeds."""
import csv
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from challenge import run
def score(path):
    per={}
    for file in path.glob("*.csv"):
        with file.open() as f:per[file.stem]=sum(float(r["score"]) for r in csv.DictReader(f))
    return per
def main():
    boards={}
    opps=["v11","hyperion","rush","riptide"]
    rounds=[8,24,48,80,104,128]
    root=HERE/"selection"
    models={"imitation":HERE/"width384/weights.npz"}
    for u in rounds:
        for style in ("balanced","pressure","survive"):
            name=f"{u:03d}-{style}";models[name]=HERE/"ppo"/f"u{u:04d}"/style/"weights.npz"
    for key,model in models.items():
        while not model.exists():time.sleep(2)
        run(model,root/"screen"/key,opps,[12381])
        boards[key]=score(root/"screen"/key)
        print(key,sum(boards[key].values()),flush=True)
    finalists=sorted(boards,key=lambda k:sum(boards[k].values()),reverse=True)[:3]
    confirmed={}
    for name in finalists:
        run(models[name],root/"confirm"/name,opps,[12431,12432,12433,12434])
        confirmed[name]=score(root/"confirm"/name)
    best=max(confirmed,key=lambda k:sum(confirmed[k].values())+.25*min(confirmed[k].values()))
    record=dict(screen=boards,confirm=confirmed,best=best,weights=str(models[best].relative_to(HERE)))
    (root/"result.json").write_text(json.dumps(record,indent=2));print("Selected",best,confirmed[best],flush=True)
if __name__=="__main__":main()
