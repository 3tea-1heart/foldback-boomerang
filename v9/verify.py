"""Recalculate both mirror seats from the winner and check the archived comparisons."""
import csv
import io
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
MAPS={"twinlakes","yinyang","stonecircle","skybridge","ruins","icefloes"}

def load(archive,path):
    rows={}
    with archive.open(path) as f:
        for row in csv.DictReader(io.TextIOWrapper(f,encoding="utf8")):
            key=row["map"],int(row["seed"]),int(row["seat"])
            winner=int(row["winner"])
            value=.5 if winner==-1 else int(key[2]==winner)
            assert key not in rows and winner in (-1,0,1) and value==float(row["score"])
            rows[key]=value
    seeds={k[1] for k in rows}
    assert set(rows)=={(m,s,k) for m in MAPS for s in seeds for k in (0,1)}
    return rows

if __name__=="__main__":
    with zipfile.ZipFile(HERE/"games.zip") as games:
        for path in games.namelist():
            if path.endswith(".csv"): load(games,path)
        for study in ("blind","confirm"):
            for path in sorted(p for p in games.namelist() if p.startswith(study+"/v9/")):
                v9=load(games,path); v8=load(games,path.replace("/v9/","/v8/"))
                assert v8.keys()==v9.keys()
                print(path,"V8",sum(v8.values()),"V9",sum(v9.values()),"games",len(v9))
