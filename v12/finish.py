"""Freeze the highest development score before benchmarking the actual single-file submission."""
import json
from pathlib import Path
import shutil
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build import export
from challenge import run,arena
from select_policy import score

def main():
    sel=HERE/"selection/result.json"
    while not sel.exists():time.sleep(2)
    first=json.loads(sel.read_text())
    models={"selfplay":HERE/first["weights"]}
    for u in (3,6,9,12):models[f"external-{u}"]=HERE/"hard"/f"r{u:02d}"/"weights.npz"
    table={"selfplay":first["confirm"][first["best"]]}
    for key,path in list(models.items())[1:]:
        while not path.exists():time.sleep(2)
        panel=HERE/"selection"/"external"/key
        run(path,panel,["v11","hyperion","rush","riptide"],[12431,12432,12433,12434])
        table[key]=score(panel);print(key,table[key],flush=True)
    best=max(table,key=lambda k:sum(table[k].values())+.25*min(table[k].values()))
    final=HERE/"final";final.mkdir(exist_ok=True)
    shutil.copyfile(models[best],final/"weights.npz")
    export(final/"weights.npz",final)
    (final/"selection.json").write_text(json.dumps(dict(best=best,scores=table,
        checkpoint=str(models[best].relative_to(HERE))),indent=2))
    # Run the exported file through the normal adapter; the flexible validation executable is no longer involved.
    for mode in ("masked","direct"):
        sys.argv=["arena",str(final/(mode+".cpp")),str(HERE/"holdout"/mode),"--seeds","12641","12642","12643","12644",
                  "--opponents","opus","omni3","astral","hunyuan","glm","neon","--workers","8"]
        arena.main()
    sys.argv=["arena",str(final/"masked.cpp"),str(HERE/"duel-v11"),"--seeds",*map(str,range(12661,12669)),
              "--opponents","v11","--workers","8"];arena.main()

if __name__=="__main__":main()
