"""Run isolated games on the official engine. Each job is one map/seed/seat."""
import argparse
import concurrent.futures
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "v8"))
import bench2 as bench
if not bench.KIT.samefile(ROOT/"kit"):
    bench.ROOT=ROOT
    bench.KIT=ROOT/"kit"
    bench.BUILD=bench.KIT/"runs/.v8bench"

def opponents():
    return {
        "v8": ROOT / "v8/v7_combo.cpp",
        "rush": HERE / "rush.cpp",
        "hyperion": ROOT / "downloads/hyperion/bot/player.cpp",
        "omni": ROOT / "downloads/omnidart/source/bots/v1_tactical.cpp",
        "omni3": ROOT / "downloads/omnidart/submissions/v2_omnidart-v3.cpp",
        "carbon": ROOT / "official/boomerang-team/bots/gemini-4-carbon/player.cpp",
        "apex": ROOT / "downloads/apex-boomerang-v5/player.cpp",
        "opus": ROOT / "downloads/opus-net/player.cpp",
        "astra": ROOT / "official/boomerang-team/bots/gpt-6.2-astra/player.cpp",
        "sol": ROOT / "official/boomerang-team/bots/gpt-6.2-sol/player.cpp",
        "fable": ROOT / "official/boomerang-team/bots/claude-fable-5.2/player.cpp",
        "strong": ROOT / "kit/sparring/strong.cpp",
    }

def harness(collect):
    source=(ROOT/"training/duel.cpp").read_text(encoding="utf8")
    source=source.replace('#include "features.hpp"', (ROOT/"training/features.hpp").read_text(encoding="utf8"))
    if collect:
        source=source.replace('int main(', (HERE/"leaf.hpp").read_text(encoding="utf8")+'\nint main(')
        source=source.replace('if(argc!=4)', 'if(argc!=5)')
        source=source.replace('int atDeath=', '''std::ofstream samples(argv[4],std::ios::binary);
    if(!samples) return 5;
    int atDeath=''')
        source=source.replace('dart::Action acts[2];', '''dart::Action acts[2];
        if(game.t%4==0) {
            for(int s:{seat,1-seat}) {
                auto row=leaf::describe(game,s);
                samples.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
            }
        }''')
    return bench.compile_unit(source,"v9duel")

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument("player",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--opponents",nargs="+",required=True)
    parser.add_argument("--seeds",nargs="+",type=int,required=True)
    parser.add_argument("--collect",action="store_true")
    parser.add_argument("--snapshots",type=Path,help="First-generation sibling checkpoints")
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    bench.BUILD.mkdir(parents=True,exist_ok=True)
    duel=harness(args.collect)
    actor=bench.adapter(args.player,"ours")
    pool_paths=opponents()
    if args.snapshots:
        pool_paths.update({n:args.snapshots/(n+"-1600.cpp") for n in ("league","tactics","endgame")})
    for name in args.opponents:
        path=pool_paths[name]
        if name=="omni3" and os.name=="nt":
            # This release expects the GNU math constant in strict C++17 mode.
            wrapper=bench.BUILD/"omni3-win.cpp"
            wrapper.write_text("#ifndef M_PI\n#define M_PI 3.14159265358979323846\n#endif\n"+
                               path.read_text(encoding="utf-8-sig"),encoding="utf8")
            path=wrapper
        other=bench.adapter(path,"other")
        objects=[actor,other,duel]
        key=hashlib.sha256(" ".join(p.name for p in objects).encode()).hexdigest()[:18]
        exe=bench.BUILD/(key+(".exe" if os.name=="nt" else ""))
        if not exe.exists():
            temporary=exe.with_suffix(f".{os.getpid()}.tmp.exe")
            subprocess.run(["g++",*[p.name for p in objects],"-static","-o",temporary.name],cwd=bench.BUILD,check=True)
            try:
                os.link(temporary,exe)
            except FileExistsError:
                pass
            temporary.unlink()
        out=args.output/(name+".csv")
        keys=set()
        if out.exists():
            with out.open() as f:
                for row in csv.DictReader(f):
                    keys.add((row['map'],int(row['seed']),int(row['seat'])))
        def fight(job):
            m,s,seat=job
            cmd=[str(exe),"maps/"+m+".txt",str(s),str(seat)]
            if args.collect:
                data=args.output/f"{name}-{m}-{s}-{seat}.bin"
                cmd.append(str(data.with_suffix(".partial").resolve()))
            stdout=subprocess.check_output(cmd,cwd=bench.KIT,timeout=150)
            winner,ticks,c1,c2=map(int,stdout.split()[:4])
            if args.collect:
                if data.with_suffix(".partial").stat().st_size!=((ticks+3)//4)*2*44*4:
                    raise ValueError(f"incomplete game {job}")
                data.with_suffix(".partial").replace(data)
            return (*job,winner,ticks,c1,c2,0.5 if winner<0 else int(winner==seat))
        jobs=[(m,s,k) for s in args.seeds for m in bench.MAPS for k in (0,1) if (m,s,k) not in keys]
        with out.open("a",newline="") as f, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            writer=csv.writer(f)
            if not f.tell(): writer.writerow(["map","seed","seat","winner","steps","cause_self","cause_enemy","score"])
            for row in pool.map(fight,jobs):
                writer.writerow(row)
                f.flush()
        print(name,len(jobs),"games completed",flush=True)
if __name__=="__main__":
    run()
