"""Extract winning players' action labels using DeepSeek's encoder on every frame of each game."""
import concurrent.futures
import gzip
import json
from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def main(output=None,feature_header=None):
    if output is not None:output=output.resolve()
    work=ROOT/"kit/runs"/(".v12-throw" if feature_header else ".v11")
    work.mkdir(exist_ok=True,parents=True)
    core=(HERE/"extract.cpp").read_text()
    actions=(ROOT/"v8/collect.cpp").read_text()
    label=actions[actions.index("                const dart::Player& me"):actions.index("                ++count;")]
    label=label.replace("acts[1 - s].act","pair[1-s].act")
    core=core.replace('#include "../training/features.hpp"\n#include "context.hpp"','#include "features.hpp"\nusing dart::i64;')
    core=core[:core.index("struct TrainingFrame")] + core[core.index("int main("):]
    core=core.replace("std::vector<TrainingFrame> frames;", """v8::Extractor ex; ex.init(gi);
    std::ofstream out(argv[4],std::ios::binary); if(!out) return 8;""")
    start=core.index("            frames.push_back")
    core=core[:start]+"""            v8::FeatureFrame ff; ex.extract(gi,o,ff.f.data());
            if(tick%2==0) {
                const int s=seat; auto a=pair[s];
"""+label+"\n            }\n"+core[core.index("            game.step",start):]
    start=core.index("    if(!confirmed)")
    core=core[:start]+"    return (!confirmed || !out) ? 7 : 0;\n}\n"
    if feature_header:
        core=core.replace('#include "features.hpp"','#include <bits/stdc++.h>\n'+feature_header)
        core=core.replace("if(tick%2==0)", "if(pair[seat].act==dart::A_THROW && o.my_dart().st==dart::D_HAND && (o.me().st==dart::S_FREE || o.me().st==dart::S_RECALL))")
        core=core.replace("v8::ActionLabel L = ", "la.ax=-la.ax; la.ay=-la.ay; v8::ActionLabel L = ")
    (work/"policydata.cpp").write_text(core,encoding="utf8")
    subprocess.run(["g++","-std=c++17","-O2","-static","-I","kit","-I","v8",str((work/"policydata.cpp").relative_to(ROOT)),
                    "-o",str((work/"policydata.exe").relative_to(ROOT))],cwd=ROOT,check=True)
    from sys import path
    path.insert(0,str(HERE))
    from fit import split
    manifest=json.loads((HERE/"matches.json").read_text()); meta={}
    for p in (HERE/"private-replays").glob("*.gz"):
        mid=p.name.split(".")[0];r=manifest[mid]
        meta[mid]=(p,r["map"],r["seed"],r["winner"],split(r["foe"]))
    for p in (HERE/"league-replays").glob("*.gz"):
        mid=p.name.split(".")[0]; model,opp,m,seed,seat=mid.split("-")
        end=gzip.decompress(p.read_bytes()).splitlines()[-1].split()
        if int(end[2])>=0:
            meta[mid]=(p,m,int(seed),int(end[2]),"train")
    dest=(output or HERE)/"policy-data";dest.mkdir(exist_ok=True,parents=True)
    def encode(item):
        mid,(p,m,seed,winner,part)=item
        out=dest/(mid+".dat")
        if not out.exists():
            tmp=out.with_suffix(".part")
            subprocess.run([str(work/"policydata.exe"),"maps/"+m+".txt",str(seed),str(winner),str(tmp)],
                           input=gzip.decompress(p.read_bytes()),cwd=ROOT/"kit",check=True)
            tmp.replace(out)
    with concurrent.futures.ThreadPoolExecutor(7) as pool: list(pool.map(encode,meta.items()))
    ((output or HERE)/"policy-partitions.json").write_text(json.dumps({mid:r[-1] for mid,r in meta.items()}))
    print("Policy demonstrations",len(meta),flush=True)
if __name__=="__main__": main()
