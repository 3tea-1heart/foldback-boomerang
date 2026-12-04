"""Regenerate decision-time observations with the official engine and verify replay positions."""
import concurrent.futures
import gzip
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

def main():
    work = ROOT / "kit/runs/.v11"
    work.mkdir(exist_ok=True, parents=True)
    exe = work / "extract.exe"
    subprocess.run(["g++","-std=c++17","-O2","-static","-I","kit","v11/extract.cpp",
                    "-o","kit/runs/.v11/extract.exe"], cwd=ROOT, check=True)
    records = json.loads((HERE / "matches.json").read_text())
    dest = HERE / "features"
    dest.mkdir(exist_ok=True)
    def encode(path):
        mid = path.name.split(".")[0]
        r = records[mid]
        out = dest / (mid+".bin")
        tmp = out.with_suffix(".part")
        result = subprocess.run([str(exe), "maps/"+r["map"]+".txt", str(r["seed"]),str(r["seat"]),str(tmp)],
                                cwd=ROOT / "kit", input=gzip.decompress(path.read_bytes()))
        if result.returncode:
            raise ValueError((mid,result.returncode))
        tmp.replace(out)
    paths = sorted((HERE/"private-replays").glob("*.txt.gz"))
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(encode,paths))
    print("Verified",len(paths),"matches", flush=True)

if __name__ == "__main__":
    main()
