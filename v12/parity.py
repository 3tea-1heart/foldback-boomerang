"""Verify the deployed C++ logits against the training weights on recorded observations."""
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def main():
    shader=Path(sys.argv[1]).resolve();params=np.load(Path(sys.argv[2]))
    out=Path(sys.argv[3]);out.parent.mkdir(parents=True,exist_ok=True)
    work=ROOT/"kit/runs/.v12";work.mkdir(parents=True,exist_ok=True)
    tag=out.stem
    source=shader.read_text(encoding="utf8").replace("encoder.init(gi);","")
    source=source[:source.index("DART_MAIN(actionnet::Actor)")]+"""
#include <fcntl.h>
#include <io.h>
#include <cstdio>
int main(){
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
    actionnet::Actor model; dart::GameInfo empty;model.init(empty);
    float x[256],y[86];
    while(fread(x,sizeof(float),256,stdin)==256){model.forward(x,y);fwrite(y,sizeof(float),86,stdout);}
}
"""
    (work/(tag+".cpp")).write_text(source,encoding="utf8")
    subprocess.run(["g++","-std=c++17","-O2","-I","../..",tag+".cpp","-static","-o",tag+".exe"],cwd=work,check=True)
    files=sorted((HERE/"round1").glob("*.dat"))[::23]
    dtype=np.dtype([("x","<f4",256),("label","u1",4)])
    x=np.concatenate([np.fromfile(f,dtype)["x"][::19] for f in files]).copy()
    def run(q):
        y=x
        for i in (0,2,4):
            w=params[f"{i}.weight"]
            if q:
                s=np.maximum(np.abs(w).max(1),1e-9)/127
                w=np.rint(w/s[:,None]).clip(-127,127)*s[:,None]
            y=y@w.T+params[f"{i}.bias"]
            if i!=4:y=y/(1+np.exp(-np.clip(y,-50,50)))
        return y
    raw=subprocess.check_output([str(work/(tag+".exe"))],input=x.tobytes())
    native=np.frombuffer(raw,"f").reshape(-1,86)
    q=run(True);fp=run(False);error=float(np.max(np.abs(native-q)))
    if error>.001:raise ValueError(("C++ parity failure",error))
    result=dict(samples=len(x),quantized_logit_max_error=error,
                fp32_action_agreement=float(np.mean(native[:,17:22].argmax(1)==fp[:,17:22].argmax(1))),
                fp32_move_agreement=float(np.mean(native[:,:17].argmax(1)==fp[:,:17].argmax(1))))
    out.write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=="__main__":main()
