"""Fit the same action network to V11's answers on the student's own trajectories."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DT=np.dtype([("x","<f4",256),("y","u1",4)])

def main():
    p=argparse.ArgumentParser();p.add_argument("start",type=Path);p.add_argument("out",type=Path)
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--fresh-width",type=int);p.add_argument("--epochs",type=int,default=45)
    args=p.parse_args()
    torch.manual_seed(12043);torch.set_num_threads(4)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def batch(files):
        a=np.concatenate([np.fromfile(f,DT) for f in files])
        return torch.tensor(a["x"].copy(),device=dev),torch.tensor(a["y"].copy(),device=dev).long()
    files=[f for d in args.folders for f in sorted(d.glob("*.dat"))]
    valid=[f for f in files if int(f.stem.split("_")[-2])%10==6]
    held=set(valid)
    x,y=batch([f for f in files if f not in held]);vx,vy=batch(valid)
    meta=json.loads((ROOT/"v11/policy-partitions.json").read_text())
    ax,ay=batch([ROOT/"v11/policy-data"/(k+".dat") for k,v in meta.items() if v=="train"][::2])
    width=args.fresh_width or np.load(args.start)["0.weight"].shape[0]
    net=nn.Sequential(nn.Linear(256,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,86)).to(dev)
    if not args.fresh_width:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in np.load(args.start).items()})
    torch.manual_seed(12043)  # Identical shuffled batches for width comparisons.
    opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.01)
    freq=torch.bincount(y[:,1],minlength=5).clamp_min(1)
    balance=(freq[0]/freq).float().pow(.32).clamp(1.,4.)
    def loss(logits,l):
        move,act,aim=l[:,:3].T
        value=F.cross_entropy(logits[:,:17],move)+1.5*F.cross_entropy(logits[:,17:22],act,weight=balance)
        for kind,offset,size in ((1,22,32),(2,54,16),(3,70,16)):
            mask=act==kind
            per=F.cross_entropy(logits[:,offset:offset+size],aim.clamp(0,size-1),reduction="none")
            value+=.4*(per*mask).sum()/mask.sum().clamp_min(1)
        return value
    best=float("inf");history=[]
    for epoch in range(args.epochs):
        for ix in torch.randperm(len(x),device=dev).split(512):
            ai=torch.randint(len(ax),(max(1,len(ix)//4),),device=dev)
            obj=loss(net(torch.cat((x[ix],ax[ai]))),torch.cat((y[ix],ay[ai])))
            opt.zero_grad(set_to_none=True);obj.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        with torch.no_grad():
            val=float(loss(net(vx),vy));history.append(val)
            if val<best:
                best=val;best_epoch=epoch;state={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
        if not args.fresh_width and epoch-best_epoch>=8:break
    args.out.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.out/"weights.npz",**state)
    report=dict(train_games=len(files)-len(valid),valid_games=len(valid),training_frames=len(x),valid_frames=len(vx),
                anchor_frames=len(ax),nonzero_dash_cells=int(torch.count_nonzero(x[:,33:96:4])),
                total_dash_cells=len(x)*16,action_counts=freq.cpu().tolist(),best_epoch=best_epoch+1,validation=history,
                width=width,parameters=sum(p.numel() for p in net.parameters()),epochs=len(history))
    (args.out/"fit.json").write_text(json.dumps(report,indent=2))
    sys.path.insert(0,str(HERE));from build import export
    export(args.out/"weights.npz",args.out)
    print({k:v for k,v in report.items() if k!="validation"},flush=True)
if __name__=="__main__":main()
