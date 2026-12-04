"""Fit only the throw head with fine angular bins facing the opponent."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build import export
from ppo import Brain
DT=np.dtype([("x","<f4",256),("y","u1",4)])
def main():
    area=HERE/"aim"
    while not (area/"policy-partitions.json").exists() or not (HERE/"final/selection.json").exists():time.sleep(2)
    torch.manual_seed(1219);torch.set_num_threads(3)
    params=dict(np.load(HERE/"final/weights.npz"))
    net=Brain(params).policy
    meta=json.loads((area/"policy-partitions.json").read_text())
    def get(fold):
        a=np.concatenate([np.fromfile(area/"policy-data"/(k+".dat"),DT) for k,v in meta.items() if v==fold])
        with torch.no_grad():h=net[:-1](torch.from_numpy(a["x"].copy()))
        return h,torch.from_numpy(a["y"][:,2].copy()).long()
    x,y=get("train");vx,vy=get("valid");tx,ty=get("test")
    angles=np.array([0,1.5,3.2,5.5,8.5,12,16.5,22,29,38,50,65,85,108,132,156,180,-156,-132,-108,-85,-65,-50,-38,-29,-22,-16.5,-12,-8.5,-5.5,-3.2,-1.5])
    circ=lambda v:np.abs((v+180)%360-180)
    init=circ((angles[:,None]+180)-angles[None,:]).argmin(1)
    head=nn.Linear(x.shape[1],32)
    with torch.no_grad():
        head.weight.copy_(net[-1].weight[22:54][init]);head.bias.copy_(net[-1].bias[22:54][init])
    soft=np.exp(-.5*(circ(angles[:,None]-angles[None,:])/3.5)**2)
    target=torch.tensor(soft/soft.sum(1,keepdims=True),dtype=torch.float32)
    opt=torch.optim.AdamW(head.parameters(),lr=.0007)
    best=float("inf")
    for epoch in range(45):
        for i in torch.randperm(len(x)).split(192):
            loss=-(torch.log_softmax(head(x[i]),1)*target[y[i]]).sum(1).mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            validation=float(F.cross_entropy(head(vx),vy))
            if validation<best:
                best=validation;best_epoch=epoch;w=head.weight.numpy().copy();b=head.bias.numpy().copy()
    with torch.no_grad():
        old=np.array((net[-1](tx)[:,22:54]).argmax(1));new=np.array((tx@torch.from_numpy(w).T+torch.from_numpy(b)).argmax(1))
    labels=angles[ty.numpy()]
    report=dict(samples=[len(x),len(vx),len(tx)],best_epoch=best_epoch+1,
        old_degrees=float(circ(angles[old]+180-labels).mean()),new_degrees=float(circ(angles[new]-labels).mean()))
    params["4.weight"][22:54]=w;params["4.bias"][22:54]=b
    params["toward_foe"]=np.array(1)
    np.savez_compressed(area/"weights.npz",**params)
    export(area/"weights.npz",area)
    (area/"fit.json").write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=="__main__":main()
