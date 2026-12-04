"""Behavioral cloning of actual winners, anchored by a smaller sample of historical official teachers."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
DT=np.dtype([("x","<f4",256),("labels","u1",4)])
def main():
    torch.manual_seed(1173)
    torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts=json.loads((HERE/"policy-partitions.json").read_text())
    def data(files):
        a=np.concatenate([np.fromfile(p,DT) for p in files])
        return torch.tensor(a["x"].copy(),device=device),torch.tensor(a["labels"].copy(),device=device).long()
    def local(part):return data([HERE/"policy-data"/(mid+".dat") for mid,p in parts.items() if p==part])
    x,y=local("train"); vx,vy=local("valid"); tx,ty=local("test")
    # Seeds of all external evaluations are distinct from the historical demonstration seeds.
    old=sorted((HERE.parent/"v8/data").glob("astra-t-*.dat"))[::3]
    ox,oy=data(old)
    net=nn.Sequential(nn.Linear(256,160),nn.SiLU(),nn.Linear(160,160),nn.SiLU(),nn.Linear(160,86)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.006)
    def loss(out,labels):
        move,act,aim=labels[:,:3].T
        total=F.cross_entropy(out[:,:17],move)+1.3*F.cross_entropy(out[:,17:22],act)
        for action,start,end in ((1,22,54),(2,54,70),(3,70,86)):
            per=F.cross_entropy(out[:,start:end],aim.clamp(0,end-start-1),reduction="none")
            selected=act==action
            total=total+.38*(per*selected).sum()/selected.sum().clamp_min(1)
        return total
    best=float("inf"); history=[]
    for epoch in range(50):
        net.train()
        for ix in torch.randperm(len(x),device=device).split(768):
            extra=torch.randint(len(ox),(max(1,len(ix)//5),),device=device)
            bx=torch.cat((x[ix],ox[extra])); by=torch.cat((y[ix],oy[extra]))
            obj=loss(net(bx),by); opt.zero_grad(set_to_none=True)
            obj.backward(); nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        with torch.no_grad():
            valid=float(loss(net(vx),vy)); history.append(round(valid,5))
            if valid<best:
                best=valid; best_epoch=epoch; weights={k:v.cpu().clone() for k,v in net.state_dict().items()}
        if epoch-best_epoch>=9: break
    net.load_state_dict(weights)
    with torch.no_grad():
        logits=net(tx)
        metric={"test_loss":float(loss(logits,ty)),"move_accuracy":float((logits[:,:17].argmax(1)==ty[:,0]).float().mean()),
                "act_accuracy":float((logits[:,17:22].argmax(1)==ty[:,1]).float().mean())}
    target=HERE/"policy";target.mkdir(exist_ok=True)
    np.savez_compressed(target/"weights.npz",**{k:v.numpy() for k,v in weights.items()})
    report=dict(device=str(device),hardware=torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
                architecture=[256,160,160,86],parameters=sum(p.numel() for p in net.parameters()),best_epoch=best_epoch+1,
                games={p:list(parts.values()).count(p) for p in set(parts.values())},rows=[len(x),len(vx),len(tx)],
                historical_rows=len(ox),validation_loss=history,**metric)
    (target/"fit.json").write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!="validation_loss"},flush=True)

if __name__=="__main__":main()
