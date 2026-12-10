"""Train a style-conditioned neural actor on action-effective frames from full matches."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_actor import export
from league import TEACHERS

DT=np.dtype([("x","<f4",256),("y","u1",4)])
ANGLES=[0,1.5,3.2,5.5,8.5,12,16.5,22,29,38,50,65,85,108,132,156,
        180,-156,-132,-108,-85,-65,-50,-38,-29,-22,-16.5,-12,-8.5,-5.5,-3.2,-1.5]

def network(width):
    return nn.Sequential(nn.Linear(256,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,86))

def datasets(seed,device):
    chunks=[[],[]];stats=[{"games":0,"frames":0},{"games":0,"frames":0}]
    rng=np.random.default_rng(seed)
    for index in sorted((HERE/"data").glob("*/games.csv")):
        teacher=index.parent.name.split("-")[0];style=TEACHERS.index(teacher)
        with index.open() as f:
            for row in csv.DictReader(f):
                valid=int(row["seed"])%10==7
                a=np.fromfile(index.parent/(row["key"]+".dat"),DT)
                # Preserve rare choices, and cap long runs of repetitive neutral commands per episode.
                ordinary=np.flatnonzero(a["y"][:,1]==0)
                n=min(len(ordinary),160)
                ix=np.sort(np.r_[rng.choice(ordinary,n,replace=False),np.flatnonzero(a["y"][:,1]!=0)])
                a=a[ix];x=a["x"].copy();y=a["y"].copy()
                y[(np.abs(x[:,15]-.9)<.01)&(y[:,0]==0)&(y[:,1]==0),1]=4
                x[:,253:256]=0;x[:,253+style]=1
                win=int(row["winner"]);seat=int(row["seat"])
                w=np.full(len(a),1.12 if win==seat else 1 if win<0 else .88,dtype="f")
                chunks[valid].append((x,y,w));stats[valid]["games"]+=1;stats[valid]["frames"]+=len(a)
    def cat(group):
        x,y,w=(np.concatenate(v) for v in zip(*group))
        return torch.tensor(x,device=device),torch.tensor(y,device=device).long(),torch.tensor(w,device=device)
    return cat(chunks[0]),cat(chunks[1]),stats

def mirror_tables(device):
    order=np.arange(256);direction=(-np.arange(16))%16
    order[32:96]=(32+(direction[:,None]*4)+np.arange(4)).ravel()
    for lo in [144,176]:order[lo:lo+16]=lo+direction
    sign=np.ones(256,"f")
    sign[[1,4,6,22,24,28,30,*range(97,120,3),*range(193,211,2),212,214,216,222,243]]=-1
    return torch.tensor(order,device=device),torch.tensor(sign,device=device)

def loss(out,y,weight,balance,smoothing):
    mv,act,aim,flags=y.T
    walk=(flags&1).float()*weight;decision=((flags&2)>0).float()*weight
    def average(vals,mask):return (vals*mask).sum()/mask.sum().clamp_min(1)
    val=average(F.cross_entropy(out[:,:17],mv,reduction="none",label_smoothing=.025),walk)
    val+=1.5*average(F.cross_entropy(out[:,17:22],act,reduction="none",weight=balance),decision)
    for k,lo,size,coef in [(1,22,32,.55),(2,54,16,.42),(3,70,16,.42)]:
        q=out[:,lo:lo+size].log_softmax(1);a=aim.clamp(0,size-1)
        ce=-(smoothing[k][a]*q).sum(1)
        val+=coef*average(ce,(act==k).float()*decision)
    return val

def train(width,base,args):
    (x,y,weight),(vx,vy,vw),stats=base;device=x.device
    torch.manual_seed(args.seed)
    idx,sign=mirror_tables(device)
    # Fit normalization on training games and their reflections; include the pooled style.
    mean=(x.mean(0)+x.mean(0)[idx]*sign)/2
    sq=x.square().mean(0);inv=((sq+sq[idx])/2-mean.square()).clamp_min(.15**2).rsqrt()
    mean[253:]=.25;inv[253:]=2.3
    net=network(width).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.012)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00013)
    count=torch.bincount(y[(y[:,3]&2)>0,1],minlength=5).clamp_min(1)
    balance=(count[0]/count).float().pow(.22).clamp(.85,2.8)
    smoothing={}
    for k,ang,sigma in [(1,ANGLES,3.4),(2,np.arange(16)*22.5,11),(3,np.arange(16)*22.5,10)]:
        ang=np.array(ang);distance=(ang[:,None]-ang[None,:]+180)%360-180
        q=np.exp(-.5*(distance/sigma)**2);smoothing[k]=torch.tensor(q/q.sum(1,keepdims=True),device=device,dtype=x.dtype)
    dst=HERE/"fit"/str(width);dst.mkdir(exist_ok=True,parents=True)
    best=float("inf");epochs=[]
    for epoch in range(1,args.epochs+1):
        net.train()
        for batch in torch.randperm(len(x),device=device).split(1024):
            obs=x[batch].clone();labels=y[batch].clone()
            # Randomize whole examples together so direction labels follow the reflected scene.
            half=len(batch)//2;obs[:half]=obs[:half,idx]*sign
            a=labels[:half];a[:,0]=torch.where(a[:,0]>0,1+(1-a[:,0])%16,0)
            a[:,2]=torch.where(a[:,1]==1,(-a[:,2])%32,(-a[:,2])%16)
            pooled=torch.rand(len(batch),device=device)<.28;obs[pooled,253:]=0
            out=net((obs-mean)*inv)
            obj=loss(out,labels,weight[batch],balance,smoothing)
            opt.zero_grad(set_to_none=True);obj.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
        schedule.step();net.eval()
        with torch.no_grad():
            scores=[]
            for b in torch.arange(len(vx),device=device).split(4096):
                scores.append(float(loss(net((vx[b]-mean)*inv),vy[b],vw[b],balance,smoothing))*len(b))
            val=sum(scores)/len(vx)
        epochs.append(round(val,5))
        if val<best:
            best=val;best_epoch=epoch
            state={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
            np.savez_compressed(dst/"weights.npz",**state,mean=mean.cpu().numpy(),inv=inv.cpu().numpy())
        if epoch==1 or epoch%5==0:print("width",width,"epoch",epoch,"validation",round(val,3),flush=True)
    result={"width":width,"parameters":sum(v.numel() for v in net.parameters()),"train":stats[0],"valid":stats[1],
            "validation_by_epoch":epochs,"best_epoch":best_epoch,"actions":count.tolist(),"device":str(device)}
    (dst/"fit.json").write_text(json.dumps(result,indent=2))
    for style in [-1,0,1,2]:export(dst/"weights.npz",dst/f"style{style}.cpp",style)
    print("saved",width,result["parameters"],best_epoch,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--widths",type=int,nargs="+",default=[192,448])
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--seed",type=int,default=13053);args=p.parse_args()
    torch.set_num_threads(3);torch.set_float32_matmul_precision("high")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data=datasets(args.seed,device);print("loaded",data[-1],device,flush=True)
    for width in args.widths:train(width,data,args)
