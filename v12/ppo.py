"""On-policy PPO in the official referee with three peers, frozen opponents and fast scripts."""
import argparse
import json
import os
import time
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from vec import Vec
STYLES=("balanced","pressure","survive")

class Brain(nn.Module):
    def __init__(self,weights):
        super().__init__()
        width=weights["0.weight"].shape[0]
        self.policy=nn.Sequential(nn.Linear(256,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,86))
        self.policy.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
        self.critic=nn.Sequential(nn.Linear(256,96),nn.Tanh(),nn.Linear(96,1))
        nn.init.zeros_(self.critic[-1].weight);nn.init.zeros_(self.critic[-1].bias)

def logprob(logits,mask,action):
    # Joint probability includes the aim head only when that action uses it.
    used=[(0,17,mask[:,:17],action[:,0],None),(17,22,mask[:,17:22],action[:,1],None),
          (22,54,None,action[:,2],1),(54,70,None,action[:,2],2),(70,86,mask[:,22:38],action[:,2],3)]
    lp=torch.zeros_like(logits[:,0]);ent=lp.clone()
    for begin,end,legal,pick,kind in used:
        head=logits[:,begin:end]
        if legal is not None:head=head.masked_fill(~legal,-1e8)
        l=head.log_softmax(1)
        on=1 if kind is None else (action[:,1]==kind)
        lp=lp+l.gather(1,pick.clamp(0,end-begin-1)[:,None]).squeeze(1)*on
        ent=ent-(l.exp()*l).sum(1)*on
    return lp,ent

def sample(logits,mask,rng):
    def head(a,b,legal=None):
        q=logits[:,a:b]
        if legal is not None:q=np.where(legal,q,-1e8)
        q=q-q.max(1,keepdims=True)
        p=np.exp(q);p/=p.sum(1,keepdims=True)
        picked=(p.cumsum(1)<rng.random((len(p),1))).sum(1).clip(0,b-a-1)
        return picked,np.log(p[np.arange(len(p)),picked].clip(1e-20,1))
    move,lm=head(0,17,mask[:,:17]);act,la=head(17,22,mask[:,17:22])
    aim=np.zeros(len(act),"i");lp=lm+la
    for k,(a,b) in enumerate(((22,54),(54,70),(70,86)),1):
        ids,logs=head(a,b,mask[:,22:] if k==3 else None)
        sel=act==k;aim[sel]=ids[sel];lp[sel]+=logs[sel]
    return np.column_stack((move,act,aim)).astype("i"),lp

def train(args):
    torch.manual_seed(121973);torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng=np.random.default_rng(12316)
    weights=dict(np.load(args.start))
    peers=[Brain(weights).to(device) for _ in STYLES]
    frozen=[Brain(weights).to(device) for _ in range(4)]
    optim=[torch.optim.AdamW(b.parameters(),lr=args.lr,eps=1e-5,weight_decay=.004) for b in peers]
    env=Vec(args.envs,121700);n=args.envs;H=args.horizon
    assignments=np.zeros((n,2),"i")
    # Seat orientation and branch identity are sampled at the episode boundary.
    def choose(indices):
        size=len(indices)
        if not size:return
        live=rng.integers(3,size=size)
        foe=rng.choice(np.array([-1,-2,-3,0,1,2,3,4,5,6]),size=size,p=[.13,.12,.10,.10,.10,.10,.11,.08,.08,.08])
        side=rng.integers(2,size=size)
        assignments[indices,side]=live;assignments[indices,1-side]=foe
    choose(np.arange(n))
    args.out.mkdir(parents=True,exist_ok=True)
    def save(index):
        for style,b in zip(STYLES,peers):
            dst=args.out/f"u{index:04d}"/style;dst.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dst/"weights.npz",**{k:v.detach().cpu().numpy() for k,v in b.policy.state_dict().items()})
    report=[]
    for update in range(1,args.updates+1):
        start=time.monotonic()
        X=np.empty((H,n,2,256),"f");M=np.empty((H,n,2,38),bool)
        A=np.empty((H,n,2,3),"i");L=np.empty((H,n,2),"f");V=np.zeros_like(L);R=np.zeros_like(L)
        D=np.empty((H,n),bool);I=np.empty((H,n,2),"i");wins=np.zeros((3,3),int)
        for t in range(H):
            x=env.x.reshape(2*n,256);mask=env.mask.reshape(2*n,38)
            X[t]=env.x;M[t]=env.mask;I[t]=assignments
            cmd=np.zeros((2*n,3),"i");lp=np.zeros(2*n,"f")
            roles=assignments.ravel()
            with torch.no_grad():
                for k,b in enumerate(peers+frozen):
                    ix=np.where(roles==k)[0]
                    if not len(ix):continue
                    xt=torch.as_tensor(x[ix],device=device)
                    logits=b.policy(xt).cpu().numpy()
                    cmd[ix],lp[ix]=sample(logits,mask[ix],rng)
                    if k<3:V[t].ravel()[ix]=b.critic(xt).squeeze(1).cpu().numpy()
            cmd[roles<0,0]=roles[roles<0];A[t]=cmd.reshape(n,2,3);L[t]=lp.reshape(n,2)
            env.step(A[t])
            winner=env.ends[:,0];done=winner!=-2;D[t]=done
            for s in (0,1):
                result=np.where(winner==s,1.,np.where(winner==1-s,-1.,0.))
                bonus=.18*np.exp(-env.ends[:,1]/140)
                role=assignments[:,s]
                result+=np.where((role==1)&(result>0),bonus,0)-np.where((role==2)&(result<0),bonus,0)
                R[t,:,s]=(1-2*s)*env.reward+result
                for k in range(3):
                    ours=done&(role==k)
                    wins[k]+=[np.count_nonzero(ours&(winner==s)),np.count_nonzero(ours&(winner==-1)),np.count_nonzero(ours&(winner==1-s))]
            choose(np.where(done)[0])
        last=np.zeros((n,2),"f")
        with torch.no_grad():
            for k,b in enumerate(peers):
                ix=assignments==k
                if ix.any():last[ix]=b.critic(torch.tensor(env.x[ix],device=device)).flatten().cpu().numpy()
        gae=np.zeros((n,2),"f");adv=np.zeros_like(V)
        for t in reversed(range(H)):
            alive=(~D[t])[:,None]
            delta=R[t]+.997*alive*last-V[t];gae=delta+.997*.965*alive*gae
            adv[t]=gae;last=V[t]
        metrics=[]
        for k,b in enumerate(peers):
            ix=I==k;target=torch.tensor((adv+V)[ix],device=device)
            x=torch.tensor(X[ix],device=device);mask=torch.tensor(M[ix],device=device)
            a=torch.tensor(A[ix],device=device).long();old=torch.tensor(L[ix],device=device)
            advantage=torch.tensor(adv[ix],device=device);advantage=(advantage-advantage.mean())/(advantage.std()+1e-5)
            with torch.no_grad():anchor=frozen[0].policy(x)
            kl=0
            for _ in range(3):
                for ids in torch.randperm(len(x),device=device).split(768):
                    logits=b.policy(x[ids]);prob,entropy=logprob(logits,mask[ids],a[ids])
                    logratio=prob-old[ids];ratio=logratio.clamp(-8,8).exp()
                    policy=-torch.min(ratio*advantage[ids],ratio.clamp(.84,1.16)*advantage[ids]).mean()
                    value=F.smooth_l1_loss(b.critic(x[ids]).flatten(),target[ids])
                    # Keep movement and action logits near the DAgger anchor without suppressing rare aims.
                    kl=sum(F.kl_div(logits[:,lo:hi].log_softmax(1),anchor[ids,lo:hi].softmax(1),reduction="batchmean")
                           for lo,hi in ((0,17),(17,22)))
                    obj=policy+.55*value-.008*entropy.mean()+.025*kl
                    optim[k].zero_grad(set_to_none=True);obj.backward();nn.utils.clip_grad_norm_(b.parameters(),.7);optim[k].step()
            metrics.append(round(float(kl.detach()),4))
        if update%20==0:
            for k,b in enumerate(peers):frozen[1+k].load_state_dict(b.state_dict())
        row=dict(update=update,game_steps=n*H*update,wins=wins.tolist(),anchor_kl=metrics,seconds=round(time.monotonic()-start,2))
        report.append(row)
        if update==1 or update%4==0:print(row,flush=True)
        if update in args.save or update==args.updates:save(update)
        (args.out/"progress.json").write_text(json.dumps(report))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("start",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--envs",type=int,default=192);p.add_argument("--horizon",type=int,default=48)
    p.add_argument("--updates",type=int,default=100);p.add_argument("--lr",type=float,default=.00012)
    p.add_argument("--save",nargs="+",type=int,default=[8,24,50,75,100]);train(p.parse_args())
