"""Offline policy improvement from all-action, matched game returns."""
import argparse
import csv
import json
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np

MAPS={"twinlakes":424,"yinyang":344,"stonecircle":256,"skybridge":416,"ruins":220,"icefloes":312}

def load(folder,arms):
    contexts=[]; outcomes=[]; lengths=[]; keys=[]
    for file in sorted(folder.glob("*.csv")):
        groups={}
        for r in csv.DictReader(file.open()):
            key=(r["map"],int(r["seed"]),int(r["seat"]))
            groups.setdefault(key,{})[int(r["option"])]=r
        for (m,seed,seat),rows in groups.items():
            if not all(a in rows for a in arms): continue
            view=[np.fromstring(rows[a]["features"],sep=" ") for a in arms if rows[a]["features"]]
            if not view: continue
            if any(len(f)!=22 for f in view): raise ValueError("Opening vector size")
            # Common opening; execution-time differences can change a cutoff. Averaging
            # equivalent arms prevents associating CPU jitter with a particular choice.
            contexts.append([*(np.mean(view,axis=0)),*[float(m==m0) for m0 in MAPS]])
            outcomes.append([float(rows[a]["score"]) for a in arms])
            lengths.append([int(rows[a]["steps"]) for a in arms])
            keys.append((file.stem,m,seed,seat))
    return np.array(contexts,'f'),np.array(outcomes,'f'),np.array(lengths,'f'),keys

def train(x,y,regularization,rngseed):
    rng=np.random.default_rng(rngseed)
    mean=x.mean(axis=0); sd=x.std(axis=0).clip(.12,None)
    x=(x-mean)/sd
    y=y-y.mean(axis=1,keepdims=True)
    w=rng.normal(0,.12,(x.shape[1],20)).astype('f'); b=np.zeros(20,'f')
    v=rng.normal(0,.018,(20,y.shape[1])).astype('f'); c=np.zeros(y.shape[1],'f')
    params=[w,b,v,c]; mom=[np.zeros_like(z) for z in params]; var=[z.copy() for z in mom]
    step=0
    for _ in range(45):
        order=rng.permutation(len(x))
        for start in range(0,len(x),96):
            idx=order[start:start+96]; f=x[idx]; h=np.tanh(f@w+b)
            e=(h@v+c-y[idx])/len(idx)
            dh=(e@v.T)*(1-h*h)
            grads=[f.T@dh+regularization*w,dh.sum(0),h.T@e+regularization*v,e.sum(0)]
            step+=1
            for j,(par,g) in enumerate(zip(params,grads)):
                mom[j]=.9*mom[j]+.1*g; var[j]=.999*var[j]+.001*g*g
                par-=.002*(mom[j]/(1-.9**step))/(np.sqrt(var[j]/(1-.999**step))+1e-7)
    return mean,sd,*params

def forward(x,params):
    mean,sd,w,b,v,c=params
    return np.tanh(((x-mean)/sd)@w+b)@v+c

def choose(y,d):
    return float(y[np.arange(len(y)),d.argmax(1)].mean())

def map_table(x,y):
    y=y-y.mean(axis=1,keepdims=True)
    return np.vstack([(y[x[:,22+i]>0].sum(axis=0)+24*y.mean(axis=0))/(max(1,(x[:,22+i]>0).sum())+24)
                      for i in range(6)])

def emit(path,arms,table,params,mix):
    source='\nnamespace league_router {\n'
    for name,a in zip(("terrain","mean","scales","W","B","U","C"),(table,*params)):
        source+=f"constexpr float {name}[]={{"+",".join(f"{v:.8f}f" for v in a.ravel())+"};\n"
    source+="constexpr int arm[]={"+",".join(map(str,arms))+"};\n"
    source+='''inline int pick(const std::array<float,22>& seen,int pits) {
    constexpr int types[]={424,344,256,416,220,312};
    int m=0; while(m<6 && types[m]!=pits) ++m;
    if(m==6) return 0;
    float h[20]; std::copy_n(B,20,h);
    for(int i=0;i<28;++i) {
        float x=((i<22?seen[i]:float(i==22+m))-mean[i])/scales[i];
        for(int j=0;j<20;++j) h[j]+=x*W[i*20+j];
    }
    for(float& z:h) z=std::tanh(z);
    float best=-1e30f; int which=0;
    for(int k=0;k<COUNT;++k) {
        float pred=C[k];
        for(int j=0;j<20;++j) pred+=h[j]*U[j*COUNT+k];
        float value=MIX*pred+(1.f-MIX)*terrain[m*COUNT+k];
        if(value>best){best=value;which=k;}
    }
    return arm[which];
}
}
inline int chooseExpert(const std::array<float,22>& seen,int pits){return league_router::pick(seen,pits);}
'''.replace("COUNT",str(len(arms))).replace("MIX",f"{mix:.3f}f")
    path.write_text(source)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--arms",nargs="+",type=int,default=list(range(8)))
    args=p.parse_args()
    x,wins,ticks,keys=load(args.data,args.arms)
    if len(x)<32: raise ValueError("Not enough completed matched fixtures")
    hold=np.array([s%4==0 for _,_,s,_ in keys])
    design=[]
    for k,arm in enumerate(args.arms):
        design.append((float(wins[hold,k].mean()),"fixed-"+str(arm),0.))
    for style in ("result","earlywin","survive"):
        sign=wins*2-1
        shaped=wins.copy()
        if style=="earlywin": shaped+=.14*np.exp(-ticks/120)*(sign>0)
        if style=="survive": shaped-=.14*np.exp(-ticks/120)*(sign<0)
        tab=map_table(x[~hold],shaped[~hold])
        params=train(x[~hold],shaped[~hold],.015,101)
        nn=forward(x[hold],params); prior=x[hold,22:]@tab
        for blend in (0.,.35,.7,1.):
            score=choose(wins[hold],blend*nn+(1-blend)*prior)
            design.append((score,style,blend))
    # Prefer a simpler map policy for an exact tie.
    score,style,blend=max(design,key=lambda d:(d[0],d[1].startswith("fixed"),-d[2],d[1]=="result"))
    target=wins.copy()
    if style=="earlywin": target+=.14*np.exp(-ticks/120)*(wins==1)
    if style=="survive": target-=.14*np.exp(-ticks/120)*(wins==0)
    args.out.mkdir(exist_ok=True,parents=True)
    table=map_table(x,target); params=train(x,target,.015,101)
    if style.startswith("fixed"):
        table[:]=0
        table[:,args.arms.index(int(style.split("-")[1]))]=1
    emit(args.out/"router.inc",args.arms,table,params,blend)
    report=dict(fixtures=len(x),paired_outcomes=wins.size,opponents=sorted({k[0] for k in keys}),
                selection_fixtures=int(hold.sum()),validation_score=score,anchor=float(wins[hold,0].mean()),
                style=style,neural_mix=blend,arms=args.arms,variants=design)
    (args.out/"fit.json").write_text(json.dumps(report,indent=2)); print({k:v for k,v in report.items() if k!="variants"})
if __name__=="__main__": main()
