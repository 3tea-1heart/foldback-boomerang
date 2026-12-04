"""Fit three small value networks from referee results and export readable C++."""
import argparse
import csv
import json
import os
import re
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
BRANCHES={"league":(24,85,909), "tactics":(32,24,193), "endgame":(32,160,531)}
STYLES={"earlywin":(32,0,912), "survive":(32,0,193), "result":(32,0,535)}

def dataset(folders, decay, tactical, style):
    groups=[[],[]]
    games=[0,0]
    for folder in folders:
        for csvfile in sorted(folder.glob("*.csv")):
            for r in csv.DictReader(csvfile.open()):
                seed=int(r["seed"])
                part=int(seed%10==0)
                data=folder/f"{csvfile.stem}-{r['map']}-{seed}-{r['seat']}.bin"
                x=np.fromfile(data,np.float32).reshape(-1,44)
                n=len(x)//2
                time=np.repeat(np.arange(n)*4,2)
                outcome=(2*float(r["score"])-1)*np.tile([1.,-1.],n)
                if style in STYLES:
                    bonus=.65*np.exp(-int(r["steps"])/120.)
                    target=outcome.copy()
                    if style=="earlywin": target+=bonus*(outcome>0)
                    if style=="survive": target-=bonus*(outcome<0)
                    if style!="result": target/=1.65
                else:
                    target=outcome*np.exp(-(int(r["steps"])-time)/decay)
                weight=np.full(len(x),1/np.sqrt(n))
                if tactical: weight*=1+1.8*(x[:,0]<.34)+.8*((x[:,13]+x[:,34])>0)
                groups[part].append((x,target,weight))
                games[part]+=1
    def merge(group):
        x,y,w=(np.concatenate(v).astype("f") for v in zip(*group))
        assert x.shape[1]==44 and np.isfinite(x).all() and np.isfinite(y).all()
        return x,y,w/w.mean()
    return *map(merge,groups),games

def forward(x,p):
    w,b,u,c=p
    h=np.maximum(0,x@w+b)
    return h,np.tanh(h@u+c)

def fit(data,name,out,parent=None):
    width,decay,seed=(BRANCHES|STYLES)[name]
    (x,y,w),(vx,vy,vw),games=dataset(data,decay,name=="tactics",name)
    rng=np.random.default_rng(seed)
    p=[rng.normal(0,.15,(44,width)).astype("f"),np.zeros(width,"f"),
       rng.normal(0,.05,width).astype("f"),np.zeros(1,"f")]
    if parent:
        arrays=re.findall(r"\[\]=\{([^}]+)\};",parent.read_text())
        assert len(arrays)==len(p)
        for parameter,values in zip(p,arrays):
            parameter[:]=np.fromstring(values.replace('f',''),sep=',',dtype='f').reshape(parameter.shape)
    m=[np.zeros_like(v) for v in p]; s=[np.zeros_like(v) for v in p]
    best=np.inf; step=0
    for epoch in range(32):
        order=rng.permutation(len(x))
        for i in range(0,len(x),512):
            ix=order[i:i+512]
            h,pred=forward(x[ix],p)
            grad=(pred-y[ix])*(1-pred*pred)*w[ix]/len(ix)
            dh=(grad[:,None]*p[2])*(h>0)
            grads=[x[ix].T@dh,dh.sum(0),h.T@grad,grad.sum()]
            step+=1
            for j,g in enumerate(grads):
                m[j]=.9*m[j]+.1*g; s[j]=.999*s[j]+.001*g*g
                p[j]-=.0012*(m[j]/(1-.9**step))/(np.sqrt(s[j]/(1-.999**step))+1e-7)
        loss=float(np.mean(vw*(forward(vx,p)[1]-vy)**2))
        if loss<best:
            best=loss; saved=[v.copy() for v in p]; best_epoch=epoch+1
    metrics=dict(branch=name,train_games=games[0],validation_games=games[1],train_rows=len(x),
                 validation_rows=len(vx),validation_mse=best,zero_mse=float(np.mean(vw*vy**2)),
                 selected_epoch=best_epoch,decay_ticks=decay,width=width)
    print(metrics,flush=True)
    (out/(name+".json")).write_text(json.dumps(metrics,indent=2))
    names=["W","bias","U","base"]
    source="namespace "+name+" {\n"
    for label,array in zip(names,saved):
        values=",".join(f"{float(v):.8f}f" for v in array.ravel())
        source+="static constexpr float "+label+"[]={"+values+"};\n"
    source+=f"""inline float value(const leaf::Row& row) {{
    float h[{width}];
    std::copy_n(bias,{width},h);
    for(int i=0;i<44;++i) for(int j=0;j<{width};++j) h[j]+=row[i]*W[i*{width}+j];
    float score=base[0];
    for(int j=0;j<{width};++j) score+=std::max(0.f,h[j])*U[j];
    return std::tanh(score);
}}
}}
"""
    (out/(name+".inc")).write_text(source)

def build(out,base,name,scale,styles=BRANCHES):
    selected=list(styles) if name=="ensemble" else [name]
    body=base.read_text(encoding="utf-8-sig")
    insertion=(HERE/"leaf.hpp").read_text()+''.join((out/(s+".inc")).read_text() for s in selected)
    expr="+".join(s+"::value(row)" for s in selected)
    insertion+=f"inline float leafValue(const dart::Game& g,int seat) {{auto row=leaf::describe(g,seat); return ({expr})/{len(selected)}.f;}}\n"
    # All definitions live inside foldback so same-source mirror duels stay isolated.
    body=body.replace("namespace foldback {","namespace foldback {\n"+insertion,1)
    old="score+=position(g)-initial-260*scrape;"
    assert body.count(old)==1
    body=body.replace(old,old+f"\n        if(style==0 && sight>=0 && tick-sight<15) score+={scale}.*(leafValue(g,us)-rootValue);")
    old="    double trial(const Game& base,"
    body=body.replace(old,"    float rootValue=0;\n"+old)
    body=body.replace("        predictUnseenThrows(o,now);","        rootValue=leafValue(now,us);\n        predictUnseenThrows(o,now);")
    (out/f"{name}-{scale}.cpp").write_text(body,encoding="utf8",newline="\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path,default=HERE.parent/"v8/v7_combo.cpp")
    p.add_argument("--scale",type=int,default=1600)
    p.add_argument("--build-only",action="store_true")
    p.add_argument("--parent",type=Path,help="Common 32-wide parent for three reward styles")
    args=p.parse_args(); args.out.mkdir(exist_ok=True,parents=True)
    styles=STYLES if args.parent else BRANCHES
    for name in styles:
        if not args.build_only: fit(args.data,name,args.out,args.parent)
        build(args.out,args.base,name,args.scale,styles)
    build(args.out,args.base,"ensemble",args.scale,styles)
