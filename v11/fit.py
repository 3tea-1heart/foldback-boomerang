"""Residual opponent-motion and action prediction, with whole opponent identities held out."""
import hashlib
import json
import os
import re
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "v9/finals/player.cpp"
PROFILES = {"balanced": (.75, .42, 1.), "pressure": (.85, .16, .8), "survive": (.65, .60, 1.25)}

def split(foe):
    code = int.from_bytes(hashlib.sha256(foe.encode()).digest()[:4],"big") % 10
    return "test" if code < 2 else "valid" if code < 4 else "train"

def previous(source, x):
    def array(name):
        body = re.search(r"float "+name+r"\[\]=\{([^}]+)",source).group(1)
        return np.fromstring(body.strip().rstrip(",").replace("f",""),sep=",",dtype=np.float32)
    return np.tanh(x[:,:30]@array("inputWeights").reshape(30,48)+array("hiddenBias")) @ array("outputWeights").reshape(48,8)+array("outputBias")

def sig(z):
    return 1/(1+np.exp(-np.clip(z,-20,20)))

def inputs():
    meta=json.loads((HERE/"matches.json").read_text())
    x=[]; y=[]; partition=[]; events=[]; group=[]
    for file in sorted((HERE/"features").glob("*.bin")):
        a=np.fromfile(file,dtype=np.float32).reshape(-1,63)
        if not len(a): continue
        r=meta[file.stem]
        x.append(a[:,:52]); y.append(a[:,52:])
        partition.extend([split(r["foe"])]*len(a))
        events.extend([(r["score"],r["steps"])]*len(a))
        group.extend([file.stem]*len(a))
    return np.concatenate(x),np.concatenate(y),np.array(partition),np.array(events),np.array(group)

def measure(y, out, old, mix):
    pred=old+mix*out[:,:8]
    error=np.linalg.norm((pred-y[:,:8]).reshape(-1,4,2),axis=2).mean(axis=0)*1000
    action=np.mean((sig(out[:,8:])-y[:,8:])**2,axis=0)
    return dict(mm=error.round(1).tolist(), brier=action.round(4).tolist())

def write_player(source, name, params):
    w,b,v,c=params
    def array(name,z):
        return "static constexpr float "+name+"[]={"+",".join(f"{t:.5f}f" for t in z.flat)+"};\n"
    net="".join(array(n,z) for n,z in zip(("ctxIn","ctxBias","ctxOut","ctxOffset"),(w,b,v,c)))
    mix,floor,risk=PROFILES[name]
    inserted=(HERE/"context.hpp").read_text()+net
    def change(old,new):
        nonlocal source
        if source.count(old)!=1: raise ValueError(old)
        source=source.replace(old,new)
    change("struct Frame {",inserted+"\nstruct Frame {")
    change("bool learned=false;", "bool learned=false;\n    float commitment[3]={.15f,.15f,.15f};")
    change("forecasts[0]={view.x,view.y};", """
        auto ctx=motionContext(o,f);
        float latent[48],out[11];
        std::copy_n(ctxBias,48,latent);
        std::copy_n(ctxOffset,11,out);
        for(int i=0;i<52;++i) for(int j=0;j<48;++j) latent[j]+=ctx[i]*ctxIn[i*48+j];
        for(int j=0;j<48;++j) {
            float activated=std::tanh(latent[j]);
            for(int k=0;k<11;++k) out[k]+=activated*ctxOut[j*11+k];
        }
        for(int k=0;k<8;++k) y[k]+=MOTION_MIX*out[k];
        for(int k=0;k<3;++k) commitment[k]=1.f/(1.f+std::exp(-std::clamp(out[8+k],-20.f,20.f)));
        forecasts[0]={view.x,view.y};
    """.replace("MOTION_MIX",str(mix)))
    change("score-=1200*(risk-fogRisk)",f"score-=1200*({floor}+{risk}*std::sqrt(double(commitment[0])))*(risk-fogRisk)")
    change("if(style!=0 && (!replay", """if(style==0 && learned && step==0 && e.st==S_FREE && g.can_see(them,us)) {
            if(commitment[1]>.43 && gap<1700) kind=A_MELEE;
            else if(commitment[0]>.37 && g.d[them].st==D_HAND && gap<g.cf.range) {
                kind=A_THROW;
                const auto& seen=past[std::max(0,tick-int(g.cf.delay))%64].body;
                aim=xy(seen)+velocity(seen)*(2.+gap/740.)-xy(e);
            } else if(commitment[2]>.53 && e.cd==0 && gap<4000) kind=A_DASH;
        }
        if(style!=0 && (!replay""")
    path=HERE/"models"/name
    path.mkdir(exist_ok=True,parents=True)
    (path/"player.cpp").write_text(source,encoding="utf8",newline="\n")
    np.savez_compressed(path/"weights.npz",w=w,b=b,v=v,c=c)

def main():
    x,y,fold,events,groups=inputs()
    source=BASE.read_text(encoding="utf8")
    old=previous(source,x)
    tr=np.where(fold=="train")[0]; va=np.where(fold=="valid")[0]; te=np.where(fold=="test")[0]
    assert min(len(tr),len(va),len(te))>0
    mean=x[tr].mean(0); span=x[tr].std(0).clip(.18,None)
    z=((x-mean)/span).astype("f")
    prior=y[tr,8:].mean(0).clip(.01,.99)
    history={}
    for name,(mix,_,_) in PROFILES.items():
        rng=np.random.default_rng(11013)
        w=rng.normal(0,.105,(52,48)).astype("f")
        b=np.zeros(48,"f"); v=np.zeros((48,11),"f")
        c=np.r_[np.zeros(8),np.log(prior/(1-prior))].astype("f")
        weight=np.ones(len(z),"f")
        if name!="balanced":
            targeted=(events[:,0]==(1 if name=="pressure" else 0))
            weight+=2.0*(targeted*np.exp(-events[:,1]/150))
        params=[w,b,v,c]; m=[np.zeros_like(a) for a in params]; s=[a.copy() for a in m]
        t=0; best=None; best_loss=float("inf")
        for epoch in range(55):
            for ix in np.array_split(rng.permutation(tr),max(1,len(tr)//256)):
                h=np.tanh(z[ix]@w+b); out=h@v+c
                error=np.column_stack((np.clip(out[:,:8]+old[ix]-y[ix,:8],-.8,.8),
                                       .8*(sig(out[:,8:])-y[ix,8:])))
                error*=weight[ix,None]/len(ix)
                dh=(error@v.T)*(1-h*h)
                grads=(z[ix].T@dh+.001*w,dh.sum(0),h.T@error+.001*v,error.sum(0))
                t+=1
                for p,g,ma,sa in zip(params,grads,m,s):
                    ma*=.9; ma+=.1*g; sa*=.999; sa+=.001*g*g
                    p-=.0018*(ma/(1-.9**t))/(np.sqrt(sa/(1-.999**t))+1e-7)
            there=np.tanh(z[va]@w+b)@v+c
            report=measure(y[va],there,old[va],mix)
            loss=np.mean(report["mm"])/1000+np.mean(report["brier"])
            if loss<best_loss:
                best_loss=loss; best=[a.copy() for a in params]; best_epoch=epoch+1
        w,b,v,c=best
        there=np.tanh(z[te]@w+b)@v+c
        history[name]={"epoch":best_epoch,"test":measure(y[te],there,old[te],mix)}
        write_player(source,name,(w/span[:,None],b-(mean/span)@w,v,c))
    history["previous_test"]=measure(y[te],np.tile(np.r_[np.zeros(8),np.log(prior/(1-prior))],(len(te),1)),old[te],0)
    history["partitions"]={k:dict(matches=len(set(groups[fold==k])),rows=int((fold==k).sum())) for k in ("train","valid","test")}
    (HERE/"fit.json").write_text(json.dumps(history,indent=2))
    print(json.dumps(history),flush=True)

if __name__=="__main__":
    main()
