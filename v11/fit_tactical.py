"""Train state-conditioned action advantages against alternate actions in the same game state."""
import json
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
STYLES={"balanced":(1.,1.,1500), "pressure":(1.35,.9,1800), "survive":(.9,1.45,2000)}

def main():
    meta=json.loads((HERE/"counter-manifest.json").read_text())
    blocks=[]; partitions=[]
    for mid,r in sorted(meta.items()):
        a=np.fromfile(HERE/"counter-data"/(mid+".bin"),"f").reshape(-1,98)
        if len(a): blocks.append(a); partitions.extend([r["split"]]*len(a))
    a=np.concatenate(blocks); fold=np.array(partitions)
    x=a[:,:52]; win=a[:,52:75]; loss=a[:,75:]
    mask=win>=0; tr=fold=="train"; va=fold=="valid"
    # Nonzero conditional differences carry most of the signal. Keep ordinary safe states too.
    def centered(values):
        avg=(values*mask).sum(1,keepdims=True)/mask.sum(1,keepdims=True)
        return ((values-avg)*mask).astype("f")
    gain=centered(win); risk=centered(loss)
    informative=(abs(gain).max(1)+abs(risk).max(1))>.05
    mean=x[tr].mean(0); sd=x[tr].std(0).clip(.2,None)
    z=((x-mean)/sd).astype("f")
    metrics={"games":len(meta),"rows":len(a),"informative":int(informative.sum()),
             "trials":int(mask.sum()),"league_games":sum(r["source"]=="league" for r in meta.values())}
    for name,(g,l,scale) in STYLES.items():
        rng=np.random.default_rng(11832)
        y=g*gain-l*risk
        w=rng.normal(0,.12,(52,32)).astype("f"); b=np.zeros(32,"f")
        v=np.zeros((32,23),"f"); c=np.zeros(23,"f")
        params=[w,b,v,c]; moms=[np.zeros_like(p) for p in params]; vari=[p.copy() for p in moms]
        step=0; bestloss=np.inf
        for epoch in range(45):
            ix=np.concatenate((np.where(tr & informative)[0],rng.choice(np.where(tr & ~informative)[0],
                                    size=int((tr & informative).sum())*2,replace=True)))
            for ids in np.array_split(rng.permutation(ix),max(1,len(ix)//128)):
                h=np.tanh(z[ids]@w+b); pred=h@v+c
                err=np.clip(pred-y[ids],-.8,.8)*mask[ids]/len(ids)
                dh=(err@v.T)*(1-h*h)
                grads=(z[ids].T@dh+.003*w,dh.sum(0),h.T@err+.003*v,err.sum(0))
                step+=1
                for p,grad,m,s in zip(params,grads,moms,vari):
                    m*=.9; m+=.1*grad; s*=.999; s+=.001*grad*grad
                    p-=.0015*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1e-7)
            pv=np.tanh(z[va]@w+b)@v+c
            e=((pv-y[va])**2*mask[va]).sum(1)/mask[va].sum(1)
            val=np.mean(e*(1+4*informative[va]))
            if val<bestloss:
                bestloss=val; best=[p.copy() for p in params]; best_epoch=epoch+1
        w,b,v,c=best
        te=fold=="test"; pred=np.tanh(z[te]@w+b)@v+c
        chosen=np.where(mask[te],pred,-1e9).argmax(axis=1)
        advantage=y[te][np.arange(len(chosen)),chosen]
        metrics[name]=dict(epoch=best_epoch, test_rows=len(chosen), mean_advantage=float(advantage.mean()))
        w,b=w/sd[:,None],b-(mean/sd)@w
        def table(key,data):
            return "static constexpr float "+key+"[]={"+",".join(f"{n:.4f}f" for n in data.flat)+"};\n"
        tables="".join(table(k,d) for k,d in zip(("cfW","cfB","cfV","cfC"),(w,b,v,c)))
        src=(HERE/"models"/name/"player.cpp").read_text(encoding="utf8")
        physics=(HERE/"tactical.hpp").read_text()
        src=src.replace("struct Frame {",physics+"\n"+tables+"\nstruct Frame {",1)
        src=src.replace("bool learned=false;","bool learned=false;\n    float actionPrior[23]{};",1)
        src=src.replace("auto ctx=motionContext(o,f);","""auto ctx=motionContext(o,f);
        float qh[32];
        std::copy_n(cfB,32,qh); std::copy_n(cfC,23,actionPrior);
        for(int i=0;i<52;++i) for(int j=0;j<32;++j) qh[j]+=ctx[i]*cfW[i*32+j];
        for(int j=0;j<32;++j) {
            float s=std::tanh(qh[j]);
            for(int k=0;k<23;++k) actionPrior[k]+=s*cfV[j*23+k];
        }""",1)
        src=src.replace("val+=prior;",f"""if(learned && ready) {{
                int id=tactical::nearest(command(c.walk,c.type,c.aim),o);
                val+={scale}.*std::clamp(double(actionPrior[id]),-.55,.55);
            }}
            val+=prior;""",1)
        assert "tactical::nearest(command" in src and len(src)<262144
        out=HERE/"second"/name; out.mkdir(parents=True,exist_ok=True)
        (out/"player.cpp").write_text(src,encoding="utf8",newline="\n")
        np.savez_compressed(out/"weights.npz",w=w,b=b,v=v,c=c)
    (HERE/"tactical-fit.json").write_text(json.dumps(metrics,indent=2))
    print(metrics,flush=True)

if __name__=="__main__": main()
