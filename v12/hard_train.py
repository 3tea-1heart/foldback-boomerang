"""Perform clipped policy updates on full episodes from the actual sparring processes."""
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ppo import Brain,logprob
DT=np.dtype([("x","<f4",256),("mask","u1",38),("a","u1",3),("old","<f4")])
def main():
    torch.manual_seed(12591);torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    root=HERE/"hard";model=opt=anchor=None
    for u in range(1,13):
        folder=root/f"r{u:02d}"
        while not (folder/"collected.json").exists():time.sleep(2)
        cfg=json.loads((folder/"collected.json").read_text())
        weights=dict(np.load(HERE/cfg["weights"]))
        if model is None:
            model=Brain(weights).to(device);anchor=Brain(weights).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.000075,eps=1e-5,weight_decay=.004)
        blocks=[];returns=[];lens=[]
        for f in sorted((folder/"episodes").glob("*.csv")):
            with f.open() as stream:
                for r in csv.DictReader(stream):
                    a=np.fromfile(f.parent/(r["key"]+".roll"),DT)
                    assert len(a)==int(r["steps"])
                    payout=2*float(r["score"])-1.-.1*(r["self_cause"]=="3")
                    blocks.append(a);lens.append(len(a));returns.extend(payout*.996**np.arange(len(a)-1,-1,-1))
        rows=np.concatenate(blocks)
        x=torch.tensor(rows["x"].copy(),device=device);m=torch.tensor(rows["mask"].copy(),device=device).bool()
        a=torch.tensor(rows["a"].copy(),device=device).long();old=torch.tensor(rows["old"].copy(),device=device)
        ret=torch.tensor(returns,dtype=torch.float32,device=device)
        with torch.no_grad():
            prev=torch.cat([model.critic(v).flatten() for v in x.split(2048)])
            ref=torch.cat([anchor.policy(v)[:,:22] for v in x.split(2048)])
            lp=torch.cat([logprob(model.policy(z),mm,aa)[0] for z,mm,aa in zip(x.split(2048),m.split(2048),a.split(2048))])
            parity=float((lp-old).abs().max())
            if parity>.003:raise ValueError(("rollout action log-prob mismatch",parity))
            adv=ret-prev;adv=(adv-adv.mean())/(adv.std()+1e-5)
        for epoch in range(3):
            for j in torch.randperm(len(x),device=device).split(768):
                logits=model.policy(x[j]);lp,ent=logprob(logits,m[j],a[j])
                ratio=(lp-old[j]).clamp(-8,8).exp()
                objective=-torch.minimum(ratio*adv[j],ratio.clamp(.85,1.15)*adv[j]).mean()
                critic=F.smooth_l1_loss(model.critic(x[j]).flatten(),ret[j])
                kl=sum(F.kl_div(logits[:,lo:hi].log_softmax(1),ref[j,lo:hi].softmax(1),reduction="batchmean")
                       for lo,hi in ((0,17),(17,22)))
                loss=objective+.5*critic+.025*kl-.01*ent.mean()
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.7);opt.step()
        with (folder/"weights.part").open("wb") as f:
            np.savez_compressed(f,**{k:v.detach().cpu().numpy() for k,v in model.policy.state_dict().items()})
        (folder/"weights.part").replace(folder/"weights.npz")
        report=dict(round=u,games=len(lens),frames=len(x),stochastic_points=cfg["points"],max_logprob_error=parity)
        (folder/"update.json").write_text(json.dumps(report));print(report,flush=True)
if __name__=="__main__":main()
