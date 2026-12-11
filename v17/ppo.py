"""V15 PPO: real-sparring RL with a strong behavioural-cloning KL anchor.

Rebuilt from the V14 lesson (self-play + weak scripts overfit and drifted) and
the open-source recipes:
- opus-net: 65% of games against REAL high-rating bots, KL=0.3 (decaying) to a
  frozen behavioural-cloning anchor, value warm-up, only the agent's own frames
  are used for the update;
- Hyperion-V5: temperature annealing (0.8 -> 0.4) and a separate privileged
  critic keep the exploration disciplined.
"""
import argparse
import json
import time
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "v17"))
from net import Policy, Critic, AuxHeads  # noqa: E402  (V17 net = V16 wide Z2 trunk)
from vec import Vec, EXT_BOTS  # noqa: E402  (V17 vec with aligned throw decode + seats)

N_EXT = len(EXT_BOTS)


class Brain(nn.Module):
    def __init__(self, policy, mean, inv):
        super().__init__()
        self.policy = policy
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("inv", torch.as_tensor(inv))
        self.critic = Critic()
        self.aux = AuxHeads(policy.width)

    def act(self, x, priv):
        xn = (x - self.mean) * self.inv
        logits, h = self.policy(xn)
        value = self.critic(torch.cat([xn, priv], -1))
        return logits, h, value


def logprob(logits, mask, action, temp=1.0):
    # V17 P0: must use the SAME temperature as sample(); otherwise frozen weights
    # already look clipped (68.8% at T=0.8, 94.8% at T=0.4 in the regression test).
    used = [(0, 17, mask[:, :17], action[:, 0], None),
            (17, 22, mask[:, 17:22], action[:, 1], None),
            (22, 54, None, action[:, 2], 1),
            (54, 70, None, action[:, 2], 2),
            (70, 86, mask[:, 22:38], action[:, 2], 3)]
    lp = torch.zeros_like(logits[:, 0])
    ent = lp.clone()
    for begin, end, legal, pick, kind in used:
        head = logits[:, begin:end] / temp
        if legal is not None:
            head = head.masked_fill(~legal, -1e8)
        l = head.log_softmax(1)
        on = 1 if kind is None else (action[:, 1] == kind)
        lp = lp + l.gather(1, pick.clamp(0, end - begin - 1)[:, None]).squeeze(1) * on
        ent = ent - (l.exp() * l).sum(1) * on
    return lp, ent


def sample(logits, mask, rng, temp):
    def head(a, b, legal=None):
        q = logits[:, a:b] / temp
        if legal is not None:
            q = np.where(legal, q, -1e8)
        q = q - q.max(1, keepdims=True)
        p = np.exp(q)
        p /= p.sum(1, keepdims=True)
        picked = (p.cumsum(1) < rng.random((len(p), 1))).sum(1).clip(0, b - a - 1)
        return picked, np.log(p[np.arange(len(p)), picked].clip(1e-20, 1))
    move, lm = head(0, 17, mask[:, :17])
    act, la = head(17, 22, mask[:, 17:22])
    aim = np.zeros(len(act), "i")
    lp = lm + la
    for k, (a, b) in enumerate(((22, 54), (54, 70), (70, 86)), 1):
        ids, logs = head(a, b, mask[:, 22:] if k == 3 else None)
        sel = act == k
        aim[sel] = ids[sel]
        lp[sel] += logs[sel]
    return np.column_stack((move, act, aim)).astype("i"), lp


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed + 1)
    base = dict(np.load(args.start))
    mean, inv = base["mean"], base["inv"]
    params = {k: v for k, v in base.items() if k not in ("mean", "inv")}

    pol = Policy(args.width).to(device)
    pol.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()}, strict=False)
    brain = Brain(pol, mean, inv).to(device)
    anchor = Brain(Policy(args.width).to(device), mean, inv).to(device)   # frozen BC anchor
    anchor.load_state_dict(brain.state_dict())
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(brain.parameters(), lr=args.lr, eps=1e-5, weight_decay=.004)
    env = Vec(args.envs, 121700)
    n, H = args.envs, args.horizon
    # opponent pool per env (seat 1): 0 = self-play, 100+i = external bot, -1..-6 = script
    n_ext = int(n * args.ext_frac)
    n_script = min(int(n * 0.15), n - n_ext)
    n_self = n - n_ext - n_script
    foes = np.r_[100 + rng.integers(N_EXT, size=n_ext),
                 -1 - rng.integers(6, size=n_script),
                 np.zeros(n_self, "i")]
    rng.shuffle(foes)

    args.out.mkdir(parents=True, exist_ok=True)
    report = []

    for update in range(1, args.updates + 1):
        start = time.monotonic()
        frac = (update - 1) / max(1, args.updates - 1)
        temp = args.temp_start + (args.temp_end - args.temp_start) * frac
        kl_coef = args.kl_bc * (args.kl_decay ** update)
        if args.kl_adaptive and report:
            # Keep the measured KL on a target instead of letting a hand-tuned decay
            # fail open: P1 showed 0.3*0.995^400 = 0.04 un-anchors the policy by
            # update 120 and the blind score collapses after that.
            kl_coef = float(np.clip(report[-1]["kl_coef"] * np.exp(args.kl_rate * (report[-1]["kl_base"] - args.kl_target)),
                                    args.kl_min, args.kl_max))
        is_warm = update <= args.vwarm
        X = np.empty((H, n, 2, 256), "f")
        M = np.empty((H, n, 2, 38), bool)
        P = np.empty((H, n, 2, 64), "f")
        L = np.empty((H, n, 2, 9), "f")
        A = np.empty((H, n, 2, 3), "i")
        LP = np.empty((H, n, 2), "f")
        V = np.zeros_like(LP)
        R = np.zeros_like(LP)
        D = np.empty((H, n), bool)
        AG = np.empty((H, n, 2), bool)   # seat is the trained agent (not external/script)
        wins = 0
        for t in range(H):
            x = env.x.reshape(2 * n, 256)
            mask = env.mask.reshape(2 * n, 38)
            priv = env.priv.reshape(2 * n, 64)
            X[t], M[t], P[t] = env.x, env.mask, env.priv
            AG[t] = np.ones((n, 2), bool)  # seat 0 always agent; seat 1 agent iff foe==0
            AG[t, :, 1] = (foes == 0)
            cmd = np.zeros((2 * n, 3), "i")
            lp = np.zeros(2 * n, "f")
            with torch.no_grad():
                xt = torch.as_tensor(x, device=device)
                pt = torch.as_tensor(priv, device=device)
                logits, _, val = brain.act(xt, pt)
                cmd, lp = sample(logits.cpu().numpy(), mask, rng, temp)
                V[t].ravel()[:] = val.cpu().numpy()
            # V17 P0: cmd rows are ordered env0.seat0, env0.seat1, env1.seat0, ...
            # so seat 1 of env i is row 2*i+1 (the old `n+i` wrote the wrong seat).
            for i in range(n):
                if foes[i] != 0:
                    cmd[2 * i + 1, 0] = foes[i]  # negative -> script, >=100 -> external
            A[t] = cmd.reshape(n, 2, 3)
            LP[t] = lp.reshape(n, 2)
            env.step(A[t])
            L[t] = env.labels
            winner = env.ends[:, 0]
            done = winner != -2
            D[t] = done
            for s in (0, 1):
                result = np.where(winner == s, 1., np.where(winner == 1 - s, -1., 0.))
                R[t, :, s] = (1 - 2 * s) * env.reward + result
            wins += int((winner == 0).sum())

        last = np.zeros((n, 2), "f")
        with torch.no_grad():
            last[:] = brain.act(torch.as_tensor(env.x, device=device),
                                torch.as_tensor(env.priv, device=device))[2].cpu().numpy()
        gae = np.zeros((n, 2), "f")
        adv = np.zeros_like(V)
        for t in reversed(range(H)):
            alive = (~D[t])[:, None]
            delta = R[t] + .997 * alive * last - V[t]
            gae = delta + .997 * .95 * alive * gae
            adv[t] = gae
            last = V[t]

        # flatten, keep only agent frames
        keep = AG.reshape(-1)
        x = torch.tensor(X.reshape(-1, 256)[keep], device=device)
        mask = torch.tensor(M.reshape(-1, 38)[keep], device=device)
        priv = torch.tensor(P.reshape(-1, 64)[keep], device=device)
        a = torch.tensor(A.reshape(-1, 3)[keep], device=device).long()
        old = torch.tensor(LP.reshape(-1)[keep], device=device)
        labels = torch.tensor(L.reshape(-1, 9)[keep], device=device)
        advantage = torch.tensor(adv.reshape(-1)[keep], device=device)
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-5)
        target = torch.tensor((adv + V).reshape(-1)[keep], device=device)

        with torch.no_grad():
            anchor_logits = anchor.policy((x - anchor.mean) * anchor.inv)[0]
        kl = 0.0
        for _ in range(3):
            for ids in torch.randperm(len(x), device=device).split(768):
                logits, h, val = brain.act(x[ids], priv[ids])
                prob, entropy = logprob(logits, mask[ids], a[ids], temp)
                ratio = (prob - old[ids]).clamp(-8, 8).exp()
                policy = -torch.min(ratio * advantage[ids], ratio.clamp(.85, 1.15) * advantage[ids]).mean()
                value = F.smooth_l1_loss(val.flatten(), target[ids])
                pos4, act5, hit4 = brain.aux(h)
                aux = F.smooth_l1_loss(pos4, labels[ids, :2]) + .6 * F.cross_entropy(act5, labels[ids, 2:7].argmax(1))
                # V17 plan: anchor the move head, the action head AND the direction
                # head that actually takes effect. Unconstrained direction heads let
                # the throw/melee/dash angle drift while every other head stays put,
                # which loses games without showing up in the move/act KL.
                kl = sum(F.kl_div(logits[:, lo:hi].log_softmax(1), anchor_logits[ids, lo:hi].softmax(1), reduction="batchmean")
                         for lo, hi in ((0, 17), (17, 22)))
                kl_base = kl
                head = a[ids, 1]
                for kind, lo, hi in ((1, 22, 54), (2, 54, 70), (3, 70, 86)):
                    sel = head == kind
                    if bool(sel.any()):
                        kl = kl + args.kl_dir * F.kl_div(logits[sel, lo:hi].log_softmax(1),
                                                         anchor_logits[ids][sel, lo:hi].softmax(1),
                                                         reduction="batchmean")
                obj = (0 if is_warm else policy + .5 * aux - .003 * entropy.mean() + kl_coef * kl) + .55 * value
                opt.zero_grad(set_to_none=True)
                obj.backward()
                nn.utils.clip_grad_norm_(brain.parameters(), .7)
                opt.step()
        row = dict(update=update, game_steps=n * H * update, wins=int(wins),
                   kl=round(float(kl.detach()), 4), kl_base=round(float(kl_base.detach()), 4),
                   kl_coef=round(kl_coef, 4),
                   temp=round(temp, 2), seconds=round(time.monotonic() - start, 2))
        report.append(row)
        if update == 1 or update % 4 == 0:
            print(row, flush=True)
        if update in args.save or update == args.updates:
            dst = args.out / f"u{update:04d}"
            dst.mkdir(parents=True, exist_ok=True)
            state = {k: v.detach().cpu().numpy() for k, v in brain.policy.state_dict().items()}
            np.savez_compressed(dst / "weights.npz", **state, mean=mean, inv=inv)
        (args.out / "progress.json").write_text(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=Path)
    p.add_argument("--seed", type=int, default=121973)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--lr", type=float, default=.00012)
    p.add_argument("--ext-frac", type=float, default=.65)
    p.add_argument("--kl-bc", type=float, default=.3)
    p.add_argument("--kl-decay", type=float, default=.995)
    p.add_argument("--kl-dir", type=float, default=.5, help="extra weight on the effective direction head")
    p.add_argument("--kl-adaptive", action="store_true", help="hold KL near --kl-target instead of decaying")
    p.add_argument("--kl-target", type=float, default=.06)
    p.add_argument("--kl-rate", type=float, default=.1)
    p.add_argument("--kl-min", type=float, default=.02)
    p.add_argument("--kl-max", type=float, default=4.0)
    p.add_argument("--vwarm", type=int, default=5)
    p.add_argument("--temp-start", type=float, default=.8)
    p.add_argument("--temp-end", type=float, default=.4)
    p.add_argument("--save", nargs="+", type=int, default=[20, 40, 80, 120, 160, 200, 250, 300, 350, 400])
    train(p.parse_args())
