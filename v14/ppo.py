"""V14 PPO: on-policy RL over the official referee with the Z2 mirror policy.

Upgrades the V12 loop with (1) the Z2 symmetric trunk + privileged 320-dim
critic, (2) three sibling branches with distinct reward shaping, (3) PFSP
historical snapshots and script partners for opponent diversity, and (4) a
frozen SFT anchor that keeps movement/action logits from drifting into
high-frequency degenerate play. Aux heads (opponent position/action) force the
trunk to model the delayed opponent.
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
sys.path.insert(0, str(HERE))
from net import Policy, Critic, AuxHeads  # noqa: E402
from vec import Vec  # noqa: E402

STYLES = ("balanced", "earlywin", "latepen")


class Brain(nn.Module):
    """Policy (Z2) + privileged critic + aux heads. Only the policy is deployed."""

    def __init__(self, policy, mean, inv):
        super().__init__()
        self.policy = policy
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("inv", torch.as_tensor(inv))
        self.critic = Critic()          # 320 -> 1
        self.aux = AuxHeads(policy.width)  # pos4 / act5 / hit4

    def act(self, x, priv):
        xn = (x - self.mean) * self.inv
        logits, h = self.policy(xn)
        value = self.critic(torch.cat([xn, priv], -1))
        return logits, h, value


def logprob(logits, mask, action):
    used = [(0, 17, mask[:, :17], action[:, 0], None),
            (17, 22, mask[:, 17:22], action[:, 1], None),
            (22, 54, None, action[:, 2], 1),
            (54, 70, None, action[:, 2], 2),
            (70, 86, mask[:, 22:38], action[:, 2], 3)]
    lp = torch.zeros_like(logits[:, 0])
    ent = lp.clone()
    for begin, end, legal, pick, kind in used:
        head = logits[:, begin:end]
        if legal is not None:
            head = head.masked_fill(~legal, -1e8)
        l = head.log_softmax(1)
        on = 1 if kind is None else (action[:, 1] == kind)
        lp = lp + l.gather(1, pick.clamp(0, end - begin - 1)[:, None]).squeeze(1) * on
        ent = ent - (l.exp() * l).sum(1) * on
    return lp, ent


def sample(logits, mask, rng):
    def head(a, b, legal=None):
        q = logits[:, a:b]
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
    torch.manual_seed(121973)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(12316)
    base = dict(np.load(args.start))
    mean, inv = base["mean"], base["inv"]
    params = {k: v for k, v in base.items() if k not in ("mean", "inv")}

    def make_brain():
        pol = Policy(args.width).to(device)
        pol.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()}, strict=False)
        return Brain(pol, mean, inv).to(device)

    peers = [make_brain() for _ in STYLES]           # trained branches
    sft_anchor = make_brain()                         # frozen SFT anchor (weak secondary KL)
    sft_anchor.eval()
    for p in sft_anchor.parameters():
        p.requires_grad_(False)
    ema = make_brain()                                # R-NaD EMA KL reference (primary)
    ema.load_state_dict(sft_anchor.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    pfsp = []                                        # history snapshots (state_dicts)

    optim = [torch.optim.AdamW(b.parameters(), lr=args.lr, eps=1e-5, weight_decay=.004) for b in peers]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim[0], args.updates, eta_min=3e-5)
    env = Vec(args.envs, 121700)
    n, H = args.envs, args.horizon
    assignments = np.zeros((n, 2), "i")

    # Opponent pool: 3 branches (0-2), PFSP (3), SFT anchor (4), scripts (-1..-6).
    n_frozen = 2  # sft_anchor + latest pfsp (filled as they appear)
    frozen = [sft_anchor] + [make_brain() for _ in range(1)]
    for b in frozen:
        b.eval()
        for p in b.parameters():
            p.requires_grad_(False)

    def choose(indices):
        size = len(indices)
        if not size:
            return
        live = rng.integers(3, size=size)
        foe = rng.choice(np.array([-1, -2, -3, -4, -5, -6, 0, 1, 2, 3, 4]),
                         size=size, p=[.09, .08, .07, .05, .04, .03, .20, .12, .12, .10, .10])
        side = rng.integers(2, size=size)
        assignments[indices, side] = live
        assignments[indices, 1 - side] = foe

    choose(np.arange(n))
    args.out.mkdir(parents=True, exist_ok=True)
    report = []

    for update in range(1, args.updates + 1):
        start = time.monotonic()
        X = np.empty((H, n, 2, 256), "f")
        M = np.empty((H, n, 2, 38), bool)
        P = np.empty((H, n, 2, 64), "f")
        L = np.empty((H, n, 2, 9), "f")
        A = np.empty((H, n, 2, 3), "i")
        LP = np.empty((H, n, 2), "f")
        V = np.zeros_like(LP)
        R = np.zeros_like(LP)
        D = np.empty((H, n), bool)
        I = np.empty((H, n, 2), "i")
        wins = np.zeros((3, 3), int)

        for t in range(H):
            x = env.x.reshape(2 * n, 256)
            mask = env.mask.reshape(2 * n, 38)
            priv = env.priv.reshape(2 * n, 64)
            X[t], M[t], P[t] = env.x, env.mask, env.priv
            I[t] = assignments
            cmd = np.zeros((2 * n, 3), "i")
            lp = np.zeros(2 * n, "f")
            roles = assignments.ravel()
            with torch.no_grad():
                for k, b in enumerate(peers + frozen):
                    ix = np.where(roles == k)[0]
                    if not len(ix):
                        continue
                    xt = torch.as_tensor(x[ix], device=device)
                    pt = torch.as_tensor(priv[ix], device=device)
                    logits, _, val = b.act(xt, pt)
                    cmd[ix], lp[ix] = sample(logits.cpu().numpy(), mask[ix], rng)
                    if k < 3:
                        V[t].ravel()[ix] = val.cpu().numpy()
            cmd[roles < 0, 0] = roles[roles < 0]
            A[t] = cmd.reshape(n, 2, 3)
            LP[t] = lp.reshape(n, 2)
            env.step(A[t])
            # Labels are written by vec_step BEFORE the step advances, so after
            # this call they hold the zero-delay truth of the tick we just decided
            # for, correctly paired with the delayed observation X[t].
            L[t] = env.labels
            winner = env.ends[:, 0]
            done = winner != -2
            D[t] = done
            for s in (0, 1):
                result = np.where(winner == s, 1., np.where(winner == 1 - s, -1., 0.))
                bonus = .18 * np.exp(-env.ends[:, 1] / 140)
                role = assignments[:, s]
                # branch 1 (earlywin) rewards early wins; branch 2 (latepen) forgives early losses
                result += np.where((role == 1) & (result > 0), bonus, 0)
                result -= np.where((role == 2) & (result < 0), bonus, 0)
                R[t, :, s] = (1 - 2 * s) * env.reward + result
                for k in range(3):
                    ours = done & (role == k)
                    wins[k] += [np.count_nonzero(ours & (winner == s)),
                                np.count_nonzero(ours & (winner == -1)),
                                np.count_nonzero(ours & (winner == 1 - s))]
            choose(np.where(done)[0])

        last = np.zeros((n, 2), "f")
        with torch.no_grad():
            for k, b in enumerate(peers):
                ix = assignments == k
                if ix.any():
                    last[ix] = b.act(torch.tensor(env.x[ix], device=device),
                                     torch.tensor(env.priv[ix], device=device))[2].flatten().cpu().numpy()
        gae = np.zeros((n, 2), "f")
        adv = np.zeros_like(V)
        for t in reversed(range(H)):
            alive = (~D[t])[:, None]
            delta = R[t] + .997 * alive * last - V[t]
            gae = delta + .997 * .965 * alive * gae
            adv[t] = gae
            last = V[t]

        metrics = []
        for k, b in enumerate(peers):
            ix = I == k
            target = torch.tensor((adv + V)[ix], device=device)
            x = torch.tensor(X[ix], device=device)
            mask = torch.tensor(M[ix], device=device)
            priv = torch.tensor(P[ix], device=device)
            a = torch.tensor(A[ix], device=device).long()
            old = torch.tensor(LP[ix], device=device)
            labels = torch.tensor(L[ix], device=device)
            advantage = torch.tensor(adv[ix], device=device)
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-5)
            with torch.no_grad():
                xn = (x - b.mean) * b.inv
                anchor = ema.policy(xn)[0]           # EMA KL reference
                sft_logits = sft_anchor.policy(xn)[0]
            kl = 0.0
            kl_sft = 0.0
            for _ in range(3):
                for ids in torch.randperm(len(x), device=device).split(768):
                    logits, h, val = b.act(x[ids], priv[ids])
                    prob, entropy = logprob(logits, mask[ids], a[ids])
                    logratio = prob - old[ids]
                    ratio = logratio.clamp(-8, 8).exp()
                    policy = -torch.min(ratio * advantage[ids],
                                        ratio.clamp(.84, 1.16) * advantage[ids]).mean()
                    value = F.smooth_l1_loss(val.flatten(), target[ids])
                    # aux: opponent true pos (regress) + opponent action (CE) 4 ticks ahead
                    pos4, act5, hit4 = b.aux(h)
                    aux = F.smooth_l1_loss(pos4, labels[ids, :2])
                    aux += .6 * F.cross_entropy(act5, labels[ids, 2:7].argmax(1))
                    # R-NaD EMA KL on all heads + weak SFT KL on move/act heads.
                    kl = sum(F.kl_div(logits[:, lo:hi].log_softmax(1),
                                      anchor[ids, lo:hi].softmax(1), reduction="batchmean")
                             for lo, hi in ((0, 17), (17, 22), (22, 54), (54, 70), (70, 86)))
                    kl_sft = sum(F.kl_div(logits[:, lo:hi].log_softmax(1),
                                          sft_logits[ids, lo:hi].softmax(1), reduction="batchmean")
                                 for lo, hi in ((0, 17), (17, 22)))
                    obj = policy + .55 * value + .5 * aux - .008 * entropy.mean() + .05 * kl + .01 * kl_sft
                    optim[k].zero_grad(set_to_none=True)
                    obj.backward()
                    nn.utils.clip_grad_norm_(b.parameters(), .7)
                    optim[k].step()
            metrics.append(round(float(kl.detach()), 4))
        schedule.step()
        # R-NaD EMA anchor: track a slow-moving average of the balanced branch.
        if update % 20 == 0:
            ema_state = ema.state_dict()
            cur_state = peers[0].state_dict()
            with torch.no_grad():
                for k in ema_state:
                    ema_state[k].copy_(0.7 * ema_state[k] + 0.3 * cur_state[k])
        # PFSP: snapshot every 20 updates; keep up to 6 history models.
        if update % 20 == 0:
            snap = make_brain()
            snap.load_state_dict(peers[0].state_dict())
            snap.eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            pfsp.append(snap)
            if len(pfsp) > 6:
                pfsp.pop(0)
        row = dict(update=update, game_steps=n * H * update, wins=wins.tolist(),
                   anchor_kl=metrics, seconds=round(time.monotonic() - start, 2))
        report.append(row)
        if update == 1 or update % 4 == 0:
            print(row, flush=True)
        if update in args.save or update == args.updates:
            dst = args.out / f"u{update:04d}"
            dst.mkdir(parents=True, exist_ok=True)
            for style, b in zip(STYLES, peers):
                state = {k: v.detach().cpu().numpy() for k, v in b.policy.state_dict().items()}
                np.savez_compressed(dst / f"{style}.npz", **state, mean=mean, inv=inv)
            if pfsp:
                np.savez_compressed(dst / "pfsp.npz",
                                    **{k: v.detach().cpu().numpy() for k, v in pfsp[-1].policy.state_dict().items()},
                                    mean=mean, inv=inv)
        (args.out / "progress.json").write_text(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=704)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--lr", type=float, default=.00012)
    p.add_argument("--save", nargs="+", type=int, default=[20, 40, 80, 120, 160, 200, 250, 300, 350, 400])
    train(p.parse_args())
