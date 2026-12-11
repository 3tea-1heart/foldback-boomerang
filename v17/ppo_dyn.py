"""V17 P3: DynGRU PPO with 16-step truncated BPTT.

Hot-starts from the static SFT checkpoint with a zero gate (step 0 == static),
then trains the GRU memory with truncated backpropagation so the policy can read
the opponent's style within a match.

Key differences from v17/ppo.py:
- policy is DynPolicy (static trunk + zero-gated GRU over 24 visible features);
- the hidden state is carried across steps, reset on episode end;
- updates replay 16-step segments from the sampled hidden state (TBPTT); segments
  containing an episode end are skipped so the hidden state stays continuous.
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
from net import Critic, AuxHeads  # noqa: E402
from net_dyn import DynPolicy, DYN_HID  # noqa: E402
from vec import Vec, EXT_BOTS  # noqa: E402

N_EXT = len(EXT_BOTS)
STATIC_KEYS = ("l1.core", "l1.bias", "n1.gamma", "n1.beta", "l2.core", "l2.bias",
               "n2.gamma", "n2.beta", "head.row", "head.bias", "head.skip")


class DynBrain(nn.Module):
    def __init__(self, policy, mean, inv):
        super().__init__()
        self.policy = policy
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("inv", torch.as_tensor(inv))
        self.critic = Critic()
        self.aux = AuxHeads(policy.static.width)
        # V17 P3: privileged opponent-modeling head on h_t. Forcing h to predict
        # the opponent's true displacement/action is what makes the GRU actually
        # encode opponent habits (stripped at export).
        self.opp_pos = nn.Linear(DYN_HID, 2)
        self.opp_act = nn.Linear(DYN_HID, 5)

    def act(self, x, priv, h):
        x = x.reshape(-1, 256)
        priv = priv.reshape(-1, 64)
        xn = (x - self.mean) * self.inv
        logits, h_new, trunk = self.policy(xn, h)
        value = self.critic(torch.cat([xn, priv], -1))
        return logits, h_new, trunk, value

    def opp_loss(self, h, labels):
        return (F.smooth_l1_loss(self.opp_pos(h), labels[:, :2])
                + .6 * F.cross_entropy(self.opp_act(h), labels[:, 2:7].argmax(1)))


def logprob(logits, mask, action, temp=1.0):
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


def load_dyn(pol, base):
    sd = {}
    for k in STATIC_KEYS:
        if k in base:
            sd["static." + k] = torch.from_numpy(np.asarray(base[k]))
    for src, dst in (("dyn_W_ih", "dyn_gru.W_ih"), ("dyn_W_hh", "dyn_gru.W_hh"),
                     ("dyn_b_ih", "dyn_gru.b_ih"), ("dyn_b_hh", "dyn_gru.b_hh"),
                     ("dyn_proj_w", "dyn_proj.weight"), ("dyn_proj_b", "dyn_proj.bias"),
                     ("dyn_gate", "dyn_gate")):
        if src in base:
            sd[dst] = torch.from_numpy(np.asarray(base[src]))
    missing, unexpected = pol.load_state_dict(sd, strict=False)
    return missing, unexpected


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed + 1)
    base = dict(np.load(args.start))
    mean, inv = base["mean"], base["inv"]

    pol = DynPolicy(args.width).to(device)
    missing, unexpected = load_dyn(pol, base)
    print(f"loaded dyn checkpoint: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    brain = DynBrain(pol, mean, inv).to(device)
    anchor = DynBrain(DynPolicy(args.width).to(device), mean, inv).to(device)
    anchor.load_state_dict(brain.state_dict())
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(brain.parameters(), lr=args.lr, eps=1e-5, weight_decay=.004)
    env = Vec(args.envs, 121700)
    n, H = args.envs, args.horizon
    n_ext = int(n * args.ext_frac)
    n_script = min(int(n * 0.15), n - n_ext)
    n_self = n - n_ext - n_script
    foes = np.r_[100 + rng.integers(N_EXT, size=n_ext),
                 -1 - rng.integers(6, size=n_script),
                 np.zeros(n_self, "i")]
    rng.shuffle(foes)

    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    SEG = args.tbptt

    for update in range(1, args.updates + 1):
        start = time.monotonic()
        frac = (update - 1) / max(1, args.updates - 1)
        temp = args.temp_start + (args.temp_end - args.temp_start) * frac
        kl_coef = args.kl_bc * (args.kl_decay ** update)
        is_warm = update <= args.vwarm
        X = np.empty((H, 2 * n, 256), "f")
        M = np.empty((H, 2 * n, 38), bool)
        P = np.empty((H, 2 * n, 64), "f")
        L = np.empty((H, 2 * n, 9), "f")
        A = np.empty((H, 2 * n, 3), "i")
        LP = np.empty((H, 2 * n), "f")
        V = np.zeros((H, 2 * n), "f")
        R = np.zeros((H, 2 * n), "f")
        D = np.zeros((H, n), bool)
        AG = np.zeros((H, 2 * n), bool)
        HB = np.empty((H, 2 * n, DYN_HID), "f")
        wins = 0
        h_state = pol.init_state(2 * n, device)
        for t in range(H):
            x = env.x.reshape(2 * n, 256)
            mask = env.mask.reshape(2 * n, 38)
            priv = env.priv.reshape(2 * n, 64)
            X[t], M[t], P[t] = x, mask, priv
            AG[t] = True
            AG[t].reshape(n, 2)[:, 1] = (foes == 0)
            HB[t] = h_state.detach().cpu().numpy()
            with torch.no_grad():
                xt = torch.as_tensor(x, device=device)
                pt = torch.as_tensor(priv, device=device)
                logits, h_new, _, val = brain.act(xt, pt, h_state)
                cmd, lp = sample(logits.cpu().numpy(), mask, rng, temp)
                V[t] = val.cpu().numpy()
            h_state = h_new.detach()
            for i in range(n):
                if foes[i] != 0:
                    cmd[2 * i + 1, 0] = foes[i]
            A[t] = cmd
            LP[t] = lp
            env.step(A[t].reshape(n, 2, 3))
            L[t] = env.labels.reshape(2 * n, 9)
            winner = env.ends[:, 0]
            done = winner != -2
            D[t] = done
            for s in (0, 1):
                result = np.where(winner == s, 1., np.where(winner == 1 - s, -1., 0.))
                R[t].reshape(n, 2)[:, s] = (1 - 2 * s) * env.reward + result
            wins += int((winner == 0).sum())
            if done.any():
                rows = np.repeat(done, 2)
                h_state[rows] = 0.0

        with torch.no_grad():
            val_last = brain.act(torch.as_tensor(env.x, device=device),
                                 torch.as_tensor(env.priv, device=device),
                                 h_state)[3].cpu().numpy()
        last = val_last.reshape(2 * n)
        gae = np.zeros(2 * n, "f")
        adv = np.zeros((H, 2 * n), "f")
        for t in reversed(range(H)):
            alive = np.repeat(~D[t], 2)
            delta = R[t] + .997 * alive * last - V[t]
            gae = delta + .997 * .95 * alive * gae
            adv[t] = gae
            last = V[t]

        x_t = torch.as_tensor(X, device=device)
        m_t = torch.as_tensor(M, device=device)
        p_t = torch.as_tensor(P, device=device)
        l_t = torch.as_tensor(L, device=device)
        a_t = torch.as_tensor(A, device=device).long()
        old_t = torch.as_tensor(LP, device=device)
        adv_t = torch.as_tensor(adv, device=device)
        ag_t = torch.as_tensor(AG, device=device)
        target_t = adv_t + torch.as_tensor(V, device=device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-5)

        trained = 0
        klv = 0.0
        for _ in range(3):
            for seg_start in range(0, H, SEG):
                seg_end = min(seg_start + SEG, H)
                h_seg = torch.as_tensor(HB[seg_start], device=device)
                opt.zero_grad(set_to_none=True)
                seg_loss = 0.0
                seg_count = 0
                for t in range(seg_start, seg_end):
                    # V17 P3: on an episode end, cut the graph and zero those rows'
                    # hidden state so memory does not leak across games.
                    if t > seg_start and D[t - 1].any():
                        h_seg = h_seg.detach().clone()
                        h_seg[torch.as_tensor(np.repeat(D[t - 1], 2), device=device)] = 0.0
                    logits, h_seg, _ = pol(x_t[t], h_seg)
                    lp, ent = logprob(logits, m_t[t], a_t[t], temp)
                    ag = ag_t[t]
                    if not ag.any():
                        continue
                    ratio = (lp[ag] - old_t[t][ag]).clamp(-8, 8).exp()
                    pg = -torch.min(ratio * adv_t[t][ag], ratio.clamp(.85, 1.15) * adv_t[t][ag]).mean()
                    xn = (x_t[t] - brain.mean) * brain.inv
                    val = brain.critic(torch.cat([xn, p_t[t]], -1))
                    vl = F.smooth_l1_loss(val[ag], target_t[t][ag])
                    seg_loss = seg_loss + pg + .55 * vl - .003 * ent[ag].mean() + .3 * brain.opp_loss(h_seg[ag], l_t[t][ag])
                    seg_count += 1
                if seg_count and not is_warm:
                    (seg_loss / seg_count).backward()
                    nn.utils.clip_grad_norm_(brain.parameters(), .7)
                    opt.step()
                    trained += 1
        # monitor drift on one fixed batch (h=0 approximation)
        if not is_warm:
            with torch.no_grad():
                xb = x_t[0]
                logits_b, _, _ = pol(xb, torch.zeros(2 * n, DYN_HID, device=device))
                anchor_b = anchor.policy(xb, torch.zeros(2 * n, DYN_HID, device=device))[0]
                klv = float(sum(F.kl_div(logits_b[:, lo:hi].log_softmax(1),
                                         anchor_b[:, lo:hi].softmax(1), reduction="batchmean")
                                for lo, hi in ((0, 17), (17, 22))))
        row = dict(update=update, game_steps=n * H * update, wins=int(wins),
                   kl=round(klv, 4), kl_coef=round(kl_coef, 4), temp=round(temp, 2),
                   trained_segments=trained, gate=round(float(pol.dyn_gate), 4),
                   seconds=round(time.monotonic() - start, 2))
        report.append(row)
        if update == 1 or update % 4 == 0:
            print(row, flush=True)
        if update in args.save or update == args.updates:
            dst = args.out / f"u{update:04d}"
            dst.mkdir(parents=True, exist_ok=True)
            state = {k: v.detach().cpu().numpy() for k, v in pol.static.state_dict().items()
                     if k in STATIC_KEYS}
            state["dyn_W_ih"] = pol.dyn_gru.W_ih.detach().cpu().numpy()
            state["dyn_W_hh"] = pol.dyn_gru.W_hh.detach().cpu().numpy()
            state["dyn_b_ih"] = pol.dyn_gru.b_ih.detach().cpu().numpy()
            state["dyn_b_hh"] = pol.dyn_gru.b_hh.detach().cpu().numpy()
            state["dyn_proj_w"] = pol.dyn_proj.weight.detach().cpu().numpy()
            state["dyn_proj_b"] = pol.dyn_proj.bias.detach().cpu().numpy()
            state["dyn_gate"] = pol.dyn_gate.detach().cpu().numpy()
            state["mean"] = np.asarray(mean, dtype="f4")
            state["inv"] = np.asarray(inv, dtype="f4")
            np.savez_compressed(dst / "weights.npz", **state)
            print(f"saved u{update:04d} gate={float(pol.dyn_gate):.4f}", flush=True)
        (args.out / "progress.json").write_text(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--updates", type=int, default=64)
    p.add_argument("--tbptt", type=int, default=16)
    p.add_argument("--lr", type=float, default=.00008)
    p.add_argument("--ext-frac", type=float, default=.65)
    p.add_argument("--kl-bc", type=float, default=.3)
    p.add_argument("--kl-decay", type=float, default=.995)
    p.add_argument("--vwarm", type=int, default=5)
    p.add_argument("--temp-start", type=float, default=.8)
    p.add_argument("--temp-end", type=float, default=.4)
    p.add_argument("--seed", type=int, default=121973)
    p.add_argument("--save", nargs="+", type=int, default=[8, 16, 24, 32, 48, 64])
    train(p.parse_args())
