"""V17 distillation SFT: the V13 nine-teacher corpus plus V11 expert labels.

Same Z2 policy, labels, losses and style conditioning as v17/sft.py. Two extra
inputs, both optional and controlled by flags:

  * the `v11-*` games collected by `v13/league.py collect --teachers v11`
    (the strongest frozen bot; blind 124/216 vs 96.5 for the previous SFT)
  * DAgger rounds under `v17/dagger*/`, produced by labelling states the
    *student* actually visits (the classic fix for BC drift)

`--v11-weight` and `--dagger-weight` scale the per-sample loss weight so a
small expert corpus can dominate without being drowned by the 3k-game corpus.
Every source also gets a per-game frame cap, matching sft.py.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v13"))
from net import Policy, mirror_tables
from league import TEACHERS  # noqa: E402

DT = np.dtype([("x", "<f4", 256), ("y", "u1", 4)])
ANGLES = [0, 1.5, 3.2, 5.5, 8.5, 12, 16.5, 22, 29, 38, 50, 65, 85, 108, 132, 156,
          180, -156, -132, -108, -85, -65, -50, -38, -29, -22, -16.5, -12, -8.5, -5.5, -3.2, -1.5]


def source_of(name):
    """Split a data directory name into (kind, style)."""
    head = name.split("-")[0]
    if head in TEACHERS:
        return "teacher", TEACHERS.index(head)
    if head == "astra":
        return "strong", 0
    if head == "fable":
        return "strong", 1
    if head == "v11":
        return "v11", 0
    if head.startswith("dagger"):
        return "dagger", 0
    return None, None


def frames(path, row, rng, cap):
    a = np.fromfile(path, DT)
    ordinary = np.flatnonzero(a["y"][:, 1] == 0)
    n = min(len(ordinary), cap)
    if n <= 0:
        ix = np.flatnonzero(a["y"][:, 1] != 0)
    else:
        ix = np.sort(np.r_[rng.choice(ordinary, n, replace=False), np.flatnonzero(a["y"][:, 1] != 0)])
    a = a[ix]
    x = a["x"].copy()
    y = a["y"].copy()
    # Both commands continue an active recall when movement is zero.
    y[(np.abs(x[:, 15] - .9) < .01) & (y[:, 0] == 0) & (y[:, 1] == 0), 1] = 4
    return x, y, int(row["winner"]), int(row["seat"])


def datasets(seed, device, args):
    chunks = [[], []]
    stats = [{"games": 0, "frames": 0}, {"games": 0, "frames": 0}]
    per_source = {}
    rng = np.random.default_rng(seed)
    root = HERE.parent / "v13" / "data"
    indexes = sorted(root.glob("*/games.csv")) + sorted(HERE.glob("dagger*/games.csv"))

    for index in indexes:
        kind, style = source_of(index.parent.name)
        if kind is None:
            continue
        if kind == "v11" and args.v11_weight <= 0:
            continue
        if kind == "dagger" and args.dagger_weight <= 0:
            continue
        if kind == "teacher" and args.teacher_weight <= 0:
            continue
        if kind == "strong" and args.strong_weight <= 0:
            continue
        weight = {"teacher": args.teacher_weight, "strong": args.strong_weight,
                  "v11": args.v11_weight, "dagger": args.dagger_weight}[kind]
        with index.open() as f:
            for row in csv.DictReader(f):
                valid = int(row["seed"]) % 10 == 7
                x, y, win, seat = frames(index.parent / (row["key"] + ".dat"), row, rng, args.cap)
                x[:, 253:256] = 0
                x[:, 253 + style] = 1
                w = np.full(len(x), 1.12 if win == seat else 1 if win < 0 else .88, dtype="f") * weight
                chunks[valid].append((x, y, w))
                stats[valid]["games"] += 1
                stats[valid]["frames"] += len(x)
                per_source[kind] = per_source.get(kind, 0) + 1

    def cat(group):
        x, y, w = (np.concatenate(v) for v in zip(*group))
        return (torch.tensor(x, device=device), torch.tensor(y, device=device).long(),
                torch.tensor(w, device=device))
    return cat(chunks[0]), cat(chunks[1]), stats, per_source


def loss(out, y, weight, balance, smoothing):
    mv, act, aim, flags = y.T
    walk = (flags & 1).float() * weight
    decision = ((flags & 2) > 0).float() * weight

    def average(vals, mask):
        return (vals * mask).sum() / mask.sum().clamp_min(1)
    val = average(F.cross_entropy(out[:, :17], mv, reduction="none", label_smoothing=.025), walk)
    val += 1.5 * average(F.cross_entropy(out[:, 17:22], act, reduction="none", weight=balance), decision)
    for k, lo, size, coef in [(1, 22, 32, .55), (2, 54, 16, .42), (3, 70, 16, .42)]:
        q = out[:, lo:lo + size].log_softmax(1)
        a = aim.clamp(0, size - 1)
        ce = -(smoothing[k][a] * q).sum(1)
        val += coef * average(ce, (act == k).float() * decision)
    return val


def train(width, base, args):
    (x, y, weight), (vx, vy, vw), stats, per_source = base
    device = x.device
    torch.manual_seed(args.seed)
    order, sign = mirror_tables()
    idx = torch.as_tensor(order, device=device)
    sign_t = torch.as_tensor(sign, device=device)
    mean = (x.mean(0) + x.mean(0)[idx] * sign_t) / 2
    sq = x.square().mean(0)
    inv = ((sq + sq[idx]) / 2 - mean.square()).clamp_min(.15 ** 2).rsqrt()
    mean[253:] = .25
    inv[253:] = 2.3
    net = Policy(width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0013, weight_decay=.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00013)
    # The balancing factor only looks at the teacher corpus so the expert
    # weights cannot silently re-scale the action head.
    count = torch.bincount(y[(y[:, 3] & 2) > 0, 1], minlength=5).clamp_min(1)
    balance = (count[0] / count).float().pow(.22).clamp(.85, 2.8)
    smoothing = {}
    for k, ang, sigma in [(1, ANGLES, 3.4), (2, np.arange(16) * 22.5, 11), (3, np.arange(16) * 22.5, 10)]:
        ang = np.array(ang)
        distance = (ang[:, None] - ang[None, :] + 180) % 360 - 180
        q = np.exp(-.5 * (distance / sigma) ** 2)
        smoothing[k] = torch.tensor(q / q.sum(1, keepdims=True), device=device, dtype=x.dtype)
    dst = HERE / args.out
    dst.mkdir(exist_ok=True, parents=True)
    best = float("inf")
    epochs = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        for batch in torch.randperm(len(x), device=device).split(1024):
            obs = x[batch].clone()
            labels = y[batch].clone()
            pooled = torch.rand(len(batch), device=device) < .28
            obs[pooled, 253:] = 0
            out, _ = net((obs - mean) * inv)
            obj = loss(out, labels, weight[batch], balance, smoothing)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            scores = []
            for b in torch.arange(len(vx), device=device).split(4096):
                out, _ = net((vx[b] - mean) * inv)
                scores.append(float(loss(out, vy[b], vw[b], balance, smoothing)) * len(b))
            val = sum(scores) / len(vx)
        epochs.append(round(val, 5))
        if val < best:
            best = val
            best_epoch = epoch
            state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()
                     if k.count(".") == 0 or not k.startswith(("l1.in_", "l2.in_", "head.slot_", "head.bias_row", "head.in_"))}
            np.savez_compressed(dst / "weights.npz", **state, mean=mean.cpu().numpy(), inv=inv.cpu().numpy())
        if epoch == 1 or epoch % 5 == 0:
            print("epoch", epoch, "validation", round(val, 4), flush=True)
    result = {"width": width, "train": stats[0], "valid": stats[1],
              "validation_by_epoch": epochs, "best_epoch": best_epoch,
              "actions": count.tolist(), "device": str(device),
              "v11_weight": args.v11_weight, "dagger_weight": args.dagger_weight,
              "strong_weight": args.strong_weight,
              "per_source_games": per_source}
    (dst / "fit.json").write_text(json.dumps(result, indent=2))
    print("saved best_epoch", best_epoch, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=13053)
    p.add_argument("--cap", type=int, default=160, help="per-game ordinary frame cap")
    p.add_argument("--teacher-weight", type=float, default=1.0)
    p.add_argument("--strong-weight", type=float, default=0.0, help="astra/fable (official team) source")
    p.add_argument("--v11-weight", type=float, default=1.0)
    p.add_argument("--dagger-weight", type=float, default=1.0)
    p.add_argument("--out", default="sft")
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = datasets(args.seed, device, args)
    print("loaded", data[2], data[3], device, flush=True)
    train(args.width, data, args)
