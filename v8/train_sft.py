"""SFT: imitate strong official bots on V8 physics features.
Loads binary .dat records (float feat[256] | move | act | aim | opp_act).
Uses soft circular labels for move/aim, mild focal for act, conditions
throw/melee/dash heads on act. Saves torch checkpoint + eval stats."""
import argparse
import glob
import math
import os
import pathlib
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from net import (FEAT_DIM, N_MOVE, N_ACT, N_THROW, N_AIM, N_OPP,
                 HEAD_MOVE, HEAD_ACT, HEAD_THROW, HEAD_MELEE, HEAD_DASH,
                 HEAD_OPP, PolicyNet, n_params)

REC = FEAT_DIM * 4 + 4
SIGMA = 0.6  # soft-label spread in bin units for circular heads


def circular_soft(idx, n, sigma):
    # gaussian over circular bins
    d = np.arange(n, dtype=np.float32)
    diff = np.abs(d - idx)
    diff = np.minimum(diff, n - diff)
    w = np.exp(-(diff ** 2) / (2 * sigma * sigma))
    return w / w.sum()


class Dataset(torch.utils.data.Dataset):
    def __init__(self, files, limit=0):
        self.files = files
        self.n = 0
        self.offsets = []  # (file, count)
        for f in files:
            size = os.path.getsize(f)
            cnt = size // REC
            if cnt <= 0:
                continue
            if limit and self.n + cnt > limit:
                cnt = limit - self.n
                self.offsets.append((f, cnt))
                self.n = limit
                break
            self.offsets.append((f, cnt))
            self.n += cnt
        self.mmap = {}

    def __len__(self):
        return self.n

    def _load(self, f):
        if f not in self.mmap:
            self.mmap[f] = np.memmap(f, dtype=np.uint8, mode="r")
        return self.mmap[f]

    def __getitem__(self, i):
        for (f, cnt) in self.offsets:
            if i < cnt:
                mm = self._load(f)
                off = i * REC
                feat = np.frombuffer(mm[off:off + FEAT_DIM * 4].tobytes(), dtype=np.float32).copy()
                lab = np.frombuffer(mm[off + FEAT_DIM * 4:off + REC].tobytes(), dtype=np.uint8)
                return feat, lab
            i -= cnt
        raise IndexError

    @staticmethod
    def collate(batch):
        X = np.stack([b[0] for b in batch]).astype(np.float32)
        L = np.stack([b[1] for b in batch]).astype(np.int64)
        return torch.from_numpy(X), torch.from_numpy(L)


def make_labels(L, device):
    B = L.shape[0]
    L = L.cpu().numpy()
    move = L[:, 0]  # 0..16
    act = L[:, 1]
    aim = L[:, 2]
    opp = L[:, 3]

    # move soft labels (circular over 1..16; bin 0 = stop gets full weight)
    move_soft = torch.zeros(B, N_MOVE, device=device)
    for b in range(B):
        if move[b] == 0:
            move_soft[b, 0] = 1.0
        else:
            w = circular_soft(move[b] - 1, 16, SIGMA)
            move_soft[b, 1:] = torch.tensor(w, device=device)
    act_hard = torch.tensor(act, device=device)
    # aim soft: act 1 -> throw 32 circular; act 2/3 -> aim 16 circular
    throw_soft = torch.zeros(B, N_THROW, device=device)
    melee_soft = torch.zeros(B, N_AIM, device=device)
    dash_soft = torch.zeros(B, N_AIM, device=device)
    for b in range(B):
        if act[b] == 1:
            w = circular_soft(aim[b], N_THROW, 0.8)
            throw_soft[b] = torch.tensor(w, device=device)
        elif act[b] == 2:
            w = circular_soft(aim[b], N_AIM, 0.7)
            melee_soft[b] = torch.tensor(w, device=device)
        elif act[b] == 3:
            w = circular_soft(aim[b], N_AIM, 0.7)
            dash_soft[b] = torch.tensor(w, device=device)
    opp_soft = torch.zeros(B, N_OPP, device=device)
    opp_soft[torch.arange(B, device=device), torch.tensor(opp, device=device)] = 1.0
    return move_soft, act_hard, throw_soft, melee_soft, dash_soft, opp_soft


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="ckpt_sft.pt")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    # act class weights: counter the NONE prior (mild, logit-level balance)
    ACT_WEIGHTS = torch.tensor([0.30, 5.0, 8.0, 5.0, 3.0])  # NONE THROW MELEE DASH RECALL

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    files = sorted(glob.glob(os.path.join(args.data, "*.dat")))
    random.shuffle(files)
    print(f"{len(files)} files")
    split = int(len(files) * 0.92)
    train_files, val_files = files[:split], files[split:]
    ds = Dataset(train_files, limit=args.limit or None)
    dv = Dataset(val_files, limit=max(4000, (args.limit or 100000) // 20))
    print(f"train {len(ds)} val {len(dv)}")

    device = args.device if torch.cuda.is_available() else "cpu"
    print("device:", device)
    model = PolicyNet(args.hidden, args.layers).to(device)
    print("params:", n_params(model))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(ds) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
        pct_start=0.06)

    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True,
                                     num_workers=6, collate_fn=Dataset.collate,
                                     drop_last=True, persistent_workers=True)
    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        tot = 0.0
        nb = 0
        for X, L in dl:
            X = X.to(device)
            move_s, act_h, thr_s, mel_s, dash_s, opp_s = make_labels(L, device)
            logits = model(X)
            m_l = logits[:, HEAD_MOVE[0]:HEAD_MOVE[1]]
            a_l = logits[:, HEAD_ACT[0]:HEAD_ACT[1]]
            t_l = logits[:, HEAD_THROW[0]:HEAD_THROW[1]]
            ml_l = logits[:, HEAD_MELEE[0]:HEAD_MELEE[1]]
            d_l = logits[:, HEAD_DASH[0]:HEAD_DASH[1]]
            o_l = logits[:, HEAD_OPP[0]:HEAD_OPP[1]]

            loss_move = -(move_s * F.log_softmax(m_l, -1)).sum(-1).mean()
            # weighted CE with label smoothing (gamma-free)
            p = F.softmax(a_l, -1)
            logp = torch.log(p + 1e-8)
            eps = 0.03
            target = torch.full_like(p, eps / (N_ACT - 1))
            target.scatter_(1, act_h.unsqueeze(1), 1.0 - eps)
            w = ACT_WEIGHTS.to(device).view(1, -1).expand(X.shape[0], -1)
            loss_act = -(w * target * logp).sum(-1).mean()
            mask = (act_h == 1).float()
            loss_thr = (mask * -(thr_s * F.log_softmax(t_l, -1)).sum(-1)).sum() / (mask.sum() + 1e-6)
            mask = (act_h == 2).float()
            loss_mel = (mask * -(mel_s * F.log_softmax(ml_l, -1)).sum(-1)).sum() / (mask.sum() + 1e-6)
            mask = (act_h == 3).float()
            loss_dash = (mask * -(dash_s * F.log_softmax(d_l, -1)).sum(-1)).sum() / (mask.sum() + 1e-6)
            loss_opp = -(opp_s * F.log_softmax(o_l, -1)).sum(-1).mean()
            loss = loss_move + loss_act + 0.5 * (loss_thr + loss_mel + loss_dash) + 0.3 * loss_opp
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        # eval
        model.eval()
        ev_loss = 0.0
        move_correct = 0.0
        act_correct = np.zeros(5, dtype=np.int64)
        act_count = np.zeros(5, dtype=np.int64)
        ev_n = 0
        with torch.no_grad():
            dlv = torch.utils.data.DataLoader(dv, batch_size=args.batch, shuffle=False,
                                              collate_fn=Dataset.collate, num_workers=2)
            for X, L in dlv:
                X = X.to(device)
                move_s, act_h, thr_s, mel_s, dash_s, opp_s = make_labels(L, device)
                logits = model(X)
                a_l = logits[:, HEAD_ACT[0]:HEAD_ACT[1]]
                m_l = logits[:, HEAD_MOVE[0]:HEAD_MOVE[1]]
                loss_move = -(move_s * F.log_softmax(m_l, -1)).sum(-1).mean()
                p = F.softmax(a_l, -1)
                logp = torch.log(p + 1e-8)
                eps = 0.03
                target = torch.full_like(p, eps / (N_ACT - 1))
                target.scatter_(1, act_h.unsqueeze(1), 1.0 - eps)
                w = ACT_WEIGHTS.to(device).view(1, -1).expand(X.shape[0], -1)
                loss_act = -(w * target * logp).sum(-1).mean()
                ev_loss += (loss_move + loss_act).item() * X.shape[0]
                move_correct += (m_l.argmax(-1) == L[:, 0].to(device)).float().sum().item()
                pred = a_l.argmax(-1).cpu().numpy()
                true = L[:, 1].numpy()
                for c in range(5):
                    m = true == c
                    act_count[c] += m.sum()
                    act_correct[c] += (pred[m] == c).sum()
                ev_n += X.shape[0]
        ev_loss /= max(1, ev_n)
        move_acc = move_correct / max(1, ev_n)
        act_str = " ".join(f"{act_correct[c]}/{max(1,act_count[c])}" for c in range(5))
        print(f"epoch {epoch} loss {tot / nb:.4f} val {ev_loss:.4f} "
              f"move_acc {move_acc:.3f} act[cls]: {act_str} "
              f"({time.time() - t0:.1f}s)")
        score = move_acc + (act_correct[1:].sum() / max(1, act_count[1:].sum()))
        if score > best:
            best = score
            torch.save(model.state_dict(), args.out)
            print("  saved", args.out)
    print("done, best", best)


if __name__ == "__main__":
    main()
