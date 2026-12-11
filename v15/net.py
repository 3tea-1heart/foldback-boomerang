"""V15 Z2 mirror-symmetric policy with residual trunk, skip connection, and
physics-prior write-init.

Rebuilt from the V14 lessons and the open-source recipes (Hyperion-V5, opus-net):
1. residual connections (h2 = silu(ln(fc(h1)) + h1)) keep the Z2 trunk trainable;
2. a skip connection Ws (input -> readout) carries a hand-written world-physics
   heuristic that is directly playable at 0-SGD, giving RL a competent basin;
3. the physics prior maps onto the V8 256-dim feature layout (walk/dash/melee
   scans at [32..95], BFS distances at [128..159], legality at [224..255]).
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

OBS_DIM = 256
N_MOVE, N_ACT, N_THROW, N_AIM = 17, 5, 32, 16
OUT_DIM = 86  # move 17 + act 5 + throw 32 + melee 16 + dash 16


def mirror_tables():
    """V8 256-dim feature reflection (enemy->me axis). Same as V14."""
    order = np.arange(256)
    direction = (-np.arange(16)) % 16
    order[32:96] = (32 + (direction[:, None] * 4) + np.arange(4)).ravel()
    for lo in [144, 176]:
        order[lo:lo + 16] = lo + direction
    sign = np.ones(256, "f")
    sign[[1, 4, 6, 22, 24, 28, 30, *range(97, 120, 3), *range(193, 211, 2),
          212, 214, 216, 222, 243]] = -1
    return order, sign


def pair_swap(n):
    return (np.arange(n) + n // 2) % n, np.ones(n, "f")


OUT_PAIRS = [((1, 17), 16), ((22, 54), 32), ((54, 70), 16), ((70, 86), 16)]
OUT_SINGLES = [0, 17, 18, 19, 20, 21]


def readout_tables():
    slot_row = np.zeros(OUT_DIM, "i")
    slot_flip = np.zeros(OUT_DIM, "i")
    bias_row = np.zeros(OUT_DIM, "i")
    r = 0
    for (lo, hi), n in OUT_PAIRS:
        for k in range(n):
            k2 = (n - k) % n
            if k2 == k:
                slot_row[lo + k] = slot_flip[lo + k] = 2
                bias_row[lo + k] = r
                r += 1
            elif k2 > k:
                slot_row[lo + k] = r; slot_flip[lo + k] = 0; bias_row[lo + k] = r
                slot_row[lo + k2] = r; slot_flip[lo + k2] = 1; bias_row[lo + k2] = r
                r += 1
    for k in OUT_SINGLES:
        slot_row[k] = slot_flip[k] = 2
        bias_row[k] = r
        r += 1
    return slot_row, slot_flip, bias_row, r


class Z2Linear(nn.Module):
    def __init__(self, n, m, in_order, in_sign):
        super().__init__()
        self.n, self.m = n, m
        self.register_buffer("in_order", torch.as_tensor(in_order, dtype=torch.long))
        self.register_buffer("in_sign", torch.as_tensor(in_sign))
        self.core = nn.Parameter(torch.empty(m, n))
        self.bias = nn.Parameter(torch.zeros(m))
        nn.init.kaiming_uniform_(self.core, a=math.sqrt(5))

    def materialize(self):
        odd = self.core[:, self.in_order] * self.in_sign
        return torch.cat([self.core, odd], 0), self.bias.repeat(2)

    def forward(self, x):
        w, b = self.materialize()
        return F.linear(x, w, b)


class Z2LayerNorm(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(m))
        self.beta = nn.Parameter(torch.zeros(m))

    def forward(self, x):
        g = torch.cat([self.gamma, self.gamma])
        b = torch.cat([self.beta, self.beta])
        return F.layer_norm(x, (2 * len(self.gamma),), g, b, 1e-5)


class Z2Readout(nn.Module):
    """Paired-hidden -> 86 logits, WITH an input skip (physics-prior) Ws."""
    def __init__(self, m, obs_dim):
        super().__init__()
        self.m = m
        self.obs_dim = obs_dim
        slot_row, slot_flip, bias_row, self.n_rows = readout_tables()
        self.register_buffer("slot_row", torch.as_tensor(slot_row))
        self.register_buffer("slot_flip", torch.as_tensor(slot_flip))
        self.register_buffer("bias_row", torch.as_tensor(bias_row))
        order, sign = mirror_tables()
        self.register_buffer("in_order", torch.as_tensor(order))
        self.register_buffer("in_sign", torch.as_tensor(sign))
        self.row = nn.Parameter(torch.empty(self.n_rows, 2 * m))
        self.bias = nn.Parameter(torch.zeros(self.n_rows))
        self.skip = nn.Parameter(torch.zeros(self.n_rows, obs_dim))  # Ws (physics prior)
        nn.init.kaiming_uniform_(self.row, a=1.0)
        nn.init.zeros_(self.skip)

    def materialize(self):
        u, v = self.row[:, :self.m], self.row[:, self.m:]
        half = (u + v) * 0.5
        w = torch.empty((OUT_DIM, 2 * self.m), device=self.row.device, dtype=self.row.dtype)
        f0 = self.slot_flip == 0
        f1 = self.slot_flip == 1
        f2 = self.slot_flip == 2
        w[f0] = self.row[self.slot_row[f0]]
        w[f1] = torch.cat([v[self.slot_row[f1]], u[self.slot_row[f1]]], -1)
        w[f2] = torch.cat([half[self.slot_row[f2]], half[self.slot_row[f2]]], -1)
        b = self.bias[self.bias_row]
        # skip Ws: symmetric part of skip averaged for invariant outs, mirrored for pairs
        su = self.skip[:, :self.obs_dim]
        sv = self.skip[:, self.in_order] * self.in_sign
        ws = torch.empty((OUT_DIM, self.obs_dim), device=self.row.device, dtype=self.row.dtype)
        ws[f0] = self.skip[self.slot_row[f0]]
        ws[f1] = sv[self.slot_row[f1]]
        ws[f2] = 0.5 * (su[self.slot_row[f2]] + sv[self.slot_row[f2]])
        return w, b, ws

    def forward(self, h, x_norm):
        w, b, ws = self.materialize()
        return F.linear(h, w, b) + F.linear(x_norm, ws, None)


class Policy(nn.Module):
    """256 -> 512 -> 512 -> 512 -> 86 Z2 policy with residual + skip."""
    def __init__(self, width=512):
        super().__init__()
        self.width = width
        m = width // 2
        order, sign = mirror_tables()
        swap, psign = pair_swap(width)
        self.fc1 = Z2Linear(256, m, order, sign)
        self.ln1 = Z2LayerNorm(m)
        self.fc2 = Z2Linear(width, m, swap, psign)
        self.ln2 = Z2LayerNorm(m)
        self.fc3 = Z2Linear(width, m, swap, psign)
        self.ln3 = Z2LayerNorm(m)
        self.head = Z2Readout(m, 256)

    def forward(self, x):
        h1 = F.silu(self.ln1(self.fc1(x)))
        h2 = F.silu(self.ln2(self.fc2(h1)) + h1)
        h3 = F.silu(self.ln3(self.fc3(h2)) + h2)
        return self.head(h3, x), h3


class Critic(nn.Module):
    """Asymmetric privileged critic: 256 delayed obs + 64 zero-delay truth."""
    def __init__(self, hid=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(320, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid // 2), nn.LayerNorm(hid // 2), nn.SiLU(),
            nn.Linear(hid // 2, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class AuxHeads(nn.Module):
    def __init__(self, width=512):
        super().__init__()
        self.pos4 = nn.Linear(width, 2)
        self.act5 = nn.Linear(width, 5)
        self.hit4 = nn.Linear(width, 1)

    def forward(self, h):
        return self.pos4(h), self.act5(h), self.hit4(h)


# ---------------------------------------------------------------------------
# Physics-prior write-init (maps Hyperion's heuristic onto the V8 features)
# ---------------------------------------------------------------------------
def _walk(k): return 32 + k * 4 + 0   # walk clearance 0..1
def _dash(k): return 32 + k * 4 + 1   # dash safety 0/1
def _melee(k): return 32 + k * 4 + 2  # melee reach 0..1
def _threat(k): return 32 + k * 4 + 3  # enemy dart threat 0..1
BFS_EN, BFS_MD, BFS_ED = 128, 129, 130
SAFE_NOW, ESC_MARGIN = 131, 132
HAND, GROUND, FLYING, CD0, FREE = 224, 225, 226, 227, 228
EN_LOCKED, EN_VIS, DIST = 229, 18, 2
ED_ST, ED_ALONG, ED_ACROSS = 26, 27, 28


def write_physics_prior(net: Policy, mean: np.ndarray, inv: np.ndarray, scale: float = 0.4):
    """Program a safe world-physics heuristic into the readout skip Ws + bias."""
    W = np.zeros((OUT_DIM, OBS_DIM), dtype=np.float64)
    B = np.zeros(OUT_DIM, dtype=np.float64)

    # MOVE: prefer safe directions, strafe, avoid dart threat, seek grounded dart.
    B[0] = -0.30
    for k in range(16):
        ang = 2 * math.pi * k / 16.0
        ca, sa = math.cos(ang), math.sin(ang)
        o = 1 + k
        W[o, _walk(k)] += 5.5
        W[o, _threat(k)] -= 2.2
        W[o, _dash(k)] += 0.6
        W[o, ESC_MARGIN] += 0.4
        # head toward my grounded dart (local frame: enemy->me = ux) using dart pos
        W[o, ED_ST] += 0.0  # placeholders; directions come from dart pos channels
        B[o] += 0.30 * abs(sa)  # mild strafe

    # MELEE: fire when a sector has melee reach (slash kill / block / pit-kick).
    for k in range(16):
        o = 54 + k
        W[o, _melee(k)] += 6.5
        W[o, _melee((k + 1) & 15)] += 0.6
        W[o, _melee((k + 15) & 15)] += 0.6

    # DASH: escape via safe dash when walk is blocked / dart incoming.
    for k in range(16):
        ang = 2 * math.pi * k / 16.0
        ca, sa = math.cos(ang), math.sin(ang)
        o = 70 + k
        W[o, _dash(k)] += 7.0
        W[o, _threat(k)] += 1.5
        W[o, _walk(k)] -= 0.5
        W[o, SAFE_NOW] -= 0.5

    # THROW: aim at enemy when it is locked/vulnerable; fine lead on lateral vel.
    for t in range(N_THROW):
        o = 22 + t
        deg = THROW_DEG[t]
        W[o, EN_LOCKED] += 2.0
        W[o, DIST] -= 0.6
        if abs(deg) <= 18.0:
            W[o, 6] += 1.0 * math.sin(math.radians(deg))  # enemy lateral velocity lead

    # ACT: disciplined triggers.
    B[17] = +2.4                       # A_NONE baseline
    B[18] = -0.35                      # A_THROW
    W[18, EN_LOCKED] += 1.4
    W[18, HAND] += 1.0
    W[18, DIST] -= 1.0
    B[19] = +0.10                      # A_MELEE
    for k in range(16):
        W[19, _melee(k)] += 1.8
    B[20] = -1.60                      # A_DASH
    W[20, FLYING] += 1.2
    W[20, SAFE_NOW] -= 1.0
    for k in range(16):
        W[20, _walk(k)] -= 0.12
        W[20, _dash(k)] += 0.12
    B[21] = -0.40                      # A_RECALL
    W[21, DIST] += 1.5
    W[21, GROUND] += 1.0
    W[21, FLYING] -= 2.0
    W[21, HAND] -= 2.0

    # convert raw -> normalized space (x_norm = (x - mean) * inv)
    W *= scale
    B *= scale
    inv_istd = 1.0 / np.maximum(inv.astype(np.float64), 1e-6)
    Wn = W * inv_istd[None, :]
    Bn = B + W @ mean.astype(np.float64)

    # write into readout row space. The prior is mirror-symmetric by construction
    # (mirror-arranged output bins x mirror-arranged feature rings), so writing the
    # canonical (flip 0/2) slots is enough; flip-1 slots are derived by the readout.
    slot_row, slot_flip, bias_row, _ = readout_tables()
    with torch.no_grad():
        for k in range(OUT_DIM):
            f = int(slot_flip[k])
            r = int(slot_row[k])
            if f == 1:
                continue  # derived (mirror) slot
            net.head.bias[int(bias_row[k])] = float(Bn[k])
            net.head.skip[r] = torch.from_numpy(Wn[k].astype(np.float32))
    return net


THROW_DEG = [0.0, 1.5, 3.2, 5.5, 8.5, 12.0, 16.5, 22.0, 29.0, 38.0, 50.0, 65.0, 85.0, 108.0, 132.0, 156.0,
             180.0, -156.0, -132.0, -108.0, -85.0, -65.0, -50.0, -38.0, -29.0, -22.0, -16.5, -12.0, -8.5, -5.5, -3.2, -1.5]


if __name__ == "__main__":
    torch.manual_seed(0)
    pol = Policy(512).eval()
    order, sign = mirror_tables()
    order = torch.as_tensor(order); sign = torch.as_tensor(sign)

    def mirror_x(x): return x[:, order] * sign
    def mirror_y(y):
        out = torch.empty_like(y)
        out[:, 0] = y[:, 0]
        out[:, 17:22] = y[:, 17:22]
        for (lo, hi), n in OUT_PAIRS:
            for k in range(n):
                out[:, lo + k] = y[:, lo + (n - k) % n]
        return out

    x = torch.randn(8, 256) * 2
    y1, _ = pol(x)
    y2, _ = pol(mirror_x(x))
    err = (y2 - mirror_y(y1)).abs().max().item()
    print("mirror equivariance max abs error:", err)
    assert err < 1e-5, err
    print("stored params:", sum(p.numel() for p in pol.parameters()))
