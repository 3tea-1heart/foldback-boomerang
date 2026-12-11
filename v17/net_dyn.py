"""V17 P3: DynGRU — zero-init residual-gated in-game memory.

Static Z2 trunk (v17/net.py Policy) plus a tiny hand-written single-step GRU.
The GRU reads 24 visible time-series features and injects a correction through
`tanh(dyn_gate) * proj(h)`. `dyn_gate` is zero-initialised, so at step 0 the
network is EXACTLY the static SFT base (hot start, no drift) — the same recipe
that gave DynGRU +153.6 Elo on the ladder.

Deployment: the GRU cell is translated 1:1 into C++ (linear gates only). With
gate=0 the exported player must reproduce the static baseline frame-by-frame.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from net import Policy, OUT_DIM, OBS_DIM, mirror_tables, readout_tables  # noqa: E402

DYN_IN = 24      # visible time-series features fed to the GRU (first 24 of 256)
DYN_HID = 32     # GRU hidden width


class DynGRUCell(nn.Module):
    """Single-step GRU built from linear layers only (exportable to C++)."""

    def __init__(self, in_dim: int = DYN_IN, hid_dim: int = DYN_HID):
        super().__init__()
        self.hid_dim = hid_dim
        self.W_ih = nn.Parameter(torch.empty(3 * hid_dim, in_dim))
        self.W_hh = nn.Parameter(torch.empty(3 * hid_dim, hid_dim))
        self.b_ih = nn.Parameter(torch.zeros(3 * hid_dim))
        self.b_hh = nn.Parameter(torch.zeros(3 * hid_dim))
        nn.init.xavier_uniform_(self.W_ih)
        nn.init.xavier_uniform_(self.W_hh)

    def forward(self, x, h):
        gi = F.linear(x, self.W_ih, self.b_ih)      # (B, 3H)
        gh = F.linear(h, self.W_hh, self.b_hh)      # (B, 3H)
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h

    def init_state(self, batch: int, device=None):
        return torch.zeros(batch, self.hid_dim, device=device)


class DynPolicy(nn.Module):
    """Static Z2 policy + zero-init residual-gated GRU memory."""

    def __init__(self, width: int = 832, dyn_in: int = DYN_IN, dyn_hid: int = DYN_HID):
        super().__init__()
        self.width = width
        self.static = Policy(width)
        self.dyn_gru = DynGRUCell(dyn_in, dyn_hid)
        self.dyn_proj = nn.Linear(dyn_hid, OUT_DIM)
        # V17 P3: zero-init the PROJECTION (so step 0 == static exactly) but keep
        # the gate non-zero. With gate=0 both proj and GRU receive zero gradient
        # (tanh(0)=0), so the whole branch would never learn.
        nn.init.zeros_(self.dyn_proj.weight)
        nn.init.zeros_(self.dyn_proj.bias)
        self.dyn_gate = nn.Parameter(torch.tensor([0.1]))

    # -------- convenience -------------------------------------------------
    def init_state(self, batch: int, device=None):
        return self.dyn_gru.init_state(batch, device)

    def forward(self, x, h):
        logits_s, trunk = self.static(x)
        dyn_feat = x[:, :DYN_IN]
        h_new = self.dyn_gru(dyn_feat, h)
        gate = torch.tanh(self.dyn_gate)
        logits = logits_s + gate * self.dyn_proj(h_new)
        return logits, h_new, trunk

    # -------- static-only weights for export ------------------------------
    def static_state(self):
        return {k: v for k, v in self.static.state_dict().items()}


class AuxOppHead(nn.Module):
    """Training-only: predict opponent displacement / action from h_t (stripped at export)."""

    def __init__(self, hid: int = DYN_HID):
        super().__init__()
        self.pos = nn.Linear(hid, 2)
        self.act = nn.Linear(hid, 5)

    def forward(self, h):
        return self.pos(h), self.act(h)


if __name__ == "__main__":
    torch.manual_seed(0)
    pol = DynPolicy(832).eval()
    h0 = pol.init_state(8)
    x = torch.randn(8, 256) * 2
    with torch.no_grad():
        # step 0: proj=0 -> DynPolicy logits must equal the static policy exactly
        y_dyn, h1, _ = pol(x, h0)
        y_static, _ = pol.static(x)
        err0 = (y_dyn - y_static).abs().max().item()
        print(f"step0 proj=0 dyn-vs-static max abs err: {err0:.2e}")
        assert err0 < 1e-6, err0
        # with a non-zero projection and gate the correction must be active
        torch.nn.init.normal_(pol.dyn_proj.weight, std=0.02)
        y_dyn2, h2, _ = pol(x, h0)
        diff = (y_dyn2 - y_static).abs().max().item()
        print(f"proj!=0 gate=0.1 delta: {diff:.4f} (should be > 0)")
        assert diff > 1e-3
    print("stored params:", sum(p.numel() for p in pol.parameters()))
    print("OK")
