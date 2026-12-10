"""V14 Z2 mirror-symmetric policy network, privileged critic and aux heads (PyTorch).

The 1v1 game is exactly symmetric under reflection across the enemy->me line.
Z2Linear stores only the even rows of each hidden pair and derives the odd row
from the input mirror permutation: the stored int8 payload halves while the
runtime capacity doubles (704-wide trunk = 368K stored / 736K effective params).
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Mirror tables (identical to V13: keeps the V13 SFT dataset semantics).
# ---------------------------------------------------------------------------
def mirror_tables():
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
    """Input mirror for a paired hidden layer: swap the even half with the odd half.

    Materialized Z2 layers use a BLOCKED layout (first n/2 rows = even units,
    last n/2 rows = odd units), so the mirror acts by swapping halves.
    """
    return (np.arange(n) + n // 2) % n, np.ones(n, "f")


# Output head layout (same as V13): move 17 (stop + 16 dirs), act 5,
# throw aim 32, melee 16, dash 16.
OUT_PAIRS = [((1, 17), 16), ((22, 54), 32), ((54, 70), 16), ((70, 86), 16)]
OUT_SINGLES = [0, 17, 18, 19, 20, 21]


def readout_tables():
    """Build output-slot -> (stored row, orientation) tables.

    orientation: 0 = [u,v], 1 = [v,u], 2 = symmetric [(u+v)/2,(u+v)/2].
    """
    slot_row = np.zeros(86, "i")
    slot_flip = np.zeros(86, "i")
    bias_row = np.zeros(86, "i")
    r = 0
    for (lo, hi), n in OUT_PAIRS:
        for k in range(n):
            k2 = (n - k) % n
            if k2 == k:
                slot_row[lo + k], slot_flip[lo + k], bias_row[lo + k] = r, 2, r
                r += 1
            elif k2 > k:
                slot_row[lo + k], slot_flip[lo + k], bias_row[lo + k] = r, 0, r
                slot_row[lo + k2], slot_flip[lo + k2], bias_row[lo + k2] = r, 1, r
                r += 1
    for k in OUT_SINGLES:
        # Invariant outputs must depend only on the symmetric part: [half, half].
        slot_row[k], slot_flip[k], bias_row[k] = r, 2, r
        r += 1
    return slot_row, slot_flip, bias_row, r


class Z2Linear(nn.Module):
    """Linear layer n -> 2m whose output units form mirror pairs.

    Odd row j = even row j mirrored through the INPUT mirror (in_order, in_sign),
    so f(mirror(x)) == mirror(f(x)) exactly.
    """

    def __init__(self, n, m, in_order, in_sign):
        super().__init__()
        self.n, self.m = n, m
        self.register_buffer("in_order", torch.as_tensor(in_order, dtype=torch.long))
        self.register_buffer("in_sign", torch.as_tensor(in_sign))
        self.core = nn.Parameter(torch.empty(m, n))
        self.bias = nn.Parameter(torch.empty(m))
        nn.init.kaiming_uniform_(self.core, a=1.0)
        nn.init.zeros_(self.bias)

    def materialize(self):
        odd = self.core[:, self.in_order] * self.in_sign  # (m, n)
        w = torch.cat([self.core, odd], 0)                # (2m, n)
        return w, self.bias.repeat(2)

    def forward(self, x):
        w, b = self.materialize()
        return F.linear(x, w, b)


class Z2LayerNorm(nn.Module):
    """LayerNorm over the full paired vector; affine params shared per pair."""

    def __init__(self, m):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(m))
        self.beta = nn.Parameter(torch.zeros(m))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + 1e-5)
        return y * torch.cat([self.gamma, self.gamma], -1) + torch.cat([self.beta, self.beta], -1)


class Z2Readout(nn.Module):
    """Paired-hidden (2m) -> 86 logits with mirror-paired output bins."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        slot_row, slot_flip, bias_row, self.n_rows = readout_tables()
        self.register_buffer("slot_row", torch.as_tensor(slot_row))
        self.register_buffer("slot_flip", torch.as_tensor(slot_flip))
        self.register_buffer("bias_row", torch.as_tensor(bias_row))
        self.row = nn.Parameter(torch.empty(self.n_rows, 2 * m))
        self.bias = nn.Parameter(torch.zeros(self.n_rows))
        nn.init.kaiming_uniform_(self.row, a=1.0)

    def forward(self, h):
        u, v = self.row[:, :self.m], self.row[:, self.m:]
        half = (u + v) * 0.5
        w = torch.empty((86, 2 * self.m), device=h.device, dtype=h.dtype)
        flip0 = self.slot_flip == 0
        flip1 = self.slot_flip == 1
        flip2 = self.slot_flip == 2
        rows = self.slot_row
        w[flip0] = self.row[rows[flip0]]
        w[flip1] = torch.cat([v[rows[flip1]], u[rows[flip1]]], -1)
        w[flip2] = torch.cat([half[rows[flip2]], half[rows[flip2]]], -1)
        b = self.bias[self.bias_row]
        return F.linear(h, w, b)


class Policy(nn.Module):
    """256 -> 704 -> 704 -> 86 Z2 policy. Returns (logits, trunk h2)."""

    def __init__(self, width=704):
        super().__init__()
        m = width // 2
        assert width % 2 == 0
        self.width = width
        order, sign = mirror_tables()
        swap, psign = pair_swap(width)
        self.l1 = Z2Linear(256, m, order, sign)
        self.n1 = Z2LayerNorm(m)
        self.l2 = Z2Linear(width, m, swap, psign)
        self.n2 = Z2LayerNorm(m)
        self.head = Z2Readout(m)

    def forward(self, x):
        h = F.silu(self.n1(self.l1(x)))
        h = F.silu(self.n2(self.l2(h)))
        return self.head(h), h


class AuxHeads(nn.Module):
    """Training-only supervision heads on the trunk (stripped at export)."""

    def __init__(self, width=704):
        super().__init__()
        self.pos4 = nn.Linear(width, 2)   # opponent true rel pos (local) 4 ticks ahead
        self.act5 = nn.Linear(width, 5)   # opponent action 4 ticks ahead
        self.hit4 = nn.Linear(width, 1)   # I die within the next 4 ticks

    def forward(self, h):
        return self.pos4(h), self.act5(h), self.hit4(h)


class Critic(nn.Module):
    """Asymmetric privileged critic: 256 delayed obs + 64 zero-delay truth."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(320, 192), nn.Tanh(),
            nn.Linear(192, 192), nn.Tanh(),
            nn.Linear(192, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


if __name__ == "__main__":
    # Symmetry unit test: mirror(input) must yield mirror(logits) exactly.
    torch.manual_seed(0)
    pol = Policy(704)
    pol.eval()
    order, sign = mirror_tables()
    order = torch.as_tensor(order)
    sign = torch.as_tensor(sign)

    def mirror_x(x):
        return x[:, order] * sign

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
    h1 = torch.nn.functional.silu(pol.n1(pol.l1(x)))
    h1m = torch.nn.functional.silu(pol.n1(pol.l1(mirror_x(x))))
    hswap = (torch.arange(704) + 352) % 704
    err_h = (h1m - h1[:, hswap]).abs().max().item()
    print("hidden pair-swap max abs error:", err_h)
    assert err_h < 1e-5, err_h
    print("stored params:", sum(p.numel() for p in pol.parameters()))
    print("readout rows:", pol.head.n_rows)
