"""V8 policy network: wide-shallow MLP over 256-dim physics features with
factorized heads. Shared between SFT training, PPO and the exporter."""
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 256
N_MOVE = 17
N_ACT = 5
N_THROW = 32
N_AIM = 16
N_OPP = 5
OUT_DIM = N_MOVE + N_ACT + N_THROW + N_AIM + N_AIM + N_OPP + 1  # 92

HEAD_MOVE = (0, N_MOVE)
HEAD_ACT = (N_MOVE, N_MOVE + N_ACT)
HEAD_THROW = (HEAD_ACT[1], HEAD_ACT[1] + N_THROW)
HEAD_MELEE = (HEAD_THROW[1], HEAD_THROW[1] + N_AIM)
HEAD_DASH = (HEAD_MELEE[1], HEAD_MELEE[1] + N_AIM)
HEAD_OPP = (HEAD_DASH[1], HEAD_DASH[1] + N_OPP)
HEAD_VALUE = (HEAD_OPP[1], HEAD_OPP[1] + 1)

MOVE_DEG = [k * 22.5 for k in range(16)]  # bin 1..16 -> degrees; bin 0 = stop


class PolicyNet(nn.Module):
    def __init__(self, hidden=512, layers=2):
        super().__init__()
        dims = [FEAT_DIM] + [hidden] * layers
        self.blocks = nn.ModuleList()
        for i in range(layers):
            self.blocks.append(nn.Linear(dims[i], dims[i + 1]))
        self.head = nn.Linear(dims[-1], OUT_DIM)
        self.hidden = hidden
        self.layers = layers

    def forward(self, x):
        h = x
        for blk in self.blocks:
            h = F.silu(blk(h))
        return self.head(h)

    @torch.no_grad()
    def logits_to_action(self, logits, me_st=None, me_cd=0, dart_st=None):
        """Deterministic argmax decode to (mx,my,act,ax,ay). Returns ints."""
        move_l = logits[..., HEAD_MOVE[0]:HEAD_MOVE[1]]
        act_l = logits[..., HEAD_ACT[0]:HEAD_ACT[1]]
        thr_l = logits[..., HEAD_THROW[0]:HEAD_THROW[1]]
        mel_l = logits[..., HEAD_MELEE[0]:HEAD_MELEE[1]]
        dash_l = logits[..., HEAD_DASH[0]:HEAD_DASH[1]]
        move = int(move_l.argmax(-1))
        act = int(act_l.argmax(-1))
        aim = 0
        if act == 1:
            aim = int(thr_l.argmax(-1))
        elif act in (2, 3):
            aim = int(mel_l.argmax(-1)) if act == 2 else int(dash_l.argmax(-1))
        return move, act, aim


def n_params(model):
    return sum(p.numel() for p in model.parameters())
