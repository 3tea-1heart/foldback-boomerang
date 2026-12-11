"""Build a DynGRU checkpoint from a static SFT checkpoint (gate=0, GRU random).

This is the P3 hot-start: the static trunk is V16 SFT, the GRU is randomly
initialised but gated to zero, so the exported player must behave exactly like
the static SFT baseline until training moves the gate.
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from net_dyn import DynPolicy  # noqa: E402

STATIC_KEYS = ("l1.core", "l1.bias", "n1.gamma", "n1.beta", "l2.core", "l2.bias",
               "n2.gamma", "n2.beta", "head.row", "head.bias", "head.skip")


def build(sft_path: Path, out_path: Path, width: int = 832, seed: int = 0):
    torch.manual_seed(seed)
    sft = dict(np.load(sft_path))
    pol = DynPolicy(width)
    sd = {k: torch.from_numpy(np.asarray(sft[k])) for k in STATIC_KEYS if k in sft}
    missing, unexpected = pol.static.load_state_dict(sd, strict=False)
    assert not [k for k in missing if k in STATIC_KEYS], missing
    state = {k: v.detach().cpu().numpy() for k, v in pol.static.state_dict().items() if k in STATIC_KEYS}
    state["dyn_W_ih"] = pol.dyn_gru.W_ih.detach().cpu().numpy()
    state["dyn_W_hh"] = pol.dyn_gru.W_hh.detach().cpu().numpy()
    state["dyn_b_ih"] = pol.dyn_gru.b_ih.detach().cpu().numpy()
    state["dyn_b_hh"] = pol.dyn_gru.b_hh.detach().cpu().numpy()
    state["dyn_proj_w"] = pol.dyn_proj.weight.detach().cpu().numpy()
    state["dyn_proj_b"] = pol.dyn_proj.bias.detach().cpu().numpy()
    state["dyn_gate"] = pol.dyn_gate.detach().cpu().numpy()
    state["mean"] = np.asarray(sft["mean"], dtype="f4")
    state["inv"] = np.asarray(sft["inv"], dtype="f4")
    np.savez_compressed(out_path, **state)
    print(f"saved {out_path} gate={float(pol.dyn_gate):.3f} keys={len(state)}")
    return out_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", type=Path, default=ROOT / "v16/sft/weights.npz")
    ap.add_argument("--out", type=Path, default=HERE / "dyn_init.npz")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.sft, a.out, a.width, a.seed)
