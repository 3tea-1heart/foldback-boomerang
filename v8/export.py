"""Export a trained PolicyNet to a self-contained player_v8.cpp:
INT8 row-wise quantized weights packed 16-bit/codepoint into a raw string,
plus the V8 feature extractor, inference code and deterministic guards.
"""
import argparse
import math
import pathlib
import re

import numpy as np
import torch

from net import FEAT_DIM, OUT_DIM, PolicyNet

ROOT = pathlib.Path(__file__).resolve().parent


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def quantize_layer(w: np.ndarray, b: np.ndarray):
    """Row-wise symmetric INT8; returns (wq int8[N,M], scale fp16[N], bias fp32[N])."""
    n = w.shape[0]
    scale = np.zeros(n, dtype=np.float32)
    wq = np.zeros_like(w, dtype=np.int8)
    for r in range(n):
        s = np.abs(w[r]).max() / 127.0
        if s < 1e-9:
            s = 1.0
        scale[r] = s
        wq[r] = np.clip(np.round(w[r] / s), -127, 127).astype(np.int8)
    return wq, scale.astype(np.float16), b.astype(np.float32)


def pack_19bit(blob: bytes) -> str:
    """Pack 19 bits per codepoint U+10000..U+8FFFF (4-byte UTF-8)."""
    out = []
    buf = 0
    nbits = 0
    for b in blob:
        buf |= b << nbits
        nbits += 8
        while nbits >= 19:
            out.append(chr(0x10000 + (buf & 0x7FFFF)))
            buf >>= 19
            nbits -= 19
    if nbits:
        out.append(chr(0x10000 + (buf & 0x7FFFF)))
    return "".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="ckpt_sft.pt")
    parser.add_argument("--out", default="player_v8.cpp")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PolicyNet(args.hidden, args.layers)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    # ---- extract layers in deployment order ----
    blocks = [blk for blk in model.blocks]
    head = model.head
    layers_w, layers_b, layers_s = [], [], []
    shapes = []
    for blk in blocks:
        w = blk.weight.detach().cpu().numpy().astype(np.float32)
        b = blk.bias.detach().cpu().numpy().astype(np.float32)
        wq, s, bf = quantize_layer(w, b)
        layers_w.append(wq); layers_b.append(bf); layers_s.append(s)
        shapes.append((w.shape[1], w.shape[0]))
    w = head.weight.detach().cpu().numpy().astype(np.float32)
    b = head.bias.detach().cpu().numpy().astype(np.float32)
    wq, s, bf = quantize_layer(w, b)
    layers_w.append(wq); layers_b.append(bf); layers_s.append(s)
    shapes.append((w.shape[1], w.shape[0]))

    # ---- serialize ----
    blob = bytearray()
    # header: magic + n layers + (in,out) per layer
    blob += b"V8N1"
    blob += bytes([len(layers_w)])
    for (i, o) in shapes:
        blob += i.to_bytes(4, "little") + o.to_bytes(4, "little")
    for wq in layers_w:
        blob += wq.astype(np.int8).tobytes()
    for bf in layers_b:
        blob += bf.tobytes()
    for s in layers_s:
        blob += s.tobytes()
    if len(blob) % 2:
        blob += b"\x00"
    packed = pack_19bit(bytes(blob))
    total_params = sum(w.size for w in layers_w)
    print(f"params {total_params}, blob {len(blob)} bytes, packed {len(packed)} codepoints")
    (ROOT / "weights_blob.bin").write_bytes(bytes(blob))

    # ---- assemble source ----
    features_src = strip_comments((ROOT / "features.hpp").read_text(encoding="utf-8"))
    features_src = features_src.replace("#pragma once", "// V8 features (auto-generated from features.hpp)")

    runtime_src = (ROOT / "runtime.hpp.tpl").read_text(encoding="utf-8")

    weights_decl = f'static constexpr const char WEIGHTS[] = R"V8W({packed})V8W";\nstatic constexpr size_t WEIGHTS_LEN = {len(packed)};\n'

    source = (
        "// V8: policy network + physics features + guards. Built by v8/export.py.\n"
        "// MIT License (c) 2026 this project.\n"
        '#include "dart.hpp"\n'
        "#include <algorithm>\n#include <array>\n#include <cmath>\n#include <cstdint>\n"
        "#include <cstring>\n#include <fstream>\n#include <limits>\n#include <memory>\n"
        "#include <queue>\n#include <sstream>\n#include <vector>\n"
        "using namespace dart;\n"
        "using std::array;\nusing std::vector;\n"
        + features_src + "\n"
        + "namespace v8net {\nconstexpr int FEAT_DIM = 256;\nconstexpr int OUT_DIM = 92;\n"
        + "constexpr int N_MOVE = 17;\nconstexpr int N_ACT = 5;\nconstexpr int N_THROW = 32;\nconstexpr int N_AIM = 16;\n}\n"
        + weights_decl
        + runtime_src
        + "\nDART_MAIN(V8Bot)\n"
    )
    (ROOT / args.out).write_text(source, encoding="utf-8")
    print("wrote", args.out, "chars:", len(source))


if __name__ == "__main__":
    main()
