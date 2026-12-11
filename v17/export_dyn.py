"""Export a DynGRU checkpoint as a standalone C++17 player.

Static trunk + readout are exported exactly like v17/export.py. On top we append
the GRU cell (W_ih/W_hh/b_ih/b_hh), the correction projection and the scalar
gate. The C++ side keeps a persistent hidden state per game and resets it on a
new episode.

Checkpoint keys: static_* (l1.core ... head.skip) plus dyn_W_ih / dyn_W_hh /
dyn_b_ih / dyn_b_hh / dyn_proj_w / dyn_proj_b / dyn_gate.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "v12"))
from net import mirror_tables, readout_tables  # noqa: E402
from build import corrected_header  # noqa: E402


def masks():
    return (ROOT / "v12/masks.hpp").read_text(encoding="utf8").replace(
        "double rad=phi+v8::THROW_DEG", "double rad=phi+v8::PI+v8::THROW_DEG")


def quantize_rows(w):
    w = np.asarray(w, dtype="f4")
    scale = np.maximum(np.max(np.abs(w), axis=1), 1e-9) / 127.0
    q = np.rint(w / scale[:, None]).clip(-127, 127).astype("i1")
    return q, scale.astype("<f4")


def _value_to_char(v):
    cp = 0x800 + v
    if cp >= 0xD800:
        cp += 0x800
    return chr(cp)


def pack(blob):
    chars = []
    acc = 0
    nbits = 0
    for byte in blob:
        acc = (acc << 8) | int(byte)
        nbits += 8
        while nbits >= 20:
            nbits -= 20
            chars.append(_value_to_char((acc >> nbits) & 0xFFFFF))
            acc &= (1 << nbits) - 1
    if nbits:
        chars.append(_value_to_char((acc << (20 - nbits)) & 0xFFFFF))
    return "".join(chars)


def cpp_array(values, dtype):
    if dtype in ("u1", "i1"):
        return ",".join(str(int(v)) for v in values)
    return ",".join(format(float(v), ".9g") for v in values)


def _get(p, key):
    if key in p:
        return p[key]
    if "static." + key in p:
        return p["static." + key]
    raise KeyError(key)


def export(weights, dest, style=-1, masked=True):
    p = np.load(weights, allow_pickle=False)
    m = _get(p, "l1.core").shape[0]
    width = 2 * m
    nrows = _get(p, "head.row").shape[0]
    order, sign = mirror_tables()
    slot_row, slot_flip, bias_row, r = readout_tables()
    assert r == nrows

    blob = bytearray()
    for key in ("l1", "l2"):
        q, s = quantize_rows(_get(p, f"{key}.core"))
        blob.extend(q.tobytes()); blob.extend(s.tobytes())
        blob.extend(_get(p, f"{key}.bias").astype("<f4").tobytes())
        ln = "n1" if key == "l1" else "n2"
        blob.extend(_get(p, f"{ln}.gamma").astype("<f4").tobytes())
        blob.extend(_get(p, f"{ln}.beta").astype("<f4").tobytes())
    qr, sr = quantize_rows(_get(p, "head.row"))
    blob.extend(qr.tobytes()); blob.extend(sr.tobytes())
    blob.extend(_get(p, "head.bias").astype("<f4").tobytes())
    qk, sk = quantize_rows(_get(p, "head.skip"))
    blob.extend(qk.tobytes()); blob.extend(sk.tobytes())

    # ---- GRU addition ----
    dyn_in = p["dyn_W_ih"].shape[1]
    dyn_hid = p["dyn_W_ih"].shape[0] // 3
    for key in ("dyn_W_ih", "dyn_W_hh"):
        q, s = quantize_rows(p[key])
        blob.extend(q.tobytes()); blob.extend(s.tobytes())
    blob.extend(p["dyn_b_ih"].astype("<f4").tobytes())
    blob.extend(p["dyn_b_hh"].astype("<f4").tobytes())
    qp, sp = quantize_rows(p["dyn_proj_w"])
    blob.extend(qp.tobytes()); blob.extend(sp.tobytes())
    blob.extend(p["dyn_proj_b"].astype("<f4").tobytes())
    blob.extend(p["dyn_gate"].astype("<f4").tobytes())

    packed = pack(blob)
    template = (HERE / "actor_dyn.hpp").read_text(encoding="utf8")
    values = {
        "WIDTH": str(width), "NROWS": str(nrows), "STYLE": str(style),
        "FLOOR_MASK": str(masked).lower(), "PACK": packed,
        "DYN_IN": str(dyn_in), "DYN_HID": str(dyn_hid),
        "ORDER": cpp_array(order, "u1"), "SIGN": cpp_array(sign, "i1"),
        "SLOT_ROW": cpp_array(slot_row, "u1"), "SLOT_FLIP": cpp_array(slot_flip, "u1"),
        "BIAS_ROW": cpp_array(bias_row, "u1"),
        "MEAN": cpp_array(p["mean"], "f4"), "INV": cpp_array(p["inv"], "f4"),
    }
    for k, v in values.items():
        template = template.replace("/* " + k + " */", v)
    head = ('#include "dart.hpp"\n#include <algorithm>\n#include <array>\n#include <cmath>\n'
            '#include <cstring>\n#include <queue>\n#include <vector>\n'
            '#if defined(__SSE2__)\n#include <emmintrin.h>\n#endif\n')
    src = head + corrected_header() + (ROOT / "v13/physics.hpp").read_text(encoding="utf8") + masks() + template
    if len(src) > 262144 or len(src.encode("utf8")) > 1048576:
        raise ValueError(f"Submission too large: {len(src)} chars / {len(src.encode('utf8'))} bytes")
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(src, encoding="utf8", newline="\n")
    return {"chars": len(src), "bytes": len(src.encode("utf8")), "weight_bytes": len(blob)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--style", type=int, choices=(-1, 0, 1, 2), default=-1)
    ap.add_argument("--direct", action="store_true")
    a = ap.parse_args()
    print(export(a.weights, a.output, a.style, not a.direct), flush=True)
