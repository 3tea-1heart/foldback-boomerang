"""Export the V16 Z2 policy as a standalone C++17 file.

int8 row quantization (98.2% argmax agreement) + 20-bit/char packing
(upgraded from V14/V15's 15-bit; payload budget 491KB -> 655KB). The trunk is
wide-and-shallow 2 layers (256 -> W -> W -> 86) + readout skip (physics prior).
"""
import argparse
from pathlib import Path
import sys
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
    """20 bit -> legal UTF-8 char (U+0800+, skipping the surrogate range)."""
    cp = 0x800 + v
    if cp >= 0xD800:
        cp += 0x800
    return chr(cp)


def pack(blob):
    """Byte stream -> one UTF-8 char per 20 bits (MSB-first)."""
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


def export(weights, dest, style=-1, masked=True):
    p = np.load(weights, allow_pickle=False)
    m = p["l1.core"].shape[0]
    width = 2 * m
    nrows = p["head.row"].shape[0]
    assert p["l2.core"].shape == (m, width)

    order, sign = mirror_tables()
    slot_row, slot_flip, bias_row, r = readout_tables()
    assert r == nrows

    blob = bytearray()
    # Interleaved order matching actor.hpp's read order:
    #   layer i -> core (i1) + scale (f4) + bias (f4) + gamma (f4) + beta (f4)
    for key in ("l1", "l2"):
        q, s = quantize_rows(p[f"{key}.core"])
        blob.extend(q.tobytes()); blob.extend(s.tobytes())
        blob.extend(p[f"{key}.bias"].astype("<f4").tobytes())
        ln = "n1" if key == "l1" else "n2"
        blob.extend(p[f"{ln}.gamma"].astype("<f4").tobytes())
        blob.extend(p[f"{ln}.beta"].astype("<f4").tobytes())
    qr, sr = quantize_rows(p["head.row"])
    blob.extend(qr.tobytes()); blob.extend(sr.tobytes())
    blob.extend(p["head.bias"].astype("<f4").tobytes())
    qk, sk = quantize_rows(p["head.skip"])
    blob.extend(qk.tobytes()); blob.extend(sk.tobytes())

    packed = pack(blob)
    template = (HERE / "actor.hpp").read_text(encoding="utf8")
    values = {
        "WIDTH": str(width), "NROWS": str(nrows), "STYLE": str(style),
        "FLOOR_MASK": str(masked).lower(), "PACK": packed,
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
