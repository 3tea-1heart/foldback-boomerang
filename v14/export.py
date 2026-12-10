"""Export the V14 Z2 mirror-symmetric policy as a standalone C++17 file.

Loads a frozen Z2 checkpoint (net.py Policy), quantizes the three stored core
matrices row-wise to int8, packs the byte stream at 15-bit/codepoint, and emits
a single player.cpp whose init() materializes the Z2 pairs and runs the dense
LayerNorm+SiLU forward. Identical encoder/masks/decide to V13.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "v12"))
from net import mirror_tables, readout_tables, OUT_PAIRS, OUT_SINGLES  # noqa: E402
from build import corrected_header  # noqa: E402


def masks():
    # Same toward-foe fix as V13: the throw label was collected as (aim-180).
    return (ROOT / "v12/masks.hpp").read_text(encoding="utf8").replace(
        "double rad=phi+v8::THROW_DEG", "double rad=phi+v8::PI+v8::THROW_DEG")


def quantize_rows(w):
    w = np.asarray(w, dtype="f4")
    scale = np.maximum(np.max(np.abs(w), axis=1), 1e-9) / 127.0
    q = np.rint(w / scale[:, None]).clip(-127, 127).astype("i1")
    return q, scale.astype("<f4")


def pack(blob):
    acc = bits = 0
    chars = []
    for v in blob:
        acc |= v << bits
        bits += 8
        if bits >= 15:
            chars.append(chr(0x3400 + (acc & 32767)))
            acc >>= 15
            bits -= 15
    if bits:
        chars.append(chr(0x3400 + acc))
    return "".join(chars)


def cpp_array(name, dtype, values):
    """Render a numpy 1-D array as a C++ constexpr initializer list."""
    if dtype == "u1":
        return ",".join(str(int(v)) for v in values)
    if dtype == "i1":
        return ",".join(str(int(v)) for v in values)
    return ",".join(format(float(v), ".9g") for v in values)


def export(weights, dest, style=-1, masked=True):
    p = np.load(weights, allow_pickle=False)
    assert p["l1.core"].shape == (m := p["l1.core"].shape[0], 256), "unexpected l1.core"
    width = 2 * m
    assert p["l2.core"].shape == (m, width), "unexpected l2.core"
    nrows = p["head.row"].shape[0]
    assert p["head.row"].shape == (nrows, width), "unexpected head.row"

    # --- mirror / readout tables -------------------------------------------------
    order, sign = mirror_tables()               # (256,), (256,)
    slot_row, slot_flip, bias_row, r = readout_tables()
    assert r == nrows, (r, nrows)

    # --- row-wise int8 quantization of the three stored cores -------------------
    q1, s1 = quantize_rows(p["l1.core"])          # (m,256), (m,)
    q2, s2 = quantize_rows(p["l2.core"])          # (m,width), (m,)
    q3, s3 = quantize_rows(p["head.row"])         # (nrows,width), (nrows,)

    # --- byte stream (order must match actor.hpp init) --------------------------
    blob = bytearray()
    blob.extend(q1.tobytes()); blob.extend(s1.tobytes()); blob.extend(p["l1.bias"].astype("<f4").tobytes())
    blob.extend(p["n1.gamma"].astype("<f4").tobytes()); blob.extend(p["n1.beta"].astype("<f4").tobytes())
    blob.extend(q2.tobytes()); blob.extend(s2.tobytes()); blob.extend(p["l2.bias"].astype("<f4").tobytes())
    blob.extend(p["n2.gamma"].astype("<f4").tobytes()); blob.extend(p["n2.beta"].astype("<f4").tobytes())
    blob.extend(q3.tobytes()); blob.extend(s3.tobytes()); blob.extend(p["head.bias"].astype("<f4").tobytes())

    packed = pack(blob)

    # --- assemble source --------------------------------------------------------
    template = (HERE / "actor.hpp").read_text(encoding="utf8")
    values = {
        "WIDTH": str(width), "NROWS": str(nrows), "STYLE": str(style),
        "FLOOR_MASK": str(masked).lower(), "PACK": packed,
        "ORDER": cpp_array("order", "u1", order), "SIGN": cpp_array("sign", "i1", sign),
        "SLOT_ROW": cpp_array("slot_row", "u1", slot_row),
        "SLOT_FLIP": cpp_array("slot_flip", "u1", slot_flip),
        "BIAS_ROW": cpp_array("bias_row", "u1", bias_row),
        "MEAN": cpp_array("mean", "f4", p["mean"]), "INV": cpp_array("inv", "f4", p["inv"]),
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
    return {"chars": len(src), "bytes": len(src.encode("utf8")), "stored_params": q1.size + q2.size + q3.size,
            "effective_params": width * 256 + width * width + 86 * width}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--style", type=int, choices=(-1, 0, 1, 2), default=-1)
    ap.add_argument("--direct", action="store_true")
    a = ap.parse_args()
    info = export(a.weights, a.output, a.style, not a.direct)
    print(info, flush=True)
