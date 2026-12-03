"""Recalculate paired tournament scores and verify both published source files."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
metadata = json.loads((ROOT / "experiments/metadata.json").read_text(encoding="utf-8"))

for name, path in metadata["source_files"].items():
    source = (ROOT / path).read_text(encoding="utf-8")
    actual = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if actual != metadata["sha256_lf"][name]:
        raise SystemExit(f"Source SHA-256 mismatch: {name}")

by_fixture = defaultdict(dict)
with (ROOT / "experiments/holdout.csv").open(encoding="utf-8", newline="") as handle:
    for row in csv.DictReader(handle):
        seat, winner = int(row["seat"]), int(row["winner"])
        if seat not in (0, 1) or winner not in (-1, 0, 1):
            raise SystemExit("Invalid seat or winner")
        key = (row["opponent"], row["map"], int(row["seed"]), seat)
        label = row["version"]
        if label in by_fixture[key]:
            raise SystemExit(f"Duplicate result: {key} {label}")
        by_fixture[key][label] = 0.5 if winner == -1 else float(winner == seat)

expected = {(op, m, seed, side) for op in metadata["opponents"]
            for m in metadata["maps"] for seed in metadata["holdout_seeds"]
            for side in (0, 1)}
if set(by_fixture) != expected:
    raise SystemExit("Missing or extra fixtures")

scores = defaultdict(lambda: [0., 0., 0])
for key, result in by_fixture.items():
    if set(result) != {"v4", "v5"}:
        raise SystemExit(f"Both versions required: {key}")
    score = scores[key[0]]
    score[0] += result["v4"]
    score[1] += result["v5"]
    score[2] += 1
for name, (old, new, games) in sorted(scores.items()):
    print(f"{name:<16} v4 {old:5.1f}   v5 {new:5.1f}   games per version {games}")
print(f"TOTAL            v4 {sum(x[0] for x in scores.values()):5.1f}   "
      f"v5 {sum(x[1] for x in scores.values()):5.1f}   games per version {len(expected)}")
