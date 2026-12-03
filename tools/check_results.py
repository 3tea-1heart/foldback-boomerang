"""Verify the source files and paired 1v1 scores recorded in a release."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--release", choices=("v5", "v6"), default="v6")
args = parser.parse_args()
data = root / "experiments"
if args.release == "v6":
    data = data / "v6"
metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
versions = tuple(metadata["source_files"])

for version, path in metadata["source_files"].items():
    source = (root / path).read_text(encoding="utf-8").encode()
    if hashlib.sha256(source).hexdigest() != metadata["sha256_lf"][version]:
        raise SystemExit(f"Source mismatch for {version}")

fixtures = set(product(versions, metadata["opponents"], metadata["maps"],
                       metadata["holdout_seeds"], (0, 1)))
scores = defaultdict(float)
counts = defaultdict(int)
metrics = defaultdict(lambda: [0, 0, 0])
with (data / "holdout.csv").open(encoding="utf-8", newline="") as handle:
    for row in csv.DictReader(handle):
        ver, op = row["version"], row["opponent"]
        seat, winner = int(row["seat"]), int(row["winner"])
        fixture = (ver, op, row["map"], int(row["seed"]), seat)
        if winner not in (-1, 0, 1) or fixture not in fixtures:
            raise SystemExit(f"Duplicate or invalid fixture: {fixture}")
        fixtures.remove(fixture)
        score = 0.5 if winner == -1 else float(seat == winner)
        if float(row["score"]) != score:
            raise SystemExit(f"Score mismatch: {fixture}")
        counts[ver] += 1
        scores[ver, op] += score
        if args.release == "v6":
            for index, field in enumerate(("recall_starts", "recall_completions", "death_channel")):
                metrics[ver][index] += int(row[field])
if fixtures:
    raise SystemExit(f"Missing {len(fixtures)} results")
for op in metadata["opponents"]:
    print(op, *(f"{ver}: {scores[ver, op]:g}" for ver in versions))
for ver in versions:
    total = sum(scores[ver, op] for op in metadata["opponents"])
    print(f"{ver} total {total:g}/{counts[ver]}")
    if args.release == "v6":
        print("  channel starts, completions, deaths:", *metrics[ver])
