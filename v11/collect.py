"""Sample our own ladder matches across maps and both outcomes, once per match."""
import collections
import gzip
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kit"))
import rank_cli

BOT = "b_7685a9b17c4e"
VERSIONS = {"v9": "v_20695fbf36ae", "v10": "v_bb77e7853430"}


def get(path, raw=False):
    for attempt in range(3):
        time.sleep(.56)
        try:
            return rank_cli.call("GET", path, raw=raw, auth=False)
        except (OSError, SystemExit):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    cache = HERE / "private-replays"
    cache.mkdir(exist_ok=True)
    manifest = HERE / "matches.json"
    if not manifest.exists():
        dossier = get(f"/api/rank/bots/{BOT}?include_source=0&include_snapshots=0")
        (HERE / "ladder-start.json").write_text(json.dumps(
            {"rank": dossier["rank"], "rating": dossier["rating"], "versions": dossier["versions"][:3]},
            ensure_ascii=False, indent=2), encoding="utf8")
        records = {}
        for name, version in VERSIONS.items():
            for page in range(1, 9):
                data = get(f"/api/rank/matches?version_id={version}&page_size=100&page={page}")
                for m in data["matches"]:
                    seats = m["seats"]
                    own = next(s for s in seats if s["bot_id"] == BOT and s["version_id"] == version)
                    seat = own["seat"]
                    foe = seats[1-seat]
                    records[m["match_id"]] = dict(version=name, seat=seat, foe=foe["bot_id"],
                        foe_version=foe["version_id"], map=m["map_id"], seed=m["seed"],
                        steps=m["steps"], winner=m["winner_seat"], faults=own["faults_count"],
                        score=own["score"], available=m["replay_available"])
                if not data["has_more"]:
                    break
        manifest.write_text(json.dumps(records, indent=1), encoding="utf8")
    records = json.loads(manifest.read_text())
    strata = collections.defaultdict(list)
    for mid, r in sorted(records.items()):
        if r["available"] and not r["faults"] and r["winner"] >= 0:
            strata[r["version"],r["map"],r["winner"]==r["seat"]].append(mid)
    rng = random.Random(11031)
    chosen = []
    for group in strata.values():
        rng.shuffle(group)
        chosen.extend(group[:10])
    rng.shuffle(chosen)
    (HERE / "sample.json").write_text(json.dumps(chosen))
    for n, mid in enumerate(chosen, 1):
        dest = cache / (mid + ".txt.gz")
        if not dest.exists():
            blob = get(f"/api/rank/replays/{mid}.txt.gz", raw=True)
            plain = gzip.decompress(blob) if blob.startswith(b"\x1f\x8b") else blob
            if not plain.startswith(b"DART-REPLAY") or b"\nEND " not in plain:
                raise ValueError(mid)
            dest.write_bytes(gzip.compress(plain))
        if n % 30 == 0:
            print(f"{n}/{len(chosen)} own replays", flush=True)


if __name__ == "__main__":
    main()
