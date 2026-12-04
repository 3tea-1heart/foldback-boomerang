"""Vary how much prior score the long-range route planner gets in the tactical search."""
from pathlib import Path
import argparse

p=argparse.ArgumentParser()
p.add_argument("source",type=Path)
p.add_argument("destination",type=Path)
p.add_argument("prior",type=int)
args=p.parse_args()
source=args.source.read_text(encoding="utf8")
for fragment in ("consider(c,750.0*.36/(1+i))","consider(primary,750.0)"):
    assert source.count(fragment)==1
    source=source.replace(fragment,fragment.replace("750.0",f"{args.prior}.0"))
args.destination.write_text(source,encoding="utf8",newline="\n")
