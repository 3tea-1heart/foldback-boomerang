"""Keep additional opponent implementations outside the submitted player."""
import base64
import hashlib
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
REV = "bc668b11e3f3b56e8c45d9016e6843b691b54bfd"
BOTS = {"astral": "yvesooi09__astra-solo", "hunyuan": "rustsnowsu__hunyuan-boomerang",
        "glm": "yunxiu0621__glm-boomerang", "neon": "lushangyi99-boop__neon-boomerang"}

def fetch(slug):
    url = f"https://api.github.com/repos/chen-006/meow-ai-arena/contents/community/boomerang/{slug}/bot.cpp?ref={REV}"
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "boomerang-sparring"}), timeout=20) as response:
                data = json.load(response)
            raw = base64.b64decode(data["content"])
            if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() != data["sha"]:
                raise ValueError(f"Git blob mismatch for {slug}")
            return raw, data["sha"]
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

if __name__ == "__main__":
    pool = {}
    for name, slug in BOTS.items():
        raw, blob = fetch(slug)
        dest = HERE.parent / "downloads/community-v11" / name
        dest.mkdir(exist_ok=True, parents=True)
        (dest / "bot.cpp").write_bytes(raw)
        pool[name] = dict(slug=slug, commit=REV, blob=blob, sha256=hashlib.sha256(raw).hexdigest())
        print(name, len(raw), flush=True)
    (HERE / "pool.json").write_text(json.dumps(pool, indent=2))
