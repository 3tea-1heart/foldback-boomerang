"""Download pinned, author-published community sparring bots and verify Git blob hashes."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
import time

HERE=Path(__file__).resolve().parent
REV="bc668b11e3f3b56e8c45d9016e6843b691b54bfd"
REPO="https://api.github.com/repos/chen-006/meow-ai-arena"
BOTS={"vortex":"mattewsx__neon-vortex","undertow":"saner123321__undertow",
      "riptide":"zzhou23__riptide","sword":"assdbdbdgghyu-alt__sword",
      "xiaobai":"dreamshome__xiaobai","spin":"jasonczh4__spin-hunter",
      "neonml":"luered970904-dev__neon-ml","arc":"bzteq__return-arc"}

def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url,headers={"User-Agent":"boomerang-sparring-client"}),timeout=20) as r: return r.read()
        except OSError:
            if attempt==2: raise
            time.sleep(1+attempt)

def main():
    directory=HERE.parent/"downloads/community-v10"
    directory.mkdir(exist_ok=True,parents=True)
    tree=json.loads(fetch(REPO+"/git/trees/"+REV+"?recursive=1"))["tree"]
    def save(entry):
        alias,slug=entry
        prefix="community/boomerang/"+slug+"/"
        files=[x for x in tree if x["path"].startswith(prefix) and x["path"].split("/")[-1] in ("bot.cpp","NOTES.md","meta.json")]
        dest=directory/alias; dest.mkdir(exist_ok=True)
        record={"slug":slug,"commit":REV}
        for item in files:
            name=item["path"].split("/")[-1]
            path=dest/name
            data=path.read_bytes() if path.exists() else b""
            def digest(data): return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            if digest(data)!=item["sha"]:
                data=base64.b64decode(json.loads(fetch(item["url"]))["content"])
                assert digest(data)==item["sha"]
                path.write_bytes(data)
            record[name]=hashlib.sha256(data).hexdigest()
        assert "bot.cpp" in record
        return alias,record
    with ThreadPoolExecutor(3) as pool: manifest=dict(pool.map(save,BOTS.items()))
    (HERE/"pool.json").write_text(json.dumps(manifest,indent=2))
    print("Verified",len(manifest),"community opponents")
if __name__=="__main__": main()
