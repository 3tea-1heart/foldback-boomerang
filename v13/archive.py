"""Package the independently reproducible frozen actor and its measured local/server results."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

H=Path(__file__).resolve().parent
def games(d):
    return [r for p in sorted(d.glob("*.csv")) for r in csv.DictReader(p.open())]
def score(rows):
    return sum(float(r["score"]) for r in rows)
def main():
    c=H/"candidate";sel=json.loads((c/"selection.json").read_text())
    sources=[("V13 完整",H/"blind/player"),("V13 取消方向筛选",H/"blind/direct"),
             ("V12",H/"controls/v12"),("V11",H/"controls/v11")]
    table=[];results={}
    for label,d in sources:
        rows=games(d);assert len(rows)==216
        vals=[float(r["score"]) for r in rows];results[label]=score(rows)
        table.append(f"| {label} | {vals.count(1)} | {vals.count(.5)} | {vals.count(0)} | {score(rows):g} |")
    server=[json.loads(p.read_text()) for p in sorted(c.glob("m_*.json"))]
    assert len(server)==8 and len(games(H/"duel"))==96
    duels={p.stem:score(list(csv.DictReader(p.open()))) for p in (H/"duel").glob("*.csv")}
    sf=sum(r["score"] for r in server);old=sum(r["old"] for r in server);faults=sum(r["faults"] for r in server)
    section="## 冻结后的结果"
    md=(H/"README.md").read_text(encoding="utf8").split(section)[0].rstrip()
    extra=f"\n\n{section}\n\n候选为 {sel['winner']}，开发对照得 {sel['dev'][sel['winner']]:g}/96 分。下面六位对手均未进入 V13 的采样、调参或检查点筛选。每款使用相同六张地图、三个种子及双方座位。\n\n| 策略 | 胜 | 平 | 负 | 积分 / 216 |\n|---|---:|---:|---:|---:|\n"+'\n'.join(table)
    extra+=f"\n\n直接交手 V13 对 V11 得 {duels['v11']:g}/48 分，对 V12 得 {duels['v12']:g}/48 分。另在官网按原对手版本、地图、种子和座位复赛，V13 得 {sf:g}/8 分，原 V11 得 {old:g}/8 分，新版累计 {faults} 次故障。源码 SHA-256 为 `{sel['sha256']}`。\n"
    dst=H.parent/"public-release/v13";dst.mkdir(exist_ok=True)
    (H/"README.md").write_text(md+extra,encoding="utf8")
    for p in H.iterdir():
        if p.suffix in {".cpp",".hpp",".py",".md",".json"}:shutil.copyfile(p,dst/p.name)
    shutil.copytree(c,dst/"candidate",dirs_exist_ok=True)
    with zipfile.ZipFile(dst/"games.zip","w",zipfile.ZIP_DEFLATED) as z:
        for pattern in ("**/*.csv","**/fit.json","league/*.json"):
            for p in sorted(H.glob(pattern)):z.write(p,p.relative_to(H))
    rd=dst.parent/"README.md";txt=rd.read_text(encoding="utf8")
    if "v13/README.md" not in txt:
        idx=txt.index("## V12");txt=txt[:idx]+"## V13 神经策略\n\n[强手示范、三分支联赛、完整源码和官网复赛结果](v13/README.md)\n\n"+txt[idx:]
        rd.write_text(txt,encoding="utf8")
    print(results,duels,{"server":sf,"original":old,"faults":faults},flush=True)
if __name__=="__main__":main()
