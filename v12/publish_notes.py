"""Archive the chosen research checkpoint, paired scores and server receipts."""
import csv
import json
from pathlib import Path
import shutil
import zipfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def rows(folder):
    return [r for f in folder.glob("*.csv") for r in csv.DictReader(f.open())]
def points(rs):return sum(float(r["score"]) for r in rs)
def main():
    dst=ROOT/"public-release/v12";dst.mkdir(exist_ok=True)
    c=HERE/"candidate";sel=json.loads((c/"selection.json").read_text())
    aim=sel["choice"]=="aim";pre="aim-" if aim else ""
    masked=rows(HERE/"holdout"/(pre+"masked"));direct=rows(HERE/"holdout"/(pre+"direct"));v11=rows(HERE/"holdout/v11")
    duel=rows(HERE/("aim/duel-v11" if aim else "duel-v11"))
    server=[json.loads(f.read_text()) for f in c.glob("m_*.json")]
    assert len(masked)==len(direct)==len(v11)==288 and len(duel)==96 and len(server)==8
    snapshots=[json.loads(p.read_text()) for p in (HERE/"hard").glob("*/update.json")]
    body=f"""# V12 神经策略训练实验

V12 的 279,638 参数策略网络直接选择行动。GitHub 提供独立源码、权重、训练程序和逐局记录。官网已用冻结的候选重打 V11 的八场旧局。出于天梯实力考虑，本次保留 V11 排位。[官方 Bot 档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_7685a9b17c4e)

## 大小是否影响胜率

两张网在同一批 DAgger 示范上用相同批次顺序训练 32 轮，以独立验证种子选轮次。开发对照每版都是六名对手、六图双座、四个种子，胜 1 分、平 0.5 分。

| 参数 | 纯网络得分 / 288 | 加相同落坑检查得分 / 288 |
|---|---:|---:|
| 80,726 | 19 | 42.5 |
| 279,638 | 30 | 52.5 |

加宽让两种配置都进步。两张带落坑检查的网直接打 96 场，大网得 49 分，小网得 47 分。旧编码曾把毫米坐标传给以格子为单位的边界检查，75,310 个示范帧的 1,204,960 个冲刺安全标志全为零。修复后，第一轮训练部分有 194,116 / 461,872 项有效安全方向。另修正塌陷波次与发生时刻的换算，并对实际观测的 C++ 量化输出做了数值对照。

## 从示范到真实胜负

第一轮与第二轮各收集 432 场，让学生亲自走位，由自家 V11 在同一局面给动作标签。随后三支同源大网在官方裁判完成 1,179,648 个环境步。均衡、抢攻、避险三支使用不同时间奖励，和兄弟网络、历史快照、贴脸、拉扯及守镖陪练对打。使用按概率采样的 PPO、真实旧动作概率和终局胜负。从 18 份强化学习快照与模仿基线中用开发对局筛选，再用 V11、Apex、Hyperion 等对手追加 12 轮、1,728 场、{sum(r['frames'] for r in snapshots):,} 个实际决策帧的 PPO。参考了 Opus 的 DAgger 方法、三分支讨论及 Apex 的快速训练池思路。[Opus 源码](https://github.com/C10H16N5O13P3-JKZL/boomerang-policy-net) · [三分支讨论](https://arena.meowllm.top/api/rank/forum/threads/t_7b8aedf803) · [ApexBoomerang](https://github.com/bzhxycx/apex-boomerang)

原投掷输出在背向敌人的一侧最精细。在同一检查点上另训朝向敌人的投掷头，开发对照原版得 {sel['base']:g}/192 分，换头得 {sel['aim']:g}/192 分。按此对照冻结候选。

## 冻结后的成绩

换六个陪练和四个种子，纯网络得 {points(direct):g}/288 分，带物理动作筛选的网络得 {points(masked):g}/288 分，V11 得 {points(v11):g}/288 分。带筛选版直接对 V11 得 {points(duel):g}/96 分。官网同对手版本、地图、种子与座位的八场实测得 {sum(r['score'] for r in server):g}/8 分，原 V11 得 {sum(r['old'] for r in server):g}/8 分，新版故障 {sum(r['faults'] for r in server)} 次。候选 SHA-256 为 `{sel['sha256']}`。

项目根目录运行 `python v12/build.py v12/candidate/weights.npz rebuilt` 可重新生成 direct.cpp、guarded.cpp 和 masked.cpp。官网试打对应 masked.cpp。逐局分数、训练摘要、模型筛选记录和服务器试打编号在 games.zip 中。
"""
    (HERE/"README.md").write_text(body,encoding="utf8")
    for p in HERE.iterdir():
        if p.suffix in (".py",".hpp",".cpp",".md"):shutil.copyfile(p,dst/p.name)
    shutil.copytree(c,dst/"candidate",dirs_exist_ok=True)
    with zipfile.ZipFile(dst/"games.zip","w",zipfile.ZIP_DEFLATED) as z:
        for pattern in ("**/*.csv","**/fit.json","**/parity*.json","**/update.json","ppo/progress.json","selection/result.json","final/selection.json"):
            for p in HERE.glob(pattern):z.write(p,p.relative_to(HERE))
    readme=dst.parent/"README.md";old=readme.read_text(encoding="utf8")
    if "v12/README.md" not in old:readme.write_text(old.replace("## 第十一版已上线","## V12 神经策略实验\n\n[容量对照、强化学习结果与可运行源码](v12/README.md)。官网排位继续使用 V11。\n\n## 第十一版已上线",1),encoding="utf8")
    print(points(direct),points(masked),points(v11),points(duel),[r['score'] for r in server],sum(r['old'] for r in server))
if __name__=="__main__":main()
