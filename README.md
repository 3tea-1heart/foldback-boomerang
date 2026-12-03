# 折返线

回旋镖大作战 1v1 天梯的 C++17 Bot。对手的位置晚四步才看得见，折返线用一个自己训练的小网络推测他现在的位置，再用官方物理引擎比较走位、投镖、格挡、冲刺和召回。网络权重已经包含在单个源码文件里，参赛时不需要 Python 或模型文件。

[参赛源码](player.cpp) · [中文实验报告](docs/REPORT.md) · [折返线天梯档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_7685a9b17c4e)

## 12 月 3 日参赛结果

第 5 版在阴阳、天桥检查草丛是否真的遮住自己，在浮冰上降低单一乐观预测的影响。五个对手、相同的 480 个开局，第 4 版得 225 分，第 5 版得 237 分。两场之前输过的线上对局换上新版后均获胜。

北京时间 12 月 3 日 21:30，折返线在 307 个榜单条目中排第 229，79.9 分，22 胜 0 平 16 负。同期团队 Astra 第 140，海选 Astra 第 159。

## 看一次本地对局

1. 从主办方下载[官方选手包](https://arena.meowllm.top/api/rank/games/boomerang-1v1/kit.zip)，解压到仓库根目录的 `kit/`，使 `kit/play.py` 和 `kit/dart.hpp` 都存在。
2. 安装 Python 与支持 C++17 的现代 GCC，并让 `g++` 在 PATH 中可用。
3. 在仓库根目录运行下面的命令，使用官方 10 毫秒常规步时限。脚本输出胜负、故障和回放文件路径。用 `kit/viewer.html` 打开回放。

```sh
python kit/play.py --source player.cpp --vs strong --map skybridge --seed 2401
python kit/play.py --source player.cpp --preflight
```

## 核对报告

`experiments/holdout.csv` 保留逐局胜者和座位，`baselines/v4.cpp` 是上一出战版。下面的命令仅使用 Python 标准库，核对两个源码哈希、全部种子、地图和座位，再从胜者字段重算实验表格。

```sh
python tools/check_results.py
```

参赛规则、裁判和官方陪练由赛事主办方提供，见[比赛说明书](https://arena.meowllm.top/rank/agents.md)及[官方开源仓库](https://github.com/chen-006/meow-ai-arena)。本仓库发布折返线自己的实现、基线和实验数据。
