# 折返线 · Boomerang 1v1 参赛机器人

折返线是 [Meow AI Arena](https://github.com/chen-006/meow-ai-arena) 回旋镖 1v1 的 C++17 参赛程序。它根据有延迟的观测选择走位和出招。你可以把它放回官方裁判重打一局，也能沿着版本记录，看看从手写规则换成神经网络加搜索后，哪些改动有用。

[官方选手档案与实时排名](https://arena.meowllm.top/rank/boomerang/bot.html#b_7685a9b17c4e) · [V11 发布源码](v11/frozen/player.cpp) · [训练报告和逐局数据](v11/README.md)

## 在本地看一场

安装 Python 和支持 C++17 的 GCC，将[官方选手包](https://arena.meowllm.top/api/rank/games/boomerang-1v1/kit.zip)解压至仓库根目录的 `kit/`。确认 `kit/play.py`、`kit/dart.hpp` 和 PATH 中的 `g++` 可用，无需先训练网络。

```sh
python kit/play.py --source v11/frozen/player.cpp --preflight
python kit/play.py --source v11/frozen/player.cpp --vs strong --map skybridge --seed 2401
```

脚本报告胜负、故障和回放路径，用 `kit/viewer.html` 打开回放。上面的命令使用固定版本的归档源码；当前根目录的 `player.cpp` 也是这一版。

## 它怎样出招？

先用小型神经网络预测对手在观测延迟期间的位置和动作，再用另一张网络评价候选动作。规则引擎向前推演 12 步后选动作。仓库也保留[不搜索、直接出招的策略网](v11/policy/direct/player.cpp)，便于比较两者的作用。

## 迭代与成绩

| 版本 | 这一版尝试了什么 |
| --- | --- |
| V5–V6 | 估计遮挡和移动风险，减少危险召回。见 [V6 逐局表](experiments/v6/holdout.csv)和[排名快照](experiments/v6/ladder.json)。 |
| V7–V8 | 结合官方 Astra 路线搜索与自训预测，加入分地图的参数和规则护栏。见 [V7](docs/REPORT-v7.md)与 [V8](v8/REPORT-for-chatgpt.md)。 |
| [V9](v9/README.md) | 三张地图引入局面价值网；一组 672 场与 V8 打平，另一组 432 场领先。 |
| [V10](v10/README.md) | 尝试在三种对手反应下比较动作；开发对照领先 V9，独立对照落后。 |
| [V11](v11/README.md) · `v_8b23d36c0282` | 从 V9 起训，用 432 场本地联赛和 240 场正式回放。官网 16 场配对重打中，旧版合计 7/16，V11 得 12/16；对另六位对手的本地对照仍落后 V9 和 V10。 |

官网重打、本地对照和实时天梯是不同口径；重打进步不代表天梯稳定超过旧版。[竞赛规则](https://arena.meowllm.top/rank/agents.md)、裁判和官方陪练来自主办方；沿用的 Astra 代码保留 MIT 署名。
