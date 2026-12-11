# 折返线 · Boomerang 1v1 参赛机器人

折返线是 [Meow AI Arena](https://github.com/chen-006/meow-ai-arena) 回旋镖 1v1 的 C++17 参赛程序。它在有观测延迟的游戏里决定走位与出招。你可以用官方裁判复看一场，也可以沿着版本记录了解：哪些手写规则仍有用，哪些地方值得用小型神经网络预测，哪些成绩换一组对手就不再占优。

[官方选手档案与实时排名](https://arena.meowllm.top/rank/boomerang/bot.html#b_7685a9b17c4e) · [V11 冻结源码](v11/frozen/player.cpp) · [V11 逐局数据](v11/README.md) · [V17 实验报告](v17/README.md)

## 官网提交编号与仓库版本

**本地复现从 V11 开始。** 官网的第 11 版 `v_8b23d36c0282` 对应仓库的 V11；2026-12-11 官网曾启用第 13 次提交 `v_de584ba765df`，它对应 [V17 报告](v17/README.md)里的 R2 候选，**不是**仓库目录 `v13/`。仓库里的 `player.cpp` 仍为 V11。当前启用版本、积分与名次以[官网选手档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_7685a9b17c4e)为准。

## V12 神经策略实验

V12 用 28 万参数的网络直接选动作。官网对照试打和训练记录见 [V12 报告](v12/README.md)。

## V14 Z2 镜像对称网络 + PPO 实验

V14 把朴素全连接升级为 Z2 镜像对称共享 MLP（存储 36.8 万参数、运行时等效 73.7 万），冷启动复用 V13 的 3024 局 SFT 示范，再尝试两轮 PPO（首轮以弱 SFT 为 KL 锚，次轮改用 R-NaD EMA 锚 + 特权 Critic + 三分支 + PFSP）。盲测中 SFT 基线得 90.5/216，两轮 PPO 均单调退化（最优 83.5），均未超过 V11 的 124/216，未能在这组本地评测中替代 V11。详见 [V14 报告](v14/README.md)与[开发规划](v14/PLAN.md)。

## 第一次在本地看一场

1. 安装 Python 和支持 C++17 的 GCC，确保终端能找到 `g++`。
2. 从主办方下载[官方选手包](https://arena.meowllm.top/api/rank/games/boomerang-1v1/kit.zip)，解压到仓库根目录的 `kit/`，确认 `kit/play.py`、`kit/dart.hpp` 存在。不要把 ZIP 的外层目录额外套在 `kit/` 下。
3. 从仓库根目录运行以下命令。先做编译／体检，再用官方陪练在天桥地图重打一局；无需训练网络或下载权重。

```sh
python kit/play.py --source v11/frozen/player.cpp --preflight
python kit/play.py --source v11/frozen/player.cpp --vs strong --map skybridge --seed 2401
```

裁判脚本输出胜负、故障和回放路径，用 `kit/viewer.html` 打开回放。若要与报告对照，固定参赛源码、地图、种子、对手版本和座位。当前根目录 `player.cpp` 与 V11 发布归档是同一份源码；复现实验以版本目录为准。

## 架构：从延迟观测到动作

1. **理解当前局面。** 程序读取裁判允许看到的延迟位置、速度、飞镖状态和地形。小型预测网用 52 维输入估计对手现在及未来 4、8、12 步的位置修正，还估计投掷、近战和冲刺的概率；随着新观测到达再修正。
2. **提出和比较候选。** 从官方 Astra 改编的路线规划器提供走位建议。规则引擎对候选动作最多向前推演 12 步，再结合局面打分选择；V11 使用避险分支。部署是 C++ 单文件，运行时不依赖 Python、PyTorch 或外部模型服务。
3. **训练另走一条管线。** 先重演正式回放并编码可见特征，训练对手预测，再用本地陪练与正式回放里的同局面替代动作训练战术打分。替代动作实验中对手沿用录下的指令，不能假定真实对手也会照旧行动，所以仍需通过实战和独立陪练检验。
4. **保留纯策略网络作对照。** [不经搜索的策略网](v11/policy/direct/player.cpp)直接输出动作，不是正式提交版。它在开发集得 0/288；加入裁判落坑检查后 15/288，把它的动作交给 V9 搜索作候选则 113.5/288。这是同一开发集对照，不是天梯成绩。

## 找源码、训练入口或证据

| 路径 | 用途 |
| --- | --- |
| [`v11/frozen/player.cpp`](v11/frozen/player.cpp) | 已发布的固定 C++17 实现；对照官网版本 `v_8b23d36c0282`。 |
| [`v11/collect.py`](v11/collect.py)、[`encode.py`](v11/encode.py)、[`fit.py`](v11/fit.py)、[`league.py`](v11/league.py)、[`fit_tactical.py`](v11/fit_tactical.py) | 从回放到对手预测、陪练与战术打分的入口。 |
| [`v11/policy_data.py`](v11/policy_data.py)、[`train_policy.py`](v11/train_policy.py)、[`export_policy.py`](v11/export_policy.py) | 纯策略对照的样本、训练与导出。准备 Python、NumPy 和官方 kit 后，可用 `python v11/export_policy.py` 从[保存的权重](v11/policy/weights.npz)重新导出对照版本；重新训练另需 PyTorch。 |
| [`v11/pool.json`](v11/pool.json)、[`v11/games.zip`](v11/games.zip) | 固定陪练版本与逐局对照材料。重建训练还需要旧版陪练与 V8 历史样本；平台会清理旧回放，重新采集不等于重建同一批数据。 |
| [`tools/check_results.py`](tools/check_results.py) | 用 Python 标准库校验 V5/V6 的源码指纹、地图、种子、座位和计分。运行 `python tools/check_results.py` 默认检查 V6；加 `--release v5` 检查 V5。 |

## 从规则到神经网络：几个关键版本

| 版本 | 改动和当时的对照 |
| --- | --- |
| V5–V6 | 先改善遮挡判断，再减少危险召回。V6 与旧版各打 576 场，得分从 305 到 328；在开始或维持召回那一步出局的记录从 21 场降至 0。见 [V6 逐局表](experiments/v6/holdout.csv)与[排名快照](experiments/v6/ladder.json)。 |
| [V7](docs/REPORT-v7.md)–[V8](v8/REPORT-for-chatgpt.md) | 结合官方 Astra 路线搜索与自训预测，加入分地图参数和规则护栏。V8 与 V7 的本地 48 场换边对照得 26 分；当时试训的纯策略版未上线。 |
| [V9](v9/README.md) · `v_20695fbf36ae` | 在阴阳、石阵、天桥加入独立的局面评价网。冻结后的 672 场，V8 与 V9 都得 336；另一批 432 场为 V9 174.5、V8 162。 |
| [V10](v10/README.md) · `v_bb77e7853430` | 用三种对手反应复查候选动作。192 场开发对照 V10 91、V9 81；独立 648 场 V10 358.5、V9 369。 |
| [V11](v11/README.md) · `v_8b23d36c0282` | 从 V9 起训，用 432 场本地联赛和 240 场正式回放。官网指定 16 场配对重打，旧版合计 7/16，V11 得 12/16（12 胜 4 负，0 故障）；冻结后另六名对手、每版 576 场，V9 333.5、V10 347、V11 322.5。 |
| [V13](v13/README.md) | 纯 SFT 模仿策略网络（448 宽），盲测 105/216、对 V11 22/48，未上线。 |
| [V14](v14/README.md) | Z2 镜像对称网络（等效 73.7 万参数）+ SFT 冷启动 + 两轮 PPO。盲测 SFT 90.5/216、PPO 最优 83.5/216，均低于 V11 的 124/216；这里只描述本地结果。 |
| [V15](v15/README.md)–[V16](v16/README.md) | 引入强对手、扩大网络；V16 修复导出时的行索引错位。V16 SFT 在原面板为 96.5/216，仍低于 V11 的 124/216。 |
| [V17](v17/README.md) | 修复训练和导出的投掷方向、陪练座位及 PPO 温度不一致，再分轮训练。R2 候选在另一组六家族 216 局本地面板上得 56.9%，V11 得 55.6%；R2 直接对 V11 的 120 局得分率为 40.0%。不同对手下结果不一，两项都不是官网排位。参见[实验交接](v17/IMPLEMENTATION_HANDOFF.md)。 |

本地统计按胜 1、平 0.5、负 0 计分。官网配对重打、冻结后的本地对照和实时天梯是不同证据，不能拿一次重打概括长期排名。主办方提供[规则、裁判和官方陪练](https://arena.meowllm.top/rank/agents.md)，沿用的 Astra 代码在参赛源码中保留 MIT 署名。
