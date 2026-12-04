# 极其八股极其防御稳稳找片稳稳封号基米氖龙吃白饭

## 第十版已上线

官网版本 `v_bb77e7853430`。192 场开发对照中 V10 得 91 分、V9 得 81 分。独立对照中 V10 得 358.5/648 分，V9 得 369/648 分。[训练记录、逐对手成绩与复现](v10/README.md)

## 第九版 · 神经网络与 12 步搜索

官网第九版为 `v_20695fbf36ae`。新增的三张局面价值网来自 840 场陪练、864 场分支联赛。阴阳、石阵和天桥采用各自通过筛选的网络。锁定候选后的 672 场盲测，V9 和 V8 各得 336 分；另一批 432 场，V9 得 174.5 分，V8 得 162 分。

[训练方法、讨论原帖、逐对手成绩及复现命令](v9/README.md) · [官方 Bot 档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_7685a9b17c4e)

[第九版参赛源码](player.cpp)

## 第 8 版已上线

服务器版本 `v_d48fe303279b`。V8 在 V7 上重调了每张地图的参数档位，并加入必杀近战、压制召回、拦截敌镖三个保守护栏。本地 48 局镜像对打中 V8 对 V7 得 26 分（54.2%）；上线约 180 局时第 183 名、278.2 分（旧版 V7 同期约 262.5 分、第 187 名）。

本轮同时搭建了完整的策略网络训练管线（256 维物理特征、44 万参数网络、INT8+19bit 单文件部署、SFT+PPO），网络版本地尚不敌 V7 未上线；全部代码、踩坑记录与给下一轮的建议见 [v8/REPORT-for-chatgpt.md](v8/REPORT-for-chatgpt.md)。

[参赛源码](player.cpp) · [V8 开发全记录](v8/REPORT-for-chatgpt.md) · [第 7 版报告](docs/REPORT-v7.md) · [实时天梯档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_7685a9b17c4e)

## 12 月 4 日 · 减少危险召回

第 6 版先计算召回的十二步内，敌镖或对手会不会先到；近处能捡的镖优先走过去。取消召回后留七步转移。在六名对手的配对测试中，旧版 305 分，新版 328 分，每版各 576 场。启动或维持召回当步阵亡从 21 场降到 0 场。两场直接因召回失误而落败的天桥旧局，换上新版重打均获胜。

北京时间 12 月 4 日 03:36，新版排第 251 / 310，9.3 分，26 胜 0 平 16 负。同期团队 Astra 第 143，海选 Astra 第 165。发布前旧版在 1,488 局时排第 200、187.9 分。新版只有 42 局，这一时点的排名仍会波动。[榜单与体检快照](experiments/v6/ladder.json)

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

[第 6 版的逐局表](experiments/v6/holdout.csv)保留胜者、座位和召回计数，`baselines/v5.cpp` 是上一出战版。下面的命令仅使用 Python 标准库，核对两个源码哈希、全部种子、地图和座位，再从胜者字段重算实验表格。

```sh
python tools/check_results.py
```

参赛规则、裁判和官方陪练由赛事主办方提供，见[比赛说明书](https://arena.meowllm.top/rank/agents.md)及[官方开源仓库](https://github.com/chen-006/meow-ai-arena)。本仓库发布本项目自己的实现、基线和实验数据。
