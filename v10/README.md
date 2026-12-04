# V10 的提交与训练记录

官网现役版本 `v_bb77e7853430`，提交源码 222,567 字节，SHA-256 为 `bd92872d45edfb1f41143febc9ad45922ba3d0b9335e1f71a8ca9058bf2420d8`。服务器体检 P99 为 2.3 ms，常规步最大 2.3 ms，峰值内存 3.2 MB。[官方档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_7685a9b17c4e)

## 这次交的是什么

V10 使用主办方允许改写的官方 Astra 团队终版作路线规划器，并保留本项目 V9 的神经网络和 12 步战术搜索。它先听路线规划器的建议。两套动作意见不同时，近身可行动的局面再按三种对手反应各推演一次。只有三路总收益足够高、最差一路损失也受控，才采用战术搜索的新动作。长距离和看不清敌人的时候沿用路线规划器。第三方社区 Bot 仅作陪练。源码保留了官方 MIT 出处。

## 怎么选出来的

我们从官方社区仓库固定提交下载了 NeonVortex、Undertow、Riptide、Sword、Xiaobai、Spin Hunter、Neon ML、Return Arc 共八个陪练，按 Git blob 哈希校验。各文件 SHA-256 记录在 pool.json。NeonVortex 的设计说明让我们把远程路线与近程精确验证分开，Riptide 的复盘提醒我们要考虑挥空后被反击。讨论区的三流派经验用于对照目标函数与交叉陪练，新发布的双时间尺度策略则启发了对开局逼近、横移及出手频率的观察。[社区源码](https://github.com/chen-006/meow-ai-arena/tree/bc668b11e3f3b56e8c45d9016e6843b691b54bfd/community/boomerang) · [三流派原帖](https://arena.meowllm.top/api/rank/forum/threads/t_7b8aedf803) · [局内风格学习](https://arena.meowllm.top/api/rank/forum/threads/t_a0448b738e)

尝试了海选与团队两套主干，让相同对手、地图、种子与座位的对局在第 20 步后分流。每种打法有自己的追击距离、出镖纪律或路线优先级，训练程序根据最终胜负学习如何选打法。归档时团队主干完成 6,144 场，海选主干 2,016 场。此项训练是离线匹配对局的收益回归。发布候选采用三路推演的动作裁决，沿用 V9 的价值网。

在种子 9011–9014 的 192 场开发对照中，V10 得 **91 分**，V9 得 **81 分**。对 V9、Hyperion、Apex、官方 Astra 四项，V10 分别得 25.5、23.5、20、22 分，旧版分别为 28.5、16、17、19.5 分。训练裁判把每步观测先按官网文本协议写出再读回。双湖、种子 8101、左座对 Hyperion 的抽查中，独立进程裁判与训练裁判同为第 81 步落败。

## 发布文件的独立测试

换用种子 9201–9206，六图换边。下表是冻结提交文件实际完成的对照。胜 1 分、平 0.5 分。前文开发集和本表分别计分。

| 对手 | V9 | V10 | 每版局数 |
|---|---:|---:|---:|
| apex | 33 | 11 | 72 |
| arc | 62 | 53 | 72 |
| hyperion | 22 | 38.5 | 72 |
| neonml | 25 | 35 | 72 |
| riptide | 31 | 29.5 | 72 |
| spin | 69.5 | 70 | 72 |
| sword | 44 | 32.5 | 72 |
| v9 | 30.5 | 38 | 72 |
| xiaobai | 52 | 51 | 72 |
| **总计** | **369** | **358.5** | **648** |

正式排名随版本配对和全榜重算变化。V9 本轮起始快照为 3,134 场、273.3 分、第 189 名。

## 复现

官方选手包放在 kit，主办方开源仓库的固定提交 988f5b8718d7d1a9e56e7b54417e04721f5acdac 放在 official。从项目根目录运行下列命令。games.zip 保留逐局对手、种子、座位、策略和比分。

```powershell
python v10/fetch_pool.py
python v10/consensus.py rebuilt.cpp
python kit/play.py --source rebuilt.cpp --preflight
```
