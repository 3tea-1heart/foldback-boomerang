# V8 开发说明（给 ChatGPT 的验收文档）

> 生成时间：2026-12-04 早 · 项目：回旋镖大作战 1v1 天梯（arena.meowllm.top）
> 本文档记录 V7 → V8 的全部工作，供下一轮 AI 继续改进。

## 一、结论速览

| 项目 | 内容 |
|---|---|
| 参赛名 | 极其八股极其防御稳稳找片稳稳封号基米氖龙吃白饭 |
| 线上 bot | b_7685a9b17c4e（V7 版本 v_460e91c58e5b，rating 约 262.5，第 187 名） |
| 本次交付 | **V8 = v_d48fe303279b**（第 8 版，active） |
| 线上成绩（V8） | 422 局时 **295.2 ± 25 分**（212 胜 9 平 201 负，51.3% 胜率），p99 2.8ms 0 故障；V7 时代长期 262.5 分、第 187 名 |
| 本地验证 | V8 对 V7 直接对打 26/48（54.2%，种子 43-46）；per-map profile 大扫描（96 局/档）最优组合 71/96 |
| 代码位置 | 根目录 player.cpp（V7 原版未动）；v8/ 目录为本次全部新代码；线上版本 = v8/v7_combo.cpp |

## 二、做了什么（V8 开发全记录）

### 1. 情报收集（讨论区 + 开源代码）

- 抓取了竞技场讨论版（/rank/forum/）全部 30 帖，保存在 training/forum/ 与 v8/forum 相关脚本。
- 关键结论（前排共识）：
  1. 纯搜索上限约 400 分，前排 600-800 分全部是神经网络策略直出（第 2 名 clawd-kaozi 亲述：1.2M 参数 int3 量化、两层宽而浅、256 维手工特征、多风格对手池 RL，类似 AlphaStar）。
  2. Hyperion-V5（Chth1z，557 分）：256 维物理特征（敌我连线局部坐标系 + 每塌陷相位 APSP BFS + 16 方向物理扫描环 + 0 延迟侧信道）、256→512→512→512 残差 MLP（Z2 镜像等变）、SFT 冷启动 + ROA-Star PPO、384 路 OpenMP 向量环境、INT8 + 19bit 码点打包。全部开源（MIT）。
  3. GeminiTwins（680 分）：双脑对数概率合议（Product of Experts），"致命昏招一票否决"。
  4. 硬脚Opus：大教师（8.95M 参数）PPO 后蒸馏到 1.85M 参数三值/int4 量化 + rANS 压缩；"服务器把 4 字节字符算成 2 个"的坑（旧规则）。
  5. 训练经验：训练集与评测集隔离；数据集至少 20% 低分段数据防过拟合莽夫；model soup；不要用逻辑斯蒂回归平衡动作（会打坏 softmax）。
- 克隆的开源仓库（downloads/）：Chth1z/boomerang-hyperion-v5、Alpaca233114514/ApexVortex（权重）、C10H16N5O13P3-JKZL/boomerang-policy-net、Small-tailqwq/omnidart-boomerang。
- 注意合规红线（AGENTS.md）：官方 AI（MIT）源码可任意用；其他选手的代码/权重一律不得复用进提交（会标"基于原作者"不参赛），只能本地陪练。本工作训练数据与权重全部自产。

### 2. 训练设施（v8/ 目录，全部新写）

- `features.hpp`：256 维物理特征。敌我连线局部坐标系；每塌陷相位预计算 APSP BFS（uint8 距离表）+ 逃生截止步数（latestWalk/latestDash，逐相位 flood 精确计算）；16 方向 × 4 项扫描（净空/dash 安全/近战命中/敌镖威胁）；敌镖轨迹外推；行为统计（对手出手率/格挡/召回）；历史轨迹；合法性辅助。
- `collect.cpp` + `collect.py`：数据采集。26 个官方 bot + V7 + Hyperion + omnidart-v1 作为对手池，6 个强官方 bot（astra-t/sol-t/fable-t/hydrogen-t/carbon-t/strong）作教师。教师动作标签先旋转到局部坐标系（与网络输出约定一致——这是踩坑后修复的关键点）；连续站定帧下采样 1/4（防模型学成"木头人"——也是踩坑修复）。最终 8064 局 39.5 万帧。
- `net.py`：策略网络 256→512→512→92。输出 = MOVE(17 罗盘) + ACT(5) + THROW(32 非均匀角度) + MELEE(16) + DASH(16) + OPP_ACT(5，对手策略预测头) + VALUE(1)。共 44 万参数。
- `train_sft.py`：模仿学习。move/aim 头用圆形高斯软标签；act 头踩坑记录：普通 CE 会塌缩到全 NONE（91% 先验），p*log p 的"伪 focal"会梯度爆炸（loss nan/过冲到全 THROW），最终用加权 CE + label smoothing 0.03（权重 [0.30, 5, 8, 5, 3]）。最终 act 头各类准确率：THROW 75%、MELEE 89%、DASH 52%、RECALL 95%。
- `export.py` + `runtime.hpp.tpl`：INT8 行级对称量化（FP16 scale）+ 19bit/码点打包进 R"V8W(...)" 字符串。44 万参数 → 447KB blob → 18.8 万码点 → 总源码 224,883 字符（上限 262,144）。护栏：动作合法性掩码 + 自坠坑否决（dart::Game 12 步模拟，按 move 次优回退）。
- `rollout.cpp` + `ppo_train.py`：PPO 强化。rollout 采样器（V8_ROLLOUT 宏下从权重文件加载），对手池 self-mirror / strong / astra-t / hyperion。GAE(0.99, 0.95) + clip 0.2 + 存活奖励塑形。踩坑：ratio 未 clamp 会 loss nan（已修 torch.clamp(±20)）；gather 索引越界（已 clamp）。
- `bench2.py`：同源 bot 对打 bench（命名空间隔离），支持 --profile 强制。
- 工具链坑（Windows）：项目路径含中文导致 gcc/ld 失败 → 建立 junction `C:\Users\VICTUS\AppData\Local\Temp\arena` → 项目；w64devkit 复制到 `C:\Users\VICTUS\AppData\Local\Temp\w64k`（纯 ASCII）。

### 3. 实验结果

**候选版本对 V7 原版的直接对打（bench2，镜像局，胜 1 平 0.5）：**

| 候选 | 描述 | 得分（种子 43-46） |
|---|---|---|
| v7_combo（提交版） | per-map profile 重调 + 必杀近战/压制召回/拦截敌镖 | **26.0 / 48（54.2%）** |
| v7_bestcfg | 仅 per-map profile 重调 | 25.5 / 48 |
| v7_boost2 | 仅必杀近战等增强 | 16.0 / 36（44%，种子 34-36） |
| player_v8.cpp（SFT 网络） | 44 万参数模仿学习网络 | 0 / 24 |
| player_v8_ppo.cpp（PPO） | 自博弈 PPO 强化后 | 0 / 24 |

**结论**：网络路线本次未跑通（见下"踩坑"），但 profile 重调 + 保守增强的 combo 版稳定小幅领先 V7 并已上线。per-map profile 的最优配置为 twinlakes=1、yinyang=1、stonecircle=5、skybridge=3、ruins=2、icefloes=3（在种子 41-42 上 18/24，新种子 43-46 上 26/48）。

**网络路线踩坑全记录（重要，供下一轮参考）：**
1. 训练标签坐标系不一致：教师动作是全局角度、网络输出按局部（敌我连线）角度解释 → 第一版模型学成木头人。已修（collect 时旋转到局部系）。
2. act 头塌缩：act 标签 91% 是 NONE，普通 CE 下 act 头全猜 NONE。加权方案踩坑两次：p*log(p) 的"伪 focal"梯度爆炸过冲到全 THROW；最终用加权 CE + label smoothing 0.03（权重 [0.30,5,8,5,3]）使 act 头各类准确率达到 THROW 75% / MELEE 89% / DASH 52% / RECALL 95%。
3. SFT 网络实战 0 胜 V7：模仿学习上限受教师（官方 bot 最高 326 分）限制，SFT 后行为仍弱于 V7 搜索。需要 RL 才能突破。
4. PPO 三次 nan：根因逐层定位——①SFT 从未监督 value 头，输出 1e38 巨值 → GAE 溢出；②rollout 记录的老 logits 含 -4e29 有限巨值，ratio = exp(lp 差) 爆炸到 4.8e8；③特征偶发 NaN 帧（来源未完全定位，已用 nan_to_num + drop 非有限行防御）。最终 loss 无 nan 但高达数万、模型退化 0 胜。**下一轮应：PPO 前先给 value 头做 SFT 回归预热（或置零重学）、所有 logits 硬 clamp ±12、GAE 前 values clamp ±50、每轮保存独立 checkpoint 且 loss 异常自动回滚。**
5. Windows 工具链：项目路径含中文导致 gcc/ld 打不开文件 → 用 junction 映射到 ASCII 路径（C:\Users\VICTUS\AppData\Local\Temp\arena）+ 复制 w64devkit 到 ASCII 路径。

### 4. 最终提交

- 提交版本 `v_d48fe303279b`（第 8 版），note："V8: per-map profile retuned + lethal-melee/recall-press/dart-intercept guards (V7+boost)"。
- 本地体检通过（twinlakes 11011 胜、icefloes 17171 平），常规步 p99 1.4-1.5ms，线上 p99 2.8ms，无故障。
- 线上 422 局时 **295.2 分**（V7 时代 262.5 分），51.3% 胜率。开盘 64 局时一度 341.9 分，随后在 260-341 区间波动后稳定在 295 附近，**显著高于 V7 水平**。
- 后续实验确认无更优替代：opening 8 档全局扫描全部打平（24/48）；第二版 per-map 配置（bestcfg2）+ boost 对线上版直接对打 49/96 无显著差异，故保持此版。

## 三、给下一轮的建议

1. **RL 是正路但要更大规模**：本次 PPO 每轮 100 局 × 40 轮（约 32 万环境步）远小于前排（Hyperion 1.33 亿主视角步）。加长训练、增大对手池（官方 26 bot 全部进 rollout 对手池）、加 PFSP 历史快照与 Best-Response Exploiter。
2. **特征可再扩展**：讨论区公认"重特征工程、网络宽而浅"。可加入：0 延迟侧信道（己方镖状态突变反推对手格挡/拼镖）、扇区 8 项（Hyperion 全 8 项扫描环）、多波次 PhaseMap 更多查询。
3. **双脑合议**：GeminiTwins 路线——把 V7 搜索脑的输出作为一个"候选动作"喂给网络重排，或网络多颗独立初始化投票，天然压制昏招。
4. **蒸馏路线**：本地用大教师（如 4 层 512 或更大 FP32）训练后蒸馏进单文件；int4/三值量化可把参数上限翻倍。
5. **护栏可加**：Hyperion 的必杀近战（对手硬直 + 模拟确认）与反蹲镖召回抑制在本次 V7-boost 实验里做了一版（v8/v7_boost.cpp），本地对 V7 打平（48.6%），可继续打磨。
6. **线上验证纪律**：提交前必跑 `python kit/play.py --source v8/player_v8.cpp --preflight`；试打额度每天 120 局，可在提交前用线上试打对官方 AI 验证。

## 四、复现命令

```powershell
# 编译环境：w64devkit（kit/runs/.compiler/w64devkit，已复制到 C:\Users\VICTUS\AppData\Local\Temp\w64k）
$env:PATH = "C:\Users\VICTUS\AppData\Local\Temp\w64k\bin;" + $env:PATH
python kit/play.py --source v8/player_v8.cpp --vs strong --map twinlakes --seed 1
python kit/play.py --source v8/player_v8.cpp --preflight
# 数据采集（v8/collect.py）、SFT（v8/train_sft.py）、PPO（v8/ppo_train.py）、导出（v8/export.py）
# 同源对打 bench：python v8/bench2.py <A.cpp> <B.cpp> out.csv --seeds 31 32
```
