# 第二波源码学习总结（V16 复盘补充）

> 本文件是在 `PLAN.md` 之外的第二轮深度源码学习，聚焦两个新下载的仓库：
> **meow_soccer-PPO_supplementary_kit**（同一 arena 平台的完整 PPO 套件）与 **fly-football**（果蝇连接组 2v2 足球）。
> 核心结论：找到了"对手=教师本身"这一 RL 崩溃问题的**官方标准解法**，以及"记忆/局内自适应"的**可导出工程实现**。

---

## 1. 新增源码清单

| 仓库 | 性质 | 价值 |
|---|---|---|
| `huhu23333/meow_soccer-PPO_supplementary_kit` | **同一平台（arena.meowllm.top）的完整 PPO 训练套件** | ★★★★★ 最高 |
| `OrbisElegy/fly-football` | 果蝇连接组（512 神经元 + 12,824 连接）2v2 足球 | ★★ 大胆思路参考 |

---

## 2. meow_soccer PPO 套件的核心工程范式（可直接照搬）

这套代码是"官方 kit 之上加训练流程"，工程质量极高，五个模块缺一不可：

### 2.1 统一模型接口 + STATE_SIZES（`models.py`）
```python
build_model(name, in_dim, out_dim, out_std=1.0, msg_dim=0)
model(x, state=None) -> (out, msg, new_state)
```
- 所有模型（mlp / linear / lstm）共用同一前向接口。
- 用类属性 `STATE_SIZES: list[int]` 声明要跨步传递的张量宽度（LSTM 是 `[128,128]`，MLP 是 `[]`）。
- **外部包装器按 STATE_SIZES 分配/清零/索引/重放状态，不关心每个张量是 h 还是 c** —— 这是"有记忆网络可训练可导出"的关键抽象。

### 2.2 手写单步 LSTM（`models.py` `_LSTMCell`）
```python
gates = linear_ih(x) + linear_hh(h)   # 只有两个 Linear
i,f,g,o = gates.chunk(4); c = f*c + i*g; h = o*tanh(c)
```
- **不用 torch 内置 LSTM/GRU/RNN**，只有线性层 + 门控，时间步状态由包装器显式传递。
- 意义：这样的循环单元可以 1:1 翻译成 C++ 导出（我的 v14/v15 只有前馈 MLP，没有"记忆"能力，这正是"局内换风格"缺失的根因）。

### 2.3 外部对手 = 独立子进程跑协议（`opponents.py`）—— **最关键**
```python
class BotProcess:   # 一个席位一个进程，stdin/stdout 跑标准协议
    def send(obs) / recv() -> action
class ExternalBots: # 跨局并行，ThreadPoolExecutor 驱动
```
- 对手**不是编译进裁判**，而是作为**独立子进程**，按标准协议（header + 局面 + 动作）逐步通信。
- 内置 bot（`builtin_*`）编译进 env 最快；外部 bot（`ep8_*`/`ep13_*`）作为可执行文件跑。
- **这正是我 V15 失败的根因所在**：我把 hyperion/apex/opus 编译进 vec.dll，结果它们是 SFT 教师本身。正确做法是像这样，把**天梯真实高分 bot** 作为独立子进程跑协议当陪练——合规、公开、可复现。

### 2.4 截断 TBPTT + 覆盖加权（`ppo_soccer_tbptt.py`）
```python
sequence_length=32, chunk_stride=8, initial_steps=48, burn_in=16
step_weights = 1.0 / coverage   # 重叠步按覆盖次数分摊 loss
refresh_recurrent_state = True  # 更新后从采样起点无梯度重放刷新状态
```
- 整段序列（BPTT）反传，让循环状态学会"这一局怎么打这个对手"（in-context / Meta-RL）。
- 对 boomerang 1v1：单个 agent 的循环状态跨整局跟踪对手风格，BPTT 直接适用。

### 2.5 数值稳定的 PPO（`ppo_core.py`）
```python
upper = log1p(clip); lower = log1p(-clip)   # log 空间裁剪，避免 exp 溢出
chosen = where(adv>=0, logratio.clamp(max=upper), logratio.clamp(min=lower))
# float64 累加；target_kl 超限则放弃该 minibatch（finish_minibatch 返回 False）
```
- 我的 v14/v15 用的是 `ratio.clamp(.84,1.16)` 普通裁剪，这里给了更稳的 log-space 写法 + KL 早停。

### 2.6 奖励塑形（`reward.py`）
```python
rewards = goal + advance + shaping * clip(dist_to_ball_prev - dist_to_ball_next, -0.1, 0.1)
```
- 稀疏终局奖励（胜/负）+ 密集塑形（推进 + 接近球）。对 boomerang：胜/负 + 存活时长 + 对敌伤害 + 接近飞镖。

### 2.7 特征 C++ 批处理（`kit_features.py`）
- 官方 48 维特征用 **C++ 编译成共享库**，`ctypes` 批量转换，避免 Python 特征瓶颈。
- 我已用 `features.hpp` 编进 `vec.dll` 做了同样的事，方向正确；差距在**特征内容**（官方 nnfeat 是平台统一的，我是手工 256 维）。

### 2.8 导出 20bit/字符（`export_player.py`）
- 量化：`i8`（逐行 int8 + fp16 scale）/ `f16` / `f32`。
- 编码：**20 bit 每 UTF-8 字符**（U+0800 以上），比我的 15bit 多 **33% 权重预算**（262144 字符 → 655KB vs 491KB）。
- 提交上限：262,144 字符 / 1 MiB UTF-8。

### 2.9 超参数（`config.py`，生产级默认）
```
total_timesteps=10_000_000, lr=2.5e-4, num_steps=128, anneal_lr=True
gamma=0.99, gae_lambda=0.95, num_minibatches=3, update_epochs=4
clip_coef=0.1, clip_vloss=True, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5
target_kl=None, reward_shaping=0.3
```

---

## 3. 对 boomerang 的直接映射（5 个关键修复）

| # | 问题（V14/V15 根因） | 正确做法（本会话确认） | 来源 |
|---|---|---|---|
| 1 | 对手=教师本身 → RL 过拟合其弱点 | **外部对手用独立子进程跑协议**，陪练 = 天梯真实高分 bot | `opponents.py` |
| 2 | 网络无"记忆"，无法局内换风格 | **手写单步 LSTM + 整局 BPTT**，跨整局跟踪对手风格 | `models.py` `_LSTMCell` + `ppo_soccer_tbptt.py` |
| 3 | 1 步 PPO，非元学习 | **截断 TBPTT + 覆盖加权 + 状态刷新** | `ppo_soccer_tbptt.py` |
| 4 | 量化 15bit 预算吃紧 | **20bit/字符 + i8 逐行量化** | `export_player.py` |
| 5 | PPO 数值不稳、无 KL 早停 | **log-space clip + float64 + target_kl** | `ppo_core.py` |

---

## 4. 更新后的架构差距表

| 维度 | 我们（V15） | 第一梯队（600-800 分） | 本会话补上的实现路径 |
|---|---|---|---|
| 空间编码 | 手工 256 维 | MapCNN 读图 / 官方 nnfeat | 官方特征 C++ 批处理可复用 |
| 时序记忆 | 无 | 手写 LSTM + 双时标 GRU | `_LSTMCell` 照搬 |
| 局内自适应 | 规则模拟 | 整局 BPTT（in-context） | `ppo_soccer_tbptt.py` |
| 对手池 | 教师本身（编译进裁判） | 真实 700+ bot（子进程） | `opponents.py` |
| 训练规模 | 655 万步 | 5000 万–7 亿步 | 吞吐需 5 万 sps |
| 量化 | 15bit 行 int8 | 20bit + 逐通道 int8 | `export_player.py` |

---

## 5. 两个决定性技术帖（本会话新增，修正 PLAN.md 结论）

### 5.1 「讲一下动态策略技术」（Alpaca233114514，ApexVortex/Lathe 作者，614.8 分）
**DynGRU 局内自适应完整配方**（实测 +153.6 Elo：507.7 → 661.3）：

1. **零初始化残差门控 GRU**：240 维静态主干旁并一条轻量 GRU(24→32)，通过全零初始化的残差门控 `tanh(dyn_gate)` 注入主干。只多 ~2 万参数，C++ 单步 <2ms，**Step 0 严格等于原静态强基座**（热启动无痛）。
2. **辅助对手建模逼出记忆**：训练期在 GRU 隐状态 h_t 上外挂**仅训练期使用**的预测头，用无延迟特权视角监督预测对手真实位移和动作趋势（导出时剥离）。逼着 h_t 真正编码对手习惯。
3. **保住"神经刀"节奏**：16 步 Truncated BPTT 跨多流派对手池混训 + 保留策略熵下限；推理时持久隐状态 + 适度温度采样。
4. **四项止漂约束**：冻结参考模型**单独维护自己的隐状态 h_ref** + 后期 KL 锚硬底线 + GRU 层 L2 锚定 + 近亲自对弈硬帽 <15% + Model Soup。

> 这直接对症我的 V14/V15 失败：「直接上循环网络续训 → 隐空间漂移 → 越训越偏」。正确做法是**零初始化残差门控注入**（Step 0 = 静态基座），而不是从头训循环网络。

### 5.2 「分享一下第二名 800 分+ 的 bot 思路」（clawd-kaozi，第 2 名 782.2 分）
1. **纯网络无搜索**：动作空间小、胜负几帧内决定，纯 NN 最合适；前十单步都 <1ms。
2. **大网络 + 量化 > 小网络 + 高精度**：**1.2M 参数 int3 量化**（QAT 调优后胜率≈FP32）。我只有 368K int8，差一个数量级。
3. **重特征工程，宽而浅**：256 维手工特征（C++ 提前算深层信息），网络只有 2 层。我的 256 维特征方向对，但网络容量不足。
4. **训练/评测隔离（关键）**：评测集用开源高手 bot + 自己旧版本；**训练集不含任何天梯 bot**，而是 AlphaStar 式「多养不同风格对手 + 定期更新基座」。
   > 「训练很容易过拟合，打几百步前更新的胜率轻松 65%，但打外部评测集几乎没变化」——这正是我 V15 的症状（训练 65% 胜率 → 盲测 21/216）。

### 5.3 对 PLAN.md 的关键修正
- 之前结论「拉天梯真实 bot 当对手是最大杠杆」**需要修正**：Lathe（Alpaca）确实用回放克隆出"伪 700+ 对手"，但 #2（clawd-kaozi）明确反对训练集放天梯 bot，主张**自养多风格 + 训练/评测隔离**。
- 两条路的**公共交集**是：(a) 对手池要**多样**（无论克隆还是自养）；(b) **训练/评测必须隔离**，选型看外部评测集而非自博弈胜率；(c) 定期更新基座（AlphaStar 联赛）。
- 我的 V15 败因本质：对手池太窄（只有 4 个 = SFT 教师本身）+ 没有隔离评测 + 网络太小（368K vs 1.2M）。

---

## 6. 行动优先级（在 PLAN.md 基础上细化修正）

1. **P0 对手池**：写 `opponents.py` 式的子进程对手驱动，接入天梯真实高分 bot（`harvest` 公开回放 → 行为克隆出"伪 700+ 对手"）。这是最大单点杠杆，先做。
2. **P1 记忆网络**：把手写 `_LSTMCell` + 统一 `STATE_SIZES` 接口搬进 v16 网络，替换纯前馈 MLP。
3. **P1 TBPTT**：整局 BPTT 训练（`sequence_length/chunk_stride/burn_in` 参数照搬）。
4. **P2 工程**：log-space clip + target_kl + 20bit 导出。
5. **P3 规模**：吞吐 6500 → 5 万 sps，训练 5000 万步起步。

**为什么这次能成**：以上每一项都有**现成的、同平台的、可编译运行的参考实现**，不再是"我知道该做什么但不知道怎么落地"。剩下的只有工程量和训练时间。
