# V16 — 网络扩容 + 隔离评测（P0）

> 执行 `v16/PLAN.md` 四阶段规划的第 0 阶段。目标：把网络从 368K 扩到 ~1M 参数、把选型从「自博弈胜率」改成「隔离盲测」，为后续 DynGRU 记忆 + TBPTT 铺路。

## 本轮做了什么

### 1. 网络扩容：宽而浅 2 层 Z2 + skip（对齐第 2 名配方）
- 结构：`256 → W → W → 86`（2 层，无残差）+ 读出头 skip `Ws`（物理先验）。
- **W = 832**：存储 **512K** 参数 / 运行时 **1.02M**（Z2 镜像翻倍），是现役 V11/V14（368K/736K）的 **1.4 倍**。
- 为什么是 832 不是 896/1280：int8 PTQ 预算内实测上限。源码开销约 45K 字符，权重 int8 预算 542K 字节 → W≤852。

### 2. 量化探路（决定路线）
| 量化 | argmax 一致率 |
|---|---|
| int8 | **98.2%**（安全，PTQ 可用）|
| int6 | 94.4% |
| int5 | 87.7% |
| int4 | 75.6%（PTQ 崩）|
| int3 | 49.8%（灾难）|

结论：**int4/int3 必须 QAT**（训练时插伪量化），PTQ 会静默崩掉（正是 V14 踩过的静默 bug）。P0 用 int8，QAT 留 P2。

### 3. 导出管线升级：20bit/字符打包
- 从 V14/V15 的 15bit 升级到 **20bit/字符**（权重预算 491KB → 655KB）。
- 端到端验证通过：Python encode ↔ C++ decode 逐字节一致（MSB-first 位序，避开代理区）。

### 4. 隔离评测流程
- `bench.py` + `select.py` 复刻 V14，BLIND 对手池 = 6 个**从未用于训练/选型**的社区 bot（rlmlp/paw/return2/sol56/omni3/undertow）。
- 选型看盲测分，不看自博弈胜率（对应第 2 名的「训练/评测隔离」）。

## 验证结果

| 项 | 结果 |
|---|---|
| 镜像对称误差 | 1e-6（W=832）|
| int8 量化一致率（物理先验）| 99.8% |
| 20bit round-trip | 无损 |
| C++ decode vs Python encode | 逐字节一致 |
| 编译 | 通过（w64devkit GCC 16.2，1.9MB exe）|
| 体检 | 第 0 步 25ms，常规步 p99 0.6ms，0 故障 |
| 物理先验 bench | 0/24（预期：物理先验只防守不赢，需 RL）|

## 结果（盲测 216 局，隔离 BLIND 池）

| 候选 | 盲测分 |
|---|---:|
| V14 SFT（704 宽）| 90.5 / 216 |
| **V16 SFT（832 宽，本版）** | **96.5 / 216** |
| V11（现役线上）| 124 / 216 |

**扩容有效**：修复 readout bug 后，W=832 比 W=704 盲测 +6 分（+6.6%）。但仍低于 V11，SFT 冷启动本身不能超越现役，需要后续 RL。

## 关键 bug 修复（本版最大价值）

**readout_tables 的 `slot_row` 链式赋值 bug**（从 V15 引入）：

```python
# 错误（V15/V16 原版）：slot_row 被设为 2（slot_flip 的值），应设为行号 r
slot_row[lo + k] = slot_flip[lo + k] = 2
# 正确（V14 原版）：
slot_row[lo + k], slot_flip[lo + k], bias_row[lo + k] = r, 2, r
```

影响：对称 bin 和 singles 的 materialize 读 `row[2]` 而非 `row[r]`，权重/bias 错位 → 前向错乱。V15 的「PPO 退化」和「物理先验 0/48」**真正根因是这个 bug，而非之前归因的「对手池=教师本身」**。修复后 V16 export 导出 V14 SFT 权重 bench 21/48（= V14 基线），SFT val loss 从 5.16 降到 4.04。

**教训**：升级代码时改写 `readout_tables`，从三元组赋值误写成链式赋值污染了 `slot_row`。diff 新旧 player.cpp 的 `slot_row` 数组是快速定位法。

## 文件

- `net.py` — 2 层宽 Z2 + skip，W=832
- `sft.py` — SFT 冷启动（复用 V13 教师数据）
- `export.py` + `actor.hpp` — int8 + 20bit 打包导出
- `bench.py` + `select.py` — 隔离盲测选型
- `candidate/` — 物理先验冷启动的 player.cpp + weights.npz

## 下一步（P1）

1. SFT 盲测验收（本轮进行中）
2. 手写单步 LSTM（`_LSTMCell`）+ 零初始化残差门控 DynGRU，实现「局内读人切打法」
3. 截断 TBPTT + 特权对手建模头逼出记忆
