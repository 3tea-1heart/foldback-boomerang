# V14 · Z2 镜像对称网络 + PPO 强化

V9、V10、V11 的正式成绩徘徊在相近区间（+256～+272）。V12/V13 已经能直接用网络选动作，但纯模仿学习的天花板 ≈ 教师平均水平，且盲测明显落后于 V11。这一版从架构和训练两方面同时升级：用 **Z2 镜像对称共享 MLP**（存储参数减半、等效容量翻倍）替代朴素全连接，再用 **特权 Critic + 三分支 + PFSP 的 PPO** 突破模仿学习天花板。

## 网络结构

回旋镖 1v1 关于敌我连线严格左右镜像对称。普通网络把左右镜像局面各学一遍，浪费一半参数。V14 把隐藏层按（偶,奇）镜像对组织：

```
256 → LayerNorm → Z2Linear(256→704) → SiLU
    → LayerNorm → Z2Linear(704→704) → SiLU
    → Z2Readout(704→86)
```

- **Z2 权重共享**：`Z2Linear` 只存偶行，奇行由偶行经输入置换 + 切向反号展开。存储约 36.8 万参数，运行时等效 73.7 万（≈2 倍 V13 的 448 宽）。层归一化（全向量）与镜像置换可交换，等变性严格成立，等价于免费镜像增强。
- **86 维因子化输出**（与 V13 一致）：move 17 + act 5 + throw aim 32 + melee 16 + dash 16。
- **训练期附加头（导出时剥离）**：特权 Critic（256 延迟观测 + 64 零延迟真值 = 320 维）；aux 头 = 对手 4 步后位置回归 + 对手动作 5 类。
- **量化**：三个核心矩阵行级 int8 + 15-bit/码点打包，单文件约 25.2 万码点（预算 26.2 万）。

## 训练

冷启动复用 V13 的 3024 局 SFT 数据（apex/hyperion/opus 三教师 × 9 对手），在 Z2 704 宽主干上训练 30 轮（最优轮验证损失 4.049）。随后接 PPO：

- **对手池**：三分支自博弈 + 脚本陪练（6 风格）+ PFSP 历史快照 + 冻结 SFT 锚，整体胜率监控在 50–60%。
- **三分支奖励塑形**：balanced（纯胜负）/ earlywin（早赢奖励）/ latepen（早输惩罚），同源分流互相内卷。
- **双锚定**：SFT 锚对 move/act 头做 KL 约束（系数 0.02），抑制高频盲目投掷退化；特权 Critic 降低优势估计方差。
- **超参**：256 环境 × 64 步 / update，GAE γ=0.997 λ=0.965，clip 0.84/1.16，lr 1.2e-4→3e-5（cosine），熵系数 0.008。

全部训练在单张 RTX 3050 Laptop 4GB 上完成，约 3 秒 / update。

## 护栏（C++ 部署端）

网络直出动作之外，保留并加强确定性护栏：走位/冲刺落坑掩码、基本动作合法性检查。落坑时按网络 logit 回退至次优安全动作。

## 结果

_（待盲测后填写）_

## 复现

在项目根目录，用 w64devkit GCC 16.2 与 PyTorch 环境：

```sh
# 导出（style=-1 无风格条件）
python v14/export.py v14/candidate/weights.npz v14/candidate/player.cpp --style -1
# 本地体检
python kit/play.py --source v14/candidate/player.cpp --preflight
# 盲测选型（6 未见对手 × 3 种子）
python v14/select.py v14/sft/weights.npz v14/ppo/u0400/balanced.npz ...
```

重新训练：`python v14/sft.py`（SFT），`python v14/ppo.py v14/sft/weights.npz v14/ppo`（PPO）。编译用 `kit/runs/.compiler/w64devkit`。
