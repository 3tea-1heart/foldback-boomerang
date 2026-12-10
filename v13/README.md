# V13 直接神经策略

V9、V10 和 V11 的正式成绩徘徊在相近区间。V12 已经能直接用网络选动作，但在独立对照中仍明显落后于 V11。这次重新采集了强手在同一套官方裁判里的实战示范，检验改善教学数据与加大网络分别能带来多少收益。

## 训练

ApexBoomerang、Hyperion、Opus 在本地分别与九种对手交手。新下载的 Neon Web 75M 和 Neon Antigravity 75M 进入陪练池。六份新下载的公开源码均按官方 Git blob 校验，固定版本与 SHA-256 见 sparring.json。参赛网络使用本项目重新初始化、在这些本地观测和动作上拟合的权重。[ApexBoomerang](https://github.com/bzhxycx/apex-boomerang) · [Hyperion](https://github.com/Chth1z/boomerang-hyperion-v5) · [Opus](https://github.com/C10H16N5O13P3-JKZL/boomerang-policy-net) · [官方社区陪练](https://github.com/chen-006/meow-ai-arena/tree/89e10b51899eed0836ebea72b15adf5cac3c4df0/community/boomerang)

训练用 2,700 场、261,982 帧，验证用另外 324 场、34,111 帧。按种子把整场分到同一侧。动作标签只在裁判会接受该项输入的帧上计入损失，投掷角在朝向对手的方向精细分档。输入含八步来镖预测、十六个走位方向的最近来镖距离和脚下地形、对手出手朝向与局内行为统计。两张网都做镜像增强，宽度分别为 192 和 448，均训练 30 轮，以留出示范损失选检查点。用行级 int8 量化导出，两层 SiLU 网络直接选择走位、出招和方向。

本轮采用了榜二作者在主帖回复里提出的按对手留出评估，采用三分支交叉对战。近身压迫陪练与来镖预测参考短视界讨论中的第 2、4、8 楼。最新的 Kimberlite 帖子介绍了多对手训练和选择性学习高水平行为。这里在自有编码器上训练，三个风格从同一主干起步，再按与兄弟分支、Neon Web、贴脸陪练和 Hyperion 的配对终局得分，分别调整最后一层的出招和方向偏置。[训练与评测隔离的回复](https://arena.meowllm.top/rank/forum/t.html#t_9076433835) · [近身与守镖讨论](https://arena.meowllm.top/rank/forum/t.html#t_182d89bd44) · [三分支训练帖](https://arena.meowllm.top/rank/forum/t.html#t_7b8aedf803) · [Kimberlite 与 Lathe](https://github.com/Alpaca233114514/Lathe)

## 复现

在项目根目录使用带 NumPy 的 Python 运行 `python v13/build_actor.py v13/candidate/weights.npz rebuilt.cpp --style N`，N 取 candidate/selection.json 的 style。加 `--direct` 可导出取消走位及冲刺方向落坑筛选的对照。两个变体均保留基本动作合法性检查。使用官方选手包中的 `python play.py --source ../rebuilt.cpp --preflight --json` 体检。

重新训练时先准备 V9、V11、V12 和 league.py 中列出的第三方陪练，使用官方 C++17 选手包。运行 `python v13/league.py fetch`、`python v13/league.py collect --count 9`、`python v13/league.py collect --start 130120 --count 10 --opponents neonweb antigravity v12`，然后在有 PyTorch 的环境运行 `python v13/train.py` 和 `python v13/tournament.py`。编译使用 GCC，训练使用 RTX 3050 Laptop。逐局记录保存在压缩包中。
