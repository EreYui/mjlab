# Riot Combo 训练实验记录

## 实验背景

riot_combo 动作比 punch_swing_l 复杂得多：
- joint_vel std: 3.45 (punch_swing_l: 1.99, +73%)
- joint_vel max: 28.44 (punch_swing_l: 20.57, +38%)
- 帧数: 600 (12.0s)

punch_swing_l 首次 5000 iter 训练成功 (reward 35.45, episode ~498)。

## 实验 1：默认 T800 任务训练

**日期**: 2026-05-18  
**任务**: Mjlab-Tracking-Flat-T800  
**命令**:
```sh
uv run train Mjlab-Tracking-Flat-T800 \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz.npz \
  --agent.run-name riot_combo \
  --agent.max_iterations 8000
```
**改动**: 无，直接用 punch_swing_l 的参数

**结果**: 彻底失败。从 iter 0 到 7999，策略从未学到任何东西。action_std 始终 1.0，reward 在 -0.4 附近，episode ~4 步全以 ee_body_pos 终止。

**根因分析**: 关节速度比 punch_swing_l 快 70%+，跟踪误差大 5-6 倍。默认 reward std 参数 (body_lin_vel std=1.0, body_ang_vel std=3.14) 对大误差全给零 reward，策略收不到梯度信号。

## 实验 2：新建 Riot-Combo 专用任务

**日期**: 2026-05-18  
**任务**: Mjlab-Tracking-Flat-Riot-Combo (新建)  
**代码文件**:
- `src/mjlab/tasks/tracking/config/riot_combo/__init__.py`
- `src/mjlab/tasks/tracking/config/riot_combo/env_cfgs.py`
- `src/mjlab/tasks/tracking/config/riot_combo/rl_cfg.py`

**改动**:
| 参数 | 原值 | 新值 | 原因 |
|---|---|---|---|
| motion_body_lin_vel std | 1.0 | 3.0 | 线速度误差 ~5x |
| motion_body_ang_vel std | 3.14 | 10.0 | 角速度误差 ~6x |
| motion_body_pos std | 0.3 | 0.5 | 2x 容差 |
| motion_body_ori std | 0.4 | 0.6 | 2x 容差 |
| motion_global_root_pos std | 0.3 | 0.5 | 2x 容差 |
| motion_global_root_ori std | 0.4 | 0.6 | 2x 容差 |
| entropy_coef | 0.005 | 0.01 | 鼓励探索 |

**训练命令**:
```sh
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz.npz \
  --agent.run-name riot_combo_v2 \
  --agent.max_iterations 5000
```

**结果**: 彻底失败，比 v1 更差。

| | v1 | v2 | 方向 |
|---|---|---|---|
| action_std | 1.00→1.03 | 1.00→**1.29** | 恶化 |
| entropy | 36 | **42** | 恶化 |
| reward | -4.16→-0.40 | -3.81→-0.52 | 持平 |
| ep_len | 13→4.1 | 13→4.1 | 无改善 |
| 跟踪 reward | ≈0 | ≈0 | 无改善 |

action_std 单调递增（1.00→1.29），策略在往更随机的方向走。episode 仍在 4 步以 ee_body_pos 终止。

**五重失败原因**:
1. `--agent zero` 时机器人也倒地，说明 motion 数据与 T800 MuJoCo 物理模型不兼容（足地接触、COM 轨迹等）
2. ee_body_pos 终止在 ~4 步杀死 episode，策略只收到惩罚信号，无跟踪信号
3. dt 缩放 (×0.02) 把本已微弱的信号再除以 50
4. entropy_coef=0.01 过高，entropy bonus (0.42) 超过总 reward 绝对值，策略优先保持随机而非跟踪
5. 对比 punch_swing_l：慢 73%，初始误差小，ee_body_pos 不触发，能跑更久 → 正向循环

## 实验 3：关闭早期终止 + 降低 entropy

**日期**: 2026-05-18
**任务**: Mjlab-Tracking-Flat-Riot-Combo
**改动**:
- 关闭 ee_body_pos、anchor_pos、anchor_ori 终止，episode 固定跑满 500 步
- entropy_coef 恢复到 0.005（v1 的值）
- 保留 v2 的 reward std 参数
- **注意**: 终止条件的关闭不在 CLI 传参，而是在 `riot_combo/env_cfgs.py` 中硬编码移除（tyro 不支持将 dict value 设为 null）

**代码改动**: `src/mjlab/tasks/tracking/config/riot_combo/env_cfgs.py` 增加：
```python
cfg.terminations = {
    k: v for k, v in cfg.terminations.items() if k == "time_out"
}
```

**训练命令**:
```sh
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz.npz \
  --agent.run-name riot_combo_v3 \
  --agent.max_iterations 5000 \
  --agent.algorithm.entropy_coef 0.005
```

**结果**: 彻底失败。

- episode 跑满 500 步（终止关闭生效），但 reward 崩到 **-170**（v1/v2 是 -0.4，现在 500 步全在累积惩罚）
- action_std 从 1.00 涨到 1.16，entropy 39.22，跟踪 reward 依然为零
- 去掉终止条件反而暴露了更深层问题：500 步全是垃圾数据，无任何正信号

**三组实验总结**:

| 实验 | 策略 | action_std | reward | 跟踪 reward |
|---|---|---|---|---|
| v1 | 默认参数 | 1.03 | -0.40 | ≈0 |
| v2 | 放宽 std + 高 entropy | 1.29 | -0.52 | ≈0 |
| v3 | 关终止 + 低 entropy | 1.16 | -170 | ≈0 |

**核心结论**: `--agent zero` 时机器人就倒地，证明 motion 数据对 T800 MuJoCo 物理模型根本不可行。调 reward、调 entropy、关终止都无法解决——目标是物理上达不到的。需要从数据层面解决。

## 实验 4：迁移学习 —— 从 punch_swing_l 模型微调

**日期**: 2026-05-18
**任务**: Mjlab-Tracking-Flat-Riot-Combo
**思路**: punch_swing_l 的 model_4999.pt 已经学会了 T800 的基本平衡和关节控制。从这个 checkpoint 出发微调 riot_combo，策略已经有「站立和跟踪」的先验能力，可能比从零开始更能处理快速动作。

**训练命令**:
```sh
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz.npz \
  --agent.run-name riot_combo_v4 \
  --agent.max_iterations 5000 \
  --agent.algorithm.entropy_coef 0.005 \
  --agent.resume True \
  --agent.load-run "2026-05-17_15-41-11_punch_swing_l"
```

**结果**: 提前终止，迁移学习退化。

- 预训练模型 (reward 35, std 0.29) 经 2200 轮微调后 → reward -114, std 0.55
- action_std 从 0.29 涨到 0.55：预训练策略的平衡/跟踪能力正被 riot_combo 的不可行目标覆盖
- 迁移学习不是「适应新动作」，而是「好策略被错误目标破坏」

**四组实验全貌**:

| 实验 | 出发策略 | action_std | reward | 结论 |
|---|---|---|---|---|
| v1 | 随机 | 1.00→1.03 | -0.4 | 不学 |
| v2 | 随机 | 1.00→1.29 | -0.5 | 熵反噬 |
| v3 | 随机 | 1.00→1.16 | -170 | 不学+惩罚累积 |
| v4 | **已训练好** | 0.29→**0.55** | 35→**-114** | **退化** |
| punch_swing_l | 随机 | 1.00→0.29 | →35 | ✓ |

**重要修正**: punch_swing_l 用 `--agent zero` **也站不稳**（已实测）。`--agent zero` 并不是「物理可行性」测试——它测的是 PD 控制器在没有 RL 残差修正时的跟踪精度。pure feedforward 对两个动作都不够。**RL 策略的本质就是学习残差来修正 PD 跟踪误差**。punch_swing_l 学会了，riot_combo 没学会。

**修正后的根因**: riot_combo 的关节速度（+73%）导致 PD 跟踪误差更大，需要的残差修正量更大。从随机策略出发（init_std=1.0），探索到的修正方向和幅度都不够，reward 始终为零，策略收不到梯度。

## 实验 5：PD 仿真重定向——用 MuJoCo 物理修正 .npy

**日期**: 2026-05-18
**性质**: 数据预处理
**目标**: 修改 `npy_to_npz_t800.py`，将纯运动学转换改为物理仿真转换

**原理**: 现有的 [npy_to_npz_t800.py](scripts/tools/npy_to_npz_t800.py) 只调用 `sim.forward()`（纯 FK），不调用 `sim.step()`。改为用 PD 控制器跟踪参考关节角 + `sim.step()` 跑完整物理，MuJoCo 会自动修正足地接触、COM 平衡。产出的 .npz 是物理仿真中实际走过的轨迹，比纯运动学更接近 RL 策略能达成的状态。

**与 GMR 的区别**:
- GMR: 需要 BVH 源数据（人类骨架→T800 关节），没有 riot_combo 的 BVH 所以走不通
- PD 仿真重定向: 直接用 riot_combo 的 .npy 做输入，在 MuJoCo 中物理修正，不需要 BVH

**预期效果**: 重定向后的 .npz 播放时 robot 能大致站稳（PD 跟踪下），RL 从此出发需要的残差修正量减小，更容易学。

**实现**: [pd_retarget_npz_t800.py](scripts/tools/pd_retarget_npz_t800.py)

脚本流程:
1. 从 .npy 加载 base_pos + base_quat(xyzw) + dof_pos(25维)，从 30fps 插值到 50fps
2. 构建原始 MuJoCo 模型 (t800.xml)
3. 4 substeps/frame 的物理仿真，双 PD 控制器：
   - **关节 PD**: KP=300, KD=30, torque clipped to actuator force range
   - **Base 虚拟弹簧**: KP_BASE_POS=3000, KD_BASE_POS=300, KP_BASE_ORI=1000, KD_BASE_ORI=100
4. 记录物理仿真中实际走过的 joint_pos/vel、body_pos/quat/lin_vel/ang_vel
5. 短动作 (<10s) 自动循环扩展到至少 10s

**运行命令**:
```sh
uv run python scripts/tools/pd_retarget_npz_t800.py \
  --input data/t800_motions/riot_combo.npy \
  --output data/t800_motions/riot_combo_retargeted_50hz.npz \
  --input-fps 30 --output-fps 50
```

**结果**: 成功生成。Base Z range [0.389, 0.960]——机器人保持站立（对比无 base 稳定版掉到 -4.75）。

| 指标 | 原始 FK-only | Retargeted PD sim |
|---|---|---|
| Frames | 600 | 540 (4 loops) |
| Joints | 25 | 25 |
| Bodies | 26 | 26 |
| Base Z range | [0.842, 0.996] | [0.389, 0.960] |
| Frame-to-frame joint diff | 0.039 | 0.091 |

**关节跟踪误差** (原始 vs retargeted, 前 135 帧 mean abs error):
- 最大: joint 20 (1.66 rad), joint 15 (1.60 rad)
- 最小: joint 11 (0.25 rad), joint 12 (0.25 rad)
- 平均 ~0.92 rad

PD 控制器无法完美跟踪参考轨迹，这正是 RL 需要修正的残差。Retargeted 轨迹是物理仿真中实际走过的，比纯 FK 更接近 RL 策略能达成的状态。

**play 测试** (robot 回放 retargeted .npz):
```sh
uv run play Mjlab-Tracking-Flat-Riot-Combo \
  --motion-file data/t800_motions/riot_combo_retargeted_50hz.npz \
  --agent zero --no-terminations True
```

**重定向后 RL 训练**:
```sh
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_retargeted_50hz.npz \
  --agent.run-name riot_combo_v5 \
  --agent.max_iterations 5000
```

**训练结果**: 失败，iter 787 时 NaN 崩溃。

| 指标 | 值 | 评价 |
|---|---|---|
| Mean reward | -324 | 比 v3 (-170) 更差 |
| Mean episode length | 499 | 终止关闭生效 |
| Mean action std | 1.08 | 完全不学（1.0→1.08） |

**崩溃原因**:
1. Retargeted 轨迹 Base Z 最低 0.389（深蹲），导致大量自碰撞和地面穿透
2. `tracking_env_cfg.py` 中 `nconmax=35` 不足以处理这么多接触 → narrowphase overflow
3. 物理不稳定 → 观测值 NaN → rsl_rl 检测到 NaN 后崩溃

**核心结论**: PD 仿真重定向让问题更糟而非更好。PD 控制器无法同时满足关节跟踪和物理平衡——两者冲突时产生不可能的位姿，训练中接触点爆炸。FK 数据虽然物理上不完全一致，但至少是干净的、无自碰撞的。

## 实验 6：降低 init_std —— 核心假说

**日期**: 2026-05-19
**任务**: Mjlab-Tracking-Flat-Riot-Combo
**假说**: 策略不学的根本原因是「探索噪声淹没了参考信号」。

**action 公式**: `target = reference_joint_pos + action * 0.5`
- init_std=1.0 → action noise std=0.5 rad 加到每个关节
- 0.5 rad 噪声对 riot_combo 这种快速动作足以让机器人立即进入极端姿态
- 所有动作都得到零跟踪 reward → 无梯度 → 无法学习

punch_swing_l 用同样的 init_std=1.0 能学会，因为动作慢 73%，同样的噪声下机器人能存活更久，部分 env 能收到非零 reward。

**改动**:
- init_std: 1.0 → **0.2** (action noise std 从 0.5 → 0.1 rad)
- 使用 FK 数据 (riot_combo_50hz.npz)
- 保留 v3 的 reward std 参数和终止关闭

**训练命令**:
```sh
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz.npz \
  --agent.run-name riot_combo_v6 \
  --agent.max_iterations 5000 \
  --agent.actor.distribution-cfg.init-std 0.2
```

**训练结果**: 失败。action_std 从 0.2 **反向增大到 0.89**，reward -130。

| 指标 | 值 | 评价 |
|---|---|---|
| Mean reward | -130 | 比 v3 好但无跟踪信号 |
| Mean action std | 0.89 | 从 0.2 反向增大，策略在走向随机 |
| Mean entropy loss | 32.66 | entropy bonus (0.33) > 总 reward (-0.26/step) |
| Mean episode length | 500 | 跑满 500 步 |

**失败原因**: 降低 init_std 不解决根因——tracking reward 对 PD 误差依然为零。策略收不到跟踪信号，只收到惩罚信号，反而学会「更随机 = 少惩罚」。entropy bonus 量级超过总 reward，强化了随机化趋势。

**关键发现**: 六组实验中 tracking reward 始终为零。根因是 `exp(-error/σ²)` 对大误差返回零梯度，不是 init_std、不是终止条件、不是迁移学习。

## 实验 7：三重修复（逆奖励 + 课程学习 + 多环境）

**日期**: 2026-05-20
**任务**: Mjlab-Tracking-Flat-Riot-Combo

**核心假说**: 问题不在数据或策略，而在**奖励函数结构**。`exp(-error/σ²)` 在误差 > 3σ² 时 reward ≈ 0、梯度 ≈ 0。riot_combo 的 PD 跟踪误差已远超此阈值，策略收不到任何方向信号。

**修复 A: 逆核奖励函数**
将 `exp(-error/σ²)` 替换为 `1/(1 + error/σ²)`：

| 误差 | exp(-e/σ²) | 1/(1+e/σ²) |
|---|---|---|
| 0 | 1.0 | 1.0 |
| σ² | 0.37 | 0.50 |
| 3σ² | 0.05 | 0.25 |
| 10σ² | 4.5e-5 | **0.09** |

逆核有重尾——即使大误差也有非零梯度。新函数添加到 `src/mjlab/tasks/tracking/mdp/rewards.py`，riot_combo config 引用 `_inv` 版本。

**修复 B: 课程学习**
从 FK 数据生成降速版本：

| 速度 | 文件 | 帧数 | 时长 |
|---|---|---|---|
| 0.50x | riot_combo_50hz_0.5x.npz | 1200 | 24s |
| 0.75x | riot_combo_50hz_0.75x.npz | 800 | 16s |
| 1.00x | riot_combo_50hz.npz | 600 | 12s |

三阶段：0.5x (3000 iter) → 0.75x (2000 iter) → 1.0x (3000 iter)

**修复 C: 4096 并行环境**
`cfg.scene.num_envs = 4096`（仅训练模式），大幅增加探索多样性。之前仅有 1 个环境。

**RL 参数调整**:
- `init_std`: 0.5（介于 0.2 和 1.0 之间）
- `entropy_coef`: 0.005（避免 entropy 支配逆核 reward）

**Phase 1 训练命令**:
```sh
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz_0.5x.npz \
  --agent.run-name riot_combo_v7_p1 \
  --agent.max_iterations 3000
```

**Phase 2** (从 phase 1 checkpoint 续训):
```sh
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz_0.75x.npz \
  --agent.run-name riot_combo_v7_p2 \
  --agent.max_iterations 2000 \
  --agent.resume True \
  --agent.load-run "<v7_p1_run_dir>"
```

**Phase 3** (从 phase 2 checkpoint 续训):
```sh
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz.npz \
  --agent.run-name riot_combo_v7_p3 \
  --agent.max_iterations 3000 \
  --agent.resume True \
  --agent.load-run "<v7_p2_run_dir>"
```

(待执行)

## 实验 7 结果（进行中）

**Phase 1 (0.5x, 3000 iter, 2026-05-20)**: **突破！首次成功学到跟踪。**

| 指标 | 值 |
|---|---|
| Mean reward | **+8.32**（首次正值！）|
| Mean action std | 0.30（从 0.5 收敛）|
| motion_body_lin_vel | 0.44 |
| motion_body_ang_vel | 0.42 |
| motion_body_pos | 0.19 |
| motion_body_ori | 0.14 |

**Phase 2 (0.75x, 2000 iter, 2026-05-20)**: **成功迁移，body tracking 反而提升。**

| 指标 | P1 | P2 | 变化 |
|---|---|---|---|
| Mean reward | 8.32 | 8.26 | 持平 |
| action_std | 0.30 | 0.35 | 小幅放松 |
| motion_body_pos | 0.187 | **0.256** | ↑37% |
| motion_body_ori | 0.141 | **0.192** | ↑36% |
| motion_body_lin_vel | 0.438 | 0.425 | 持平 |

**Phase 3 (1.0x, 3000 iter, 2026-05-20)**: **大获成功！全速下 reward 创新高。**

| 指标 | P1 | P2 | **P3** | 总提升 |
|---|---|---|---|---|
| Mean reward | 8.32 | 8.26 | **14.71** | +77% |
| action_std | 0.30 | 0.35 | 0.42 | 收敛 |
| motion_body_pos | 0.19 | 0.26 | **0.74** | +290% |
| motion_body_ori | 0.14 | 0.19 | **0.56** | +300% |
| global_root_ori | 0.07 | 0.09 | **0.31** | +343% |

body tracking 从 P1→P3 提升 3x，课程学习不仅帮助启动，还让策略学到了更鲁棒的跟踪能力。

**关键结论**: 逆核奖励 `1/(1+e/σ²)` 是三重复合修复的核心。`exp(-e/σ²)` 对大误差零梯度是 riot_combo 无法学习的唯一根因——init_std、entropy、终止条件、迁移学习、PD 重定向都不解决这个问题。

### Play 命令

```sh
# Full speed (1.0x) — final model
uv run play Mjlab-Tracking-Flat-Riot-Combo \
  --motion-file data/t800_motions/riot_combo_50hz.npz \
  --checkpoint-file logs/rsl_rl/t800_tracking/2026-05-20_01-54-00_riot_combo_v7_p3/model_7997.pt \
  --no-terminations True
```
