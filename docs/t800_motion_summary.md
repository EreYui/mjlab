# T800 动作跟踪训练总结

本分支 (`feat/t800-tracking`) 对 EngineAI T800 人形机器人完成了两个动作的全身跟踪（motion tracking）训练：**punch_swing_l**（左直拳+摆拳）和 **riot_combo**（连击组合），并支持导出 ONNX 模型用于 sim2sim 部署。

## 目录结构

```
mjlab/
├── data/t800_motions/                        # 动作数据（50Hz npz）
│   ├── punch_swing_l_50hz.npz               # 左直拳+摆拳（FK 数据，11s）
│   ├── riot_combo.npy                        # riot_combo 原始 npy（30fps）
│   ├── riot_combo_50hz.npz                  # 连击组合 FK 数据（12s）
│   ├── riot_combo_50hz_0.5x.npz             # 0.5x 降速版（课程学习）
│   ├── riot_combo_50hz_0.75x.npz             # 0.75x 降速版（课程学习）
│   └── riot_combo_retargeted_50hz.npz       # PD 物理仿真重定向（实验产物）
├── scripts/tools/
│   ├── npy_to_npz_t800.py                   # npy → npz FK 转换
│   ├── pd_retarget_npz_t800.py              # PD 物理仿真重定向
│   └── replay_npz_t800.py                   # npz MuJoCo 查看器
├── src/mjlab/
│   ├── asset_zoo/robots/t800/
│   │   ├── t800_constants.py                # 关节参数、actuator、action scale
│   │   └── xmls/t800.xml                   # MuJoCo MJCF 模型
│   ├── envs/mdp/actions/actions.py          # ResidualRefJointPositionAction
│   ├── tasks/tracking/
│   │   ├── mdp/rewards.py                   # 跟踪奖励函数（exp + inv 两族）
│   │   └── config/
│   │       ├── t800/                         # punch_swing_l 任务
│   │       │   ├── __init__.py
│   │       │   ├── env_cfgs.py
│   │       │   └── rl_cfg.py
│   │       └── riot_combo/                   # riot_combo 专用任务
│   │           ├── __init__.py
│   │           ├── env_cfgs.py              # 逆核奖励 + 4096 并行环境
│   │           └── rl_cfg.py               # init_std=0.5
│   └── rl/
│       ├── exporter_utils.py                 # ONNX 导出元数据
│       └── runner.py                         # 训练 runner 基类
└── logs/rsl_rl/t800_tracking/                # 训练日志与模型
    ├── 2026-05-17_15-41-11_punch_swing_l/   # punch_swing_l → model_4999.pt
    └── 2026-05-20_01-54-00_riot_combo_v7_p3/ # riot_combo → model_7997.pt
```

## 两个训练好的动作

### punch_swing_l（左直拳+摆拳）

| 项目 | 值 |
|---|---|
| 源数据 | `data/t800_motions/punch_swing_l_50hz.npz` |
| 关节速度 std | 1.99 rad/s |
| 关节速度 max | 20.57 rad/s |
| 任务 | `Mjlab-Tracking-Flat-T800` |
| 奖励函数 | `exp(-error/σ²)` 高斯核 |
| 训练 iter | 5000 |
| 最终 reward | ~35 |
| action_std | 1.00 → **0.29** |
| 训练模型 | `logs/rsl_rl/t800_tracking/2026-05-17_15-41-11_punch_swing_l/model_4999.pt` |
| ONNX 模型 | `logs/rsl_rl/t800_tracking/2026-05-17_15-41-11_punch_swing_l/2026-05-17_15-41-11_punch_swing_l.onnx` |

动作较慢，PD 跟踪初始误差在 exp 奖励的敏感区间内，**直接使用默认参数一次训练成功**，无需任何特殊配置。

### riot_combo（连击组合）

| 项目 | 值 |
|---|---|
| 源数据 | `data/t800_motions/riot_combo_50hz.npz` |
| 关节速度 std | 3.45 rad/s（比 punch_swing_l 快 73%） |
| 关节速度 max | 28.44 rad/s |
| 任务 | `Mjlab-Tracking-Flat-Riot-Combo`（新建专用任务） |
| 奖励函数 | `1/(1 + error/σ²)` **逆核奖励** |
| 训练 iter | 8000（三阶段课程学习） |
| 最终 reward | **14.71** |
| action_std | 0.50 → **0.42** |
| 并行环境数 | 4096 |
| 训练模型 | `logs/rsl_rl/t800_tracking/2026-05-20_01-54-00_riot_combo_v7_p3/model_7997.pt` |
| ONNX 模型 | `logs/rsl_rl/t800_tracking/2026-05-20_01-54-00_riot_combo_v7_p3/2026-05-20_01-54-00_riot_combo_v7_p3.onnx` |

riot_combo 经过 **7 轮实验**才训练成功。根因是 `exp(-error/σ²)` 对大误差返回零梯度——动作速度比 punch_swing_l 快 73%，PD 跟踪误差远超 exp 敏感区间，策略收不到任何学习信号。

## riot_combo 实验历程

以下是 7 轮实验的完整记录（详见 [docs/riot_combo_experiments.md](docs/riot_combo_experiments.md)）：

| 实验 | 策略 | action_std | reward | 结论 |
|---|---|---|---|---|
| v1 | 默认参数 | 1.00→1.03 | -0.40 | 不学 |
| v2 | 放宽 reward std + 高 entropy | 1.00→1.29 | -0.52 | 熵反噬 |
| v3 | 关闭终止 + 低 entropy | 1.00→1.16 | -170 | 惩罚累积 |
| v4 | 从 punch_swing_l 迁移学习 | 0.29→0.55 | 35→-114 | 策略退化 |
| v5 | PD 物理仿真重定向数据 | 1.0→1.08 | -324 | NaN crash |
| v6 | 降低 init_std=0.2 | 0.20→0.89 | -130 | 反向增大 |
| **v7** | **逆核奖励 + 课程学习 + 4096 envs** | 0.50→0.42 | **14.71** | **成功** |

### v7 的核心三项修复

**1. 逆核奖励函数** `1/(1 + error/σ²)`

| 误差 | exp(-e/σ²) | 1/(1+e/σ²) |
|---|---|---|
| 0 | 1.0 | 1.0 |
| 3σ² | 0.05 | 0.25 |
| 10σ² | 4.5e-5 | **0.09** |

逆核有重尾——即使大误差也有非零梯度，策略始终能收到方向信号。实现在 [src/mjlab/tasks/tracking/mdp/rewards.py](src/mjlab/tasks/tracking/mdp/rewards.py)，riot_combo 的 env_cfgs.py 中引用 `_inv` 版本。

**2. 三阶段课程学习**

从 FK 数据预先生成降速版本，逐步提速：

| 阶段 | 速度 | 文件 | Iter | reward | body_pos | body_ori |
|---|---|---|---|---|---|---|
| P1 | 0.50x | `riot_combo_50hz_0.5x.npz` | 3000 | 8.32 | 0.19 | 0.14 |
| P2 | 0.75x | `riot_combo_50hz_0.75x.npz` | 2000 | 8.26 | 0.26 | 0.19 |
| P3 | 1.00x | `riot_combo_50hz.npz` | 3000 | 14.71 | 0.74 | 0.56 |

**3. 4096 并行环境** + 关闭早期终止

`cfg.scene.num_envs = 4096` 大幅增加探索多样性，同时只保留 time_out 终止（见 [riot_combo/env_cfgs.py](src/mjlab/tasks/tracking/config/riot_combo/env_cfgs.py#L60)）。

## 训练

### 安装

```bash
git clone -b feat/t800-tracking git@github.com:EreYui/mjlab.git
cd mjlab
uv sync
```

验证：

```bash
uv run python -c "
import mjlab.tasks
from mjlab.tasks.registry import list_tasks
print([t for t in list_tasks() if 'T800' in t])
"
# ['Mjlab-Tracking-Flat-T800', 'Mjlab-Tracking-Flat-T800-No-State-Estimation',
#  'Mjlab-Tracking-Flat-Riot-Combo']
```

### punch_swing_l（一次训练）

```bash
uv run train Mjlab-Tracking-Flat-T800 \
  --env.commands.motion.motion-file data/t800_motions/punch_swing_l_50hz.npz \
  --agent.run-name punch_swing_l \
  --agent.max_iterations 5000
```

### riot_combo（三阶段课程学习）

```bash
# Phase 1: 0.5x 速度
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz_0.5x.npz \
  --agent.run-name riot_combo_v7_p1 \
  --agent.max_iterations 3000

# Phase 2: 0.75x（从 P1 checkpoint 续训）
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz_0.75x.npz \
  --agent.run-name riot_combo_v7_p2 \
  --agent.max_iterations 2000 \
  --agent.resume True \
  --agent.load-run "2026-05-20_00-49-58_riot_combo_v7_p1"

# Phase 3: 1.0x 全速（从 P2 checkpoint 续训）
uv run train Mjlab-Tracking-Flat-Riot-Combo \
  --env.commands.motion.motion-file data/t800_motions/riot_combo_50hz.npz \
  --agent.run-name riot_combo_v7_p3 \
  --agent.max_iterations 3000 \
  --agent.resume True \
  --agent.load-run "2026-05-20_01-27-56_riot_combo_v7_p2"
```

训练日志保存在 `logs/rsl_rl/t800_tracking/<timestamp>_<run_name>/`，可通过 TensorBoard 查看：

```bash
uv run tensorboard --logdir logs/rsl_rl/t800_tracking
```

**GPU 显存参考**：3060 6GB → 512~1024 envs；3090 24GB → 4096 envs。OOM 时可传 `--env.scene.num_envs 1024` 降低。

## 可视化查看结果

### play 命令回放训练好的策略

```bash
# punch_swing_l
uv run play Mjlab-Tracking-Flat-Riot-Combo \
  --motion-file data/t800_motions/punch_swing_l_50hz.npz \
  --checkpoint-file logs/rsl_rl/t800_tracking/2026-05-17_15-41-11_punch_swing_l/model_4999.pt

# riot_combo
uv run play Mjlab-Tracking-Flat-Riot-Combo \
  --motion-file data/t800_motions/riot_combo_50hz.npz \
  --checkpoint-file logs/rsl_rl/t800_tracking/2026-05-20_01-54-00_riot_combo_v7_p3/model_7997.pt
```

### 对比：纯 PD 控制器（不加载策略）

```bash
uv run play Mjlab-Tracking-Flat-Riot-Combo \
  --motion-file data/t800_motions/riot_combo_50hz.npz \
  --agent zero --no-terminations True
```

`--agent zero` 展示纯 PD feedforward 跟踪效果，用于对比 RL 策略的提升。

### 录制视频

```bash
uv run play Mjlab-Tracking-Flat-Riot-Combo \
  --motion-file data/t800_motions/riot_combo_50hz.npz \
  --checkpoint-file logs/rsl_rl/t800_tracking/2026-05-20_01-54-00_riot_combo_v7_p3/model_7997.pt \
  --video True --video-length 600
```

### replay 脚本查看 npz 中的 ghost 参考轨迹

```bash
uv run python scripts/tools/replay_npz_t800.py \
  --input data/t800_motions/riot_combo_50hz.npz
```

**Viewer 操作**：左键拖拽旋转 | 右键拖拽平移 | 滚轮缩放 | `2` visual mesh | `3` collision 体积 | ESC 退出。

## 导出模型用于 sim2sim

### 自动导出

训练时每次保存 checkpoint 都会自动导出 ONNX 模型，代码在 [src/mjlab/tasks/tracking/rl/runner.py](src/mjlab/tasks/tracking/rl/runner.py#L61-L117)。已导出的模型：

```
logs/rsl_rl/t800_tracking/2026-05-17_15-41-11_punch_swing_l/
  └── 2026-05-17_15-41-11_punch_swing_l.onnx

logs/rsl_rl/t800_tracking/2026-05-20_01-54-00_riot_combo_v7_p3/
  └── 2026-05-20_01-54-00_riot_combo_v7_p3.onnx
```

### ONNX 模型接口

导出的模型是打包模型（内含 RL 策略 + 完整运动参考轨迹）：

| 输入 | 形状 | 说明 |
|---|---|---|
| `obs` | `[1, obs_dim]` | actor 观测向量 |
| `time_step` | `[1, 1]` | 当前时间步（整数），自动 clamp |

| 输出 | 形状 | 说明 |
|---|---|---|
| `actions` | `[1, 25]` | RL 策略的残差关节目标 |
| `joint_pos` | `[1, 25]` | 当前帧参考关节位置 |
| `joint_vel` | `[1, 25]` | 当前帧参考关节速度 |
| `body_pos_w` | `[1, 78]` | 当前帧 26 个 body 的参考位置 |
| `body_quat_w` | `[1, 104]` | 当前帧 26 个 body 的参考姿态 (wxyz) |
| `body_lin_vel_w` | `[1, 78]` | 当前帧 26 个 body 的线速度 |
| `body_ang_vel_w` | `[1, 78]` | 当前帧 26 个 body 的角速度 |

### 元数据

每个 `.onnx` 携带完整元数据（[exporter_utils.py](src/mjlab/rl/exporter_utils.py)），可通过 ONNX Runtime 读取：

```python
import onnx
model = onnx.load("path/to/model.onnx")
for prop in model.metadata_props:
    print(f"{prop.key}: {prop.value}")
```

| 字段 | 说明 |
|---|---|
| `joint_names` | 25 个关节名称 |
| `joint_stiffness` | 每个关节的 PD 刚度 |
| `joint_damping` | 每个关节的 PD 阻尼 |
| `default_joint_pos` | 默认关节位置 |
| `action_scale` | 动作缩放因子（25 维） |
| `observation_names` | 观测向量各维度名称 |
| `anchor_body_name` | 锚点身体名称 |
| `body_names` | 跟踪的身体名称列表 |

### sim2sim 部署

**动作空间**：T800 使用 `ResidualRefJointPositionAction`，策略输出残差叠加到参考轨迹上：

```
target_joint_pos = reference_joint_pos + actions * action_scale
```

`action_scale` 默认为每关节 0.5 rad（定义在 [t800_constants.py](src/mjlab/asset_zoo/robots/t800/t800_constants.py)）。

**部署伪代码**：

```python
import onnxruntime as ort

session = ort.InferenceSession("model.onnx")

for t in range(max_steps):
    outputs = session.run(None, {"obs": obs, "time_step": t})
    actions, ref_joint_pos, ref_joint_vel = outputs[0], outputs[1], outputs[2]

    # 残差控制
    target_pos = ref_joint_pos + actions * action_scale

    # PD 跟踪（用元数据中的 stiffness/damping）
    torque = stiffness * (target_pos - current_joint_pos) + damping * (ref_joint_vel - current_joint_vel)

    # 执行 torque，获取下一帧 obs
```

## 关键指标解读

| 指标 | 含义 | 理想值 |
|---|---|---|
| `Mean reward` | 总奖励 | >2.0 良好 |
| `Mean episode length` | 平均存活步数 | 接近 500（=10s/0.02s） |
| `motion_body_pos` | body 位置跟踪误差 | <0.3 |
| `motion_body_ori` | body 朝向跟踪误差 | <0.3 |
| `motion_body_lin_vel` | 线速度跟踪误差 | <0.5 |
| `motion_body_ang_vel` | 角速度跟踪误差 | <0.5 |
| `action_std` | 策略探索标准差 | 收敛到 <0.5 |

## 调参指南

### 训练不收敛 / reward 不涨

根因通常是 `exp(-error/σ²)` 对大误差零梯度。解决：
- 换用逆核奖励 `1/(1 + error/σ²)`（参考 [riot_combo/env_cfgs.py](src/mjlab/tasks/tracking/config/riot_combo/env_cfgs.py)）
- 从降速版本开始课程学习

### 机器人很快摔倒

- 关闭早期终止只保留 `time_out`（[riot_combo/env_cfgs.py:60](src/mjlab/tasks/tracking/config/riot_combo/env_cfgs.py#L60)）
- 降低 `init_std`（[riot_combo/rl_cfg.py:15](src/mjlab/tasks/tracking/config/riot_combo/rl_cfg.py#L15)）
- 放宽 `ee_body_pos` 终止阈值

### 动作抖动严重

- 增大 `action_rate_l2` 惩罚权重（默认 `-0.1`，可调到 `-0.5`）
- 降低 actuator 的 stiffness / damping（[t800_constants.py](src/mjlab/asset_zoo/robots/t800/t800_constants.py)）
