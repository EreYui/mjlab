# T800 Motion Tracking

本分支 (`feat/t800-tracking`) 实现了 EngineAI T800 人形机器人在 mjlab 框架下的全身动作跟踪（motion tracking）训练。

## 目录结构

```
mjlab/
├── data/t800_motions/                    # 预转换的 npz 动作数据（50Hz）
│   ├── punch_swing_l_50hz.npz           # 左摆拳（1.9s 原始，循环扩展到 11s）
│   └── riot_combo_50hz.npz             # 连击组合（2.7s 原始，循环扩展到 12s）
├── scripts/tools/
│   ├── npy_to_npz_t800.py              # npy → npz 转换脚本
│   └── replay_npz_t800.py             # npz 可视化回放工具
├── src/mjlab/
│   ├── asset_zoo/robots/t800/           # T800 机器人定义
│   │   ├── t800_constants.py           # 关节参数、actuator 配置、action scale
│   │   └── xmls/t800.xml              # MuJoCo MJCF 模型
│   ├── envs/mdp/actions/actions.py     # ResidualRefJointPositionAction（残差动作）
│   └── tasks/tracking/config/t800/     # 训练任务配置
│       ├── __init__.py                 # 任务注册
│       ├── env_cfgs.py                 # 环境配置（reward/termination/观测等）
│       └── rl_cfg.py                   # PPO 超参数
└── logs/rsl_rl/t800_tracking/           # 训练日志（不 commit）
```

## 安装

```bash
git clone -b feat/t800-tracking git@github.com:EreYui/mjlab.git
cd mjlab
uv sync
```

验证安装：

```bash
uv run python -c "
import mjlab.tasks
from mjlab.tasks.registry import list_tasks
print([t for t in list_tasks() if 'T800' in t])
"
# 应输出: ['Mjlab-Tracking-Flat-T800', 'Mjlab-Tracking-Flat-T800-No-State-Estimation']
```

## 动作数据

### 已有数据（npy 格式，已重定向到 T800）

| 文件 | 动作 | 原始时长 | 训练难度 |
|---|---|---|---|
| `Punch_Swing_L.npy` | 左摆拳 | 1.9s | ⭐ 最简单 |
| `riot_combo.npy` | 连击组合拳 | 2.7s | ⭐⭐ 中等 |

### 未重定向数据（BVH 格式，暂不可用）

| 文件 | 动作 | 时长 | 训练难度 |
|---|---|---|---|
| `zhiquan_quanji_001.bvh` | 直拳全击 | 23.6s | ⭐⭐⭐ |
| `540huixuantitui_001.bvh` | 540°回旋踢 | 32.7s | ⭐⭐⭐⭐ 最难 |

BVH 文件是通用 mocap 骨架（含手指等 60+ 关节），需要先做运动重定向（retargeting）到 T800 的 25 关节才能使用。

### npy 数据格式

每帧 40 列：
- `[0:3]` base_pos (x, y, z)
- `[3:7]` base_quat (w, x, y, z) — 注意是 wxyz 格式
- `[7:32]` joint_pos (25 个关节，DFS 顺序)
- `[32:36]` contacts (未使用)
- `[36:40]` padding (未使用)

帧率：30 fps

## 数据转换（npy → npz）

将 npy 动作数据转换为 mjlab MotionLoader 期望的 npz 格式：

```bash
uv run python scripts/tools/npy_to_npz_t800.py \
  --input /path/to/motion.npy \
  --output data/t800_motions/output_50hz.npz \
  --input-fps 30 \
  --output-fps 50 \
  --min-duration 10.0 \
  --bridge-frames 20
```

参数说明：
- `--input-fps`：原始 npy 的帧率（默认 30）
- `--output-fps`：输出帧率，需匹配训练控制频率（默认 50 = 1/(0.005×4)）
- `--min-duration`：最短轨迹时长，短动作会循环拼接到此长度（默认 10s）
- `--bridge-frames`：循环拼接时的过渡帧数（默认 20）

转换过程会在 MuJoCo 中回放动作并记录所有 body 的位姿/速度，确保数据与物理模型一致。

## 可视化查看动作数据

用 MuJoCo viewer 回放 npz 文件：

```bash
# 查看左摆拳
uv run python scripts/tools/replay_npz_t800.py \
  --input data/t800_motions/punch_swing_l_50hz.npz

# 查看连击组合
uv run python scripts/tools/replay_npz_t800.py \
  --input data/t800_motions/riot_combo_50hz.npz
```

Viewer 操作：
- 鼠标左键拖动旋转视角
- 鼠标右键拖动平移
- 滚轮缩放
- ESC 或关闭窗口退出
- 按 `2` 显示 visual mesh，按 `3` 显示 collision 体积

## 开始训练

### 冒烟测试（验证环境能跑）

```bash
uv run python -m mjlab.scripts.train Mjlab-Tracking-Flat-T800 \
  --env.commands.motion.motion-file data/t800_motions/punch_swing_l_50hz.npz \
  --env.scene.num-envs 64 \
  --agent.max-iterations 5 \
  --agent.run-name smoke_test \
  --agent.logger tensorboard
```

### 正式训练

```bash
uv run python -m mjlab.scripts.train Mjlab-Tracking-Flat-T800 \
  --env.commands.motion.motion-file data/t800_motions/punch_swing_l_50hz.npz \
  --env.scene.num-envs 1024 \
  --agent.max-iterations 5000 \
  --agent.run-name punch_swing_l \
  --agent.logger tensorboard
```

GPU 显存参考：
- 3060 6GB：num-envs 512~1024
- 3090 24GB：num-envs 4096
- 如果 OOM，降低 num-envs

训练日志保存在 `logs/rsl_rl/t800_tracking/<timestamp>_<run_name>/`。

### 查看 TensorBoard

```bash
uv run tensorboard --logdir logs/rsl_rl/t800_tracking
```

## 查看训练结果

加载 checkpoint 回放策略效果：

```bash
uv run python -m mjlab.scripts.play Mjlab-Tracking-Flat-T800 \
  --motion-file data/t800_motions/punch_swing_l_50hz.npz \
  --checkpoint-file logs/rsl_rl/t800_tracking/<run_dir>/model_999.pt
```

用 zero agent 只看 ghost 参考动作（不加载策略）：

```bash
uv run python -m mjlab.scripts.play Mjlab-Tracking-Flat-T800 \
  --motion-file data/t800_motions/punch_swing_l_50hz.npz \
  --agent zero \
  --no-terminations True
```

## 根据训练结果调参

### 关键指标解读

| 指标 | 含义 | 理想值 |
|---|---|---|
| `Mean reward` | 总奖励 | 越高越好，>2.0 为良好 |
| `Mean episode length` | 平均存活步数 | 越接近 500（=10s/0.02s）越好 |
| `error_anchor_pos` | base 位置误差 | <0.1m |
| `error_body_rot` | body 朝向误差 | <0.2 rad |
| `Episode_Termination/time_out` | 活到 episode 结束的次数 | 越高越好 |
| `Episode_Termination/ee_body_pos` | 末端偏离导致的终止 | 越低越好 |

### 常见问题与调整

#### 1. 机器人很快摔倒（episode length < 50）

**调整文件**：`src/mjlab/tasks/tracking/config/t800/env_cfgs.py`

```python
# 放宽 termination 阈值（默认 0.25，可调到 0.5）
cfg.terminations["ee_body_pos"].params["body_names"] = (...)
cfg.terminations["ee_body_pos"].params["threshold"] = 0.5  # 加这行

cfg.terminations["anchor_pos"].params["threshold"] = 0.5   # 加这行
```

#### 2. 训练不收敛 / reward 不涨

**调整文件**：`src/mjlab/tasks/tracking/config/t800/rl_cfg.py`

```python
# 降低学习率
learning_rate=5.0e-4,  # 默认 1e-3

# 增加 mini batch
num_mini_batches=8,    # 默认 4
```

#### 3. 动作抖动严重

**调整文件**：`src/mjlab/tasks/tracking/config/t800/env_cfgs.py`（在 `make_tracking_env_cfg()` 返回的 rewards 里）

在 `env_cfgs.py` 的 `t800_flat_tracking_env_cfg()` 函数里加：

```python
cfg.rewards["action_rate_l2"].weight = -0.5  # 默认 -0.1，加大惩罚
```

#### 4. 想减少外力干扰（早期训练更稳定）

**调整文件**：`src/mjlab/tasks/tracking/config/t800/env_cfgs.py`

```python
# 降低推力频率或直接关闭
cfg.events["push_robot"].interval_range_s = (3.0, 8.0)  # 默认 (1.0, 3.0)
# 或者直接删除
cfg.events.pop("push_robot", None)
```

#### 5. 想调整 action scale（残差幅度）

**调整文件**：`src/mjlab/asset_zoo/robots/t800/t800_constants.py`

```python
T800_ACTION_SCALE = {
    "J00_HIP_PITCH_L": 0.5,   # 值越大，策略能施加的残差越大
    ...
}
```

#### 6. 想调整 actuator 刚度/阻尼（PD 控制器参数）

**调整文件**：`src/mjlab/asset_zoo/robots/t800/t800_constants.py`

各 `BuiltinPositionActuatorCfg` 的 `stiffness` 和 `damping` 字段。刚度越高跟踪越紧但越容易振荡。

## 训练建议

1. **先从最简单的动作开始**：`punch_swing_l_50hz.npz`
2. **初期放宽 termination**：让机器人有更多时间学习平衡
3. **观察 episode length 趋势**：如果稳步增长说明在学习
4. **5000 iter 后看效果**：如果 reward 还在涨就继续跑
5. **换难度更高的动作前**：确保简单动作能跟踪到 >80% episode 存活率
