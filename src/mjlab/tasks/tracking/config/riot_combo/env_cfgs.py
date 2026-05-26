"""Riot Combo tracking environment configuration.

Same robot (T800) as the base flat tracking task, but with inverse reward
functions (1/(1+e/σ²)) that provide non-zero gradient even for large tracking
errors, and 4096 parallel environments for exploration diversity.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.tracking import mdp
from mjlab.tasks.tracking.config.t800.env_cfgs import t800_flat_tracking_env_cfg


def riot_combo_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = t800_flat_tracking_env_cfg(has_state_estimation=has_state_estimation, play=play)

  # Replace Gaussian-kernel rewards with inverse-kernel rewards.
  # 1/(1+e/σ²) has much heavier tails than exp(-e/σ²), so the policy
  # always receives non-zero gradient even for large tracking errors.
  cfg.rewards = {
    "motion_global_root_pos": RewardTermCfg(
      func=mdp.motion_global_anchor_position_error_inv,
      weight=0.5,
      params={"command_name": "motion", "std": 0.3},
    ),
    "motion_global_root_ori": RewardTermCfg(
      func=mdp.motion_global_anchor_orientation_error_inv,
      weight=0.5,
      params={"command_name": "motion", "std": 0.4},
    ),
    "motion_body_pos": RewardTermCfg(
      func=mdp.motion_relative_body_position_error_inv,
      weight=1.0,
      params={"command_name": "motion", "std": 0.3},
    ),
    "motion_body_ori": RewardTermCfg(
      func=mdp.motion_relative_body_orientation_error_inv,
      weight=1.0,
      params={"command_name": "motion", "std": 0.4},
    ),
    "motion_body_lin_vel": RewardTermCfg(
      func=mdp.motion_global_body_linear_velocity_error_inv,
      weight=1.0,
      params={"command_name": "motion", "std": 1.0},
    ),
    "motion_body_ang_vel": RewardTermCfg(
      func=mdp.motion_global_body_angular_velocity_error_inv,
      weight=1.0,
      params={"command_name": "motion", "std": 3.14},
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-1e-1),
    "joint_limit": cfg.rewards["joint_limit"],
    "self_collisions": cfg.rewards["self_collisions"],
  }

  # Keep only time-out termination.
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}

  if not play:
    cfg.scene.num_envs = 4096

  return cfg
