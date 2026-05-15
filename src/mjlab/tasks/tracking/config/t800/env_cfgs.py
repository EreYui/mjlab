"""EngineAI T800 flat tracking environment configurations."""

from mjlab.asset_zoo.robots.t800.t800_constants import (
  T800_ACTION_SCALE,
  T800_DFS_JOINT_NAMES,
  T800_MOTION_BODY_NAMES,
  get_t800_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import ResidualRefJointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg


def t800_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create T800 flat terrain tracking configuration."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_t800_robot_cfg()}

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="LINK_BASE", entity="robot"),
    secondary=ContactMatch(
      mode="subtree", pattern="LINK_BASE", entity="robot"
    ),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (self_collision_cfg,)

  # Use residual action with DFS joint order.
  cfg.actions = {
    "joint_pos": ResidualRefJointPositionActionCfg(
      entity_name="robot",
      actuator_names=list(T800_DFS_JOINT_NAMES),
      scale=T800_ACTION_SCALE,
      command_name="motion",
      preserve_order=True,
    )
  }

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "LINK_BASE"
  motion_cmd.body_names = T800_MOTION_BODY_NAMES

  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_foot_(toe|heel)_collision$"
  cfg.events["base_com"].params["asset_cfg"].body_names = ("LINK_BASE",)

  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "LINK_ANKLE_ROLL_L",
    "LINK_ANKLE_ROLL_R",
    "LINK_ELBOW_YAW_L",
    "LINK_ELBOW_YAW_R",
  )

  cfg.viewer.body_name = "LINK_BASE"

  if not has_state_estimation:
    new_actor_terms = {
      k: v
      for k, v in cfg.observations["actor"].terms.items()
      if k not in ["motion_anchor_pos_b", "base_lin_vel"]
    }
    cfg.observations["actor"] = ObservationGroupCfg(
      terms=new_actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  cfg.sim.nconmax = 100
  cfg.sim.njmax = 500

  return cfg
