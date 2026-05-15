"""EngineAI T800 constants."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

T800_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "t800" / "xmls" / "t800.xml"
)
assert T800_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(T800_XML))


##
# Actuator config.
# Values from engineai whole_body_tracking t800.py.
##

ARMATURE_Q300H_L = 0.2427264
ARMATURE_Q300H = 0.14110848
ARMATURE_Q200H = 0.0448737
ARMATURE_Q50H = 0.0354625
ARMATURE_Q25H = 0.00671625

EFFORT_LIMIT_Q300H_L = 415.0
EFFORT_LIMIT_Q300H = 370.0
EFFORT_LIMIT_Q200H = 222.0
EFFORT_LIMIT_Q50H = 160.0
EFFORT_LIMIT_Q25H = 52.0

STIFFNESS_Q300H_L = 180.0
STIFFNESS_Q300H = 100.0
STIFFNESS_Q200H = 100.0
STIFFNESS_Q50H = 40.0
STIFFNESS_Q25H = 50.0

DAMPING_Q300H_L = 5.0
DAMPING_Q300H = 3.0
DAMPING_Q200H = 3.0
DAMPING_Q50H = 0.3
DAMPING_Q25H = 0.3

T800_ACTUATOR_HIP_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_HIP_PITCH_.*",),
  stiffness=STIFFNESS_Q300H_L,
  damping=DAMPING_Q300H_L,
  effort_limit=EFFORT_LIMIT_Q300H_L,
  armature=ARMATURE_Q300H_L,
)

T800_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_HIP_ROLL_.*",),
  stiffness=STIFFNESS_Q300H,
  damping=DAMPING_Q300H,
  effort_limit=EFFORT_LIMIT_Q300H,
  armature=ARMATURE_Q300H,
)

T800_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_HIP_YAW_.*",),
  stiffness=STIFFNESS_Q200H,
  damping=DAMPING_Q200H,
  effort_limit=EFFORT_LIMIT_Q200H,
  armature=ARMATURE_Q200H,
)

T800_ACTUATOR_KNEE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_KNEE_PITCH_.*",),
  stiffness=STIFFNESS_Q300H_L,
  damping=DAMPING_Q300H_L,
  effort_limit=EFFORT_LIMIT_Q300H_L,
  armature=ARMATURE_Q300H_L,
)

T800_ACTUATOR_FEET = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_ANKLE_PITCH_.*",
    ".*_ANKLE_ROLL_.*",
  ),
  stiffness=STIFFNESS_Q50H,
  damping=DAMPING_Q50H,
  effort_limit=EFFORT_LIMIT_Q50H,
  armature=ARMATURE_Q50H,
)

T800_ACTUATOR_TORSO = BuiltinPositionActuatorCfg(
  target_names_expr=("J12_TORSO_YAW",),
  stiffness=STIFFNESS_Q200H,
  damping=DAMPING_Q200H,
  effort_limit=EFFORT_LIMIT_Q200H,
  armature=ARMATURE_Q200H,
)

T800_ACTUATOR_ARMS = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_SHOULDER_PITCH_.*",
    ".*_SHOULDER_ROLL_.*",
    ".*_SHOULDER_YAW_.*",
    ".*_ELBOW_PITCH_.*",
  ),
  stiffness=STIFFNESS_Q50H,
  damping=DAMPING_Q50H,
  effort_limit=EFFORT_LIMIT_Q50H,
  armature=ARMATURE_Q50H,
)

T800_ACTUATOR_ELBOW_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ELBOW_YAW_.*",),
  stiffness=STIFFNESS_Q25H,
  damping=DAMPING_Q25H,
  effort_limit=EFFORT_LIMIT_Q25H,
  armature=ARMATURE_Q25H,
)

T800_ACTUATOR_HEAD = BuiltinPositionActuatorCfg(
  target_names_expr=("J23_HEAD_PITCH", "J24_HEAD_YAW"),
  stiffness=STIFFNESS_Q25H,
  damping=DAMPING_Q25H,
  effort_limit=EFFORT_LIMIT_Q25H,
  armature=ARMATURE_Q25H,
)

##
# Keyframe config.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.8),
  joint_pos={
    ".*_HIP_PITCH_.*": -0.06,
    ".*_KNEE_PITCH_.*": 0.12,
    ".*_ANKLE_PITCH_.*": -0.06,
    "J14_SHOULDER_ROLL_L": 0.15,
    "J19_SHOULDER_ROLL_R": -0.15,
    "J16_ELBOW_PITCH_L": -0.25,
    "J21_ELBOW_PITCH_R": -0.25,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot_(toe|heel)_collision$",),
  contype=1,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config.
##

T800_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    T800_ACTUATOR_HIP_PITCH,
    T800_ACTUATOR_HIP_ROLL,
    T800_ACTUATOR_HIP_YAW,
    T800_ACTUATOR_KNEE,
    T800_ACTUATOR_FEET,
    T800_ACTUATOR_TORSO,
    T800_ACTUATOR_ARMS,
    T800_ACTUATOR_ELBOW_YAW,
    T800_ACTUATOR_HEAD,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_t800_robot_cfg() -> EntityCfg:
  """Get a fresh T800 robot configuration instance."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FEET_ONLY_COLLISION,),
    spec_fn=get_spec,
    articulation=T800_ARTICULATION,
  )


##
# Action scale (from engineai T800_ACTION_SCALE).
##

T800_ACTION_SCALE: dict[str, float] = {
  "J00_HIP_PITCH_L": 0.5,
  "J01_HIP_ROLL_L": 0.2,
  "J02_HIP_YAW_L": 0.2,
  "J03_KNEE_PITCH_L": 0.5,
  "J04_ANKLE_PITCH_L": 0.5,
  "J05_ANKLE_ROLL_L": 0.2,
  "J06_HIP_PITCH_R": 0.5,
  "J07_HIP_ROLL_R": 0.2,
  "J08_HIP_YAW_R": 0.2,
  "J09_KNEE_PITCH_R": 0.5,
  "J10_ANKLE_PITCH_R": 0.5,
  "J11_ANKLE_ROLL_R": 0.2,
  "J12_TORSO_YAW": 0.2,
  "J13_SHOULDER_PITCH_L": 0.2,
  "J14_SHOULDER_ROLL_L": 0.2,
  "J15_SHOULDER_YAW_L": 0.05,
  "J16_ELBOW_PITCH_L": 0.2,
  "J17_ELBOW_YAW_L": 0.05,
  "J18_SHOULDER_PITCH_R": 0.2,
  "J19_SHOULDER_ROLL_R": 0.2,
  "J20_SHOULDER_YAW_R": 0.05,
  "J21_ELBOW_PITCH_R": 0.2,
  "J22_ELBOW_YAW_R": 0.05,
  "J23_HEAD_PITCH": 0.2,
  "J24_HEAD_YAW": 0.2,
}

##
# DFS joint order (matches npy motion data column order).
##

T800_DFS_JOINT_NAMES: tuple[str, ...] = (
  "J00_HIP_PITCH_L",
  "J01_HIP_ROLL_L",
  "J02_HIP_YAW_L",
  "J03_KNEE_PITCH_L",
  "J04_ANKLE_PITCH_L",
  "J05_ANKLE_ROLL_L",
  "J06_HIP_PITCH_R",
  "J07_HIP_ROLL_R",
  "J08_HIP_YAW_R",
  "J09_KNEE_PITCH_R",
  "J10_ANKLE_PITCH_R",
  "J11_ANKLE_ROLL_R",
  "J12_TORSO_YAW",
  "J13_SHOULDER_PITCH_L",
  "J14_SHOULDER_ROLL_L",
  "J15_SHOULDER_YAW_L",
  "J16_ELBOW_PITCH_L",
  "J17_ELBOW_YAW_L",
  "J18_SHOULDER_PITCH_R",
  "J19_SHOULDER_ROLL_R",
  "J20_SHOULDER_YAW_R",
  "J21_ELBOW_PITCH_R",
  "J22_ELBOW_YAW_R",
  "J23_HEAD_PITCH",
  "J24_HEAD_YAW",
)

##
# Body names for motion tracking (reward/termination).
##

T800_MOTION_BODY_NAMES: tuple[str, ...] = (
  "LINK_BASE",
  "LINK_HIP_ROLL_L",
  "LINK_KNEE_PITCH_L",
  "LINK_ANKLE_ROLL_L",
  "LINK_HIP_ROLL_R",
  "LINK_KNEE_PITCH_R",
  "LINK_ANKLE_ROLL_R",
  "LINK_WAIST_YAW",
  "LINK_SHOULDER_PITCH_L",
  "LINK_ELBOW_PITCH_L",
  "LINK_ELBOW_YAW_L",
  "LINK_SHOULDER_PITCH_R",
  "LINK_ELBOW_PITCH_R",
  "LINK_ELBOW_YAW_R",
  "LINK_HEAD_PITCH",
  "LINK_HEAD_YAW",
)


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_t800_robot_cfg())
  viewer.launch(robot.spec.compile())
