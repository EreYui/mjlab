"""Replay a T800 npz motion file in the MuJoCo viewer for visual verification.

Bypasses mjlab's Scene/Sim and drives the model directly with mujoco.viewer.

Usage:
    uv run python scripts/tools/replay_npz_t800.py --input /tmp/punch_swing_l_50hz.npz
"""

from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np
import tyro

from mjlab.asset_zoo.robots.t800.t800_constants import (
  T800_DFS_JOINT_NAMES,
  T800_XML,
)


def main(
  input: str,
  fps: float = 50.0,
  loop: bool = True,
):
  """Replay T800 npz motion in MuJoCo viewer.

  Args:
    input: Path to .npz motion file.
    fps: Playback fps (matches the npz's recording fps).
    loop: Whether to loop the motion.
  """
  data = np.load(input)
  joint_pos_all = data["joint_pos"]
  body_pos_w_all = data["body_pos_w"]
  body_quat_w_all = data["body_quat_w"]

  total_frames = joint_pos_all.shape[0]
  print(f"Loaded {total_frames} frames from {input}")
  print(f"  joint_pos: {joint_pos_all.shape}")
  print(f"  body_pos_w: {body_pos_w_all.shape}")
  print(
    f"  Base Z range: [{body_pos_w_all[:, 0, 2].min():.3f}, {body_pos_w_all[:, 0, 2].max():.3f}]"
  )

  # Load T800 model directly.
  model = mujoco.MjModel.from_xml_path(str(T800_XML))
  data_mj = mujoco.MjData(model)

  # Build qpos address mapping.
  free_jnt_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
  )
  free_qpos_adr = model.jnt_qposadr[free_jnt_id]

  joint_qpos_adrs = []
  for jname in T800_DFS_JOINT_NAMES:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid < 0:
      raise ValueError(f"Joint {jname} not found in model")
    joint_qpos_adrs.append(model.jnt_qposadr[jid])
  joint_qpos_adrs = np.asarray(joint_qpos_adrs, dtype=np.int64)

  print(f"Model loaded: nq={model.nq}, nv={model.nv}, nbody={model.nbody}")
  print(f"  free_qpos_adr={free_qpos_adr}, num_motion_joints={len(joint_qpos_adrs)}")
  print("Press ESC or close the window to exit.")

  with mujoco.viewer.launch_passive(model, data_mj) as viewer:
    frame_idx = 0
    dt = 1.0 / fps
    next_frame_time = time.time()

    while viewer.is_running():
      base_pos = body_pos_w_all[frame_idx, 0]  # (3,)
      base_quat = body_quat_w_all[frame_idx, 0]  # (4,) wxyz
      jpos = joint_pos_all[frame_idx]  # (25,)

      # Set free joint qpos.
      data_mj.qpos[free_qpos_adr : free_qpos_adr + 3] = base_pos
      data_mj.qpos[free_qpos_adr + 3 : free_qpos_adr + 7] = base_quat
      # Set revolute joint qpos.
      data_mj.qpos[joint_qpos_adrs] = jpos

      mujoco.mj_forward(model, data_mj)
      viewer.sync()

      # Pace playback.
      next_frame_time += dt
      sleep_t = next_frame_time - time.time()
      if sleep_t > 0:
        time.sleep(sleep_t)
      else:
        next_frame_time = time.time()

      frame_idx += 1
      if frame_idx >= total_frames:
        if loop:
          frame_idx = 0
        else:
          break


if __name__ == "__main__":
  tyro.cli(main)
