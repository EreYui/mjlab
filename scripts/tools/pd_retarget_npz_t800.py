"""PD simulation retargeting: convert T800 .npy to physically consistent .npz.

Unlike npy_to_npz_t800.py which only runs forward kinematics (sim.forward()),
this script runs full physics simulation with PD controllers tracking the
reference joint positions AND base pose.  Joint-level contact forces and
torque limits are baked into the trajectory, while a gentle virtual spring on
the base prevents drifting/falling.

Usage:
    uv run python scripts/tools/pd_retarget_npz_t800.py \
        --input data/t800_motions/riot_combo.npy \
        --output data/t800_motions/riot_combo_retargeted_50hz.npz \
        --input-fps 30 --output-fps 50
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro
from tqdm import tqdm

import mjlab
from mjlab.asset_zoo.robots.t800.t800_constants import T800_DFS_JOINT_NAMES
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
  quat_slerp,
)

# ---- PD gains ----
KP_JOINT = 300.0
KD_JOINT = 30.0
KP_BASE_POS = 3000.0  # N/m
KD_BASE_POS = 300.0  # N/(m/s)
KP_BASE_ORI = 1000.0  # Nm/rad
KD_BASE_ORI = 100.0  # Nm/(rad/s)


# ---- helpers ----


def _lerp(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
  return a * (1 - t) + b * t


def _slerp_batch(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
  result = torch.zeros_like(a)
  for i in range(a.shape[0]):
    result[i] = quat_slerp(a[i], b[i], float(t[i]))
  return result


def _so3_derivative(quats: torch.Tensor, dt: float) -> torch.Tensor:
  q_prev, q_next = quats[:-2], quats[2:]
  q_rel = quat_mul(q_next, quat_conjugate(q_prev))
  omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
  return torch.cat([omega[:1], omega, omega[-1:]], dim=0)


def load_and_interpolate_npy(
  path: str, input_fps: float, output_fps: float, device: str
) -> dict[str, torch.Tensor]:
  raw = np.load(path, allow_pickle=True).astype(np.float32)
  motion = torch.from_numpy(raw).to(device)

  base_pos_input = motion[:, 0:3]
  base_quat_input = motion[:, 3:7]  # xyzw
  dof_pos_input = motion[:, 7:32]

  input_frames = motion.shape[0]
  input_dt = 1.0 / input_fps
  output_dt = 1.0 / output_fps
  duration = (input_frames - 1) * input_dt

  times = torch.arange(0, duration, output_dt, device=device, dtype=torch.float32)
  output_frames = times.shape[0]
  phase = times / duration
  idx0 = (phase * (input_frames - 1)).floor().long()
  idx1 = torch.minimum(idx0 + 1, torch.tensor(input_frames - 1))
  blend = phase * (input_frames - 1) - idx0

  base_pos = _lerp(base_pos_input[idx0], base_pos_input[idx1], blend.unsqueeze(1))
  base_quat = _slerp_batch(base_quat_input[idx0], base_quat_input[idx1], blend)
  dof_pos = _lerp(dof_pos_input[idx0], dof_pos_input[idx1], blend.unsqueeze(1))
  base_lin_vel = torch.gradient(base_pos, spacing=output_dt, dim=0)[0]
  dof_vel = torch.gradient(dof_pos, spacing=output_dt, dim=0)[0]
  base_ang_vel = _so3_derivative(base_quat, output_dt)

  return {
    "base_pos": base_pos,
    "base_quat": base_quat,  # xyzw
    "dof_pos": dof_pos,
    "base_lin_vel": base_lin_vel,
    "base_ang_vel": base_ang_vel,
    "dof_vel": dof_vel,
    "output_frames": output_frames,
    "output_dt": output_dt,
  }


def _quat_inv(q_wxyz: np.ndarray) -> np.ndarray:
  """Inverse of a wxyz quaternion."""
  out = q_wxyz.copy()
  out[1:] *= -1
  return out


def _quat_mul(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
  """Multiply two wxyz quaternions."""
  w1, x1, y1, z1 = q1_wxyz
  w2, x2, y2, z2 = q2_wxyz
  return np.array(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
  )


def _ori_error(q_ref_wxyz: np.ndarray, q_cur_wxyz: np.ndarray) -> np.ndarray:
  """3-DoF orientation error from current to reference (both wxyz)."""
  q_err = _quat_mul(q_ref_wxyz, _quat_inv(q_cur_wxyz))
  # For small angles, vector part ≈ half the rotation vector.
  # Scale so magnitude ≈ rad.
  sign = 1.0 if q_err[0] >= 0 else -1.0
  return 2.0 * sign * q_err[1:4]


def main(
  input: str,
  output: str,
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  min_duration: float = 10.0,
  device: str = "cpu",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    print("[WARNING] CUDA not available, falling back to CPU.")
    device = "cpu"

  ref = load_and_interpolate_npy(input, input_fps, output_fps, device)
  num_orig = ref["output_frames"]
  dt = ref["output_dt"]
  substeps = 4
  substep_dt = dt / substeps
  print(
    f"Motion loaded: {num_orig} frames at {output_fps} fps "
    f"({num_orig * dt:.1f}s, {substeps} substeps of {substep_dt:.4f}s each)"
  )

  # Extend to min_duration by looping.
  min_frames = int(min_duration * output_fps) + 1
  num_loops = max(1, int(np.ceil(min_frames / num_orig)))
  if num_loops > 1:
    print(f"  Extending to {min_duration:.0f}s by looping {num_loops} times")
  num_frames = num_orig * num_loops

  # ---- Build MuJoCo model ----
  xml_path = Path(__file__).parents[2] / "src/mjlab/asset_zoo/robots/t800/xmls/t800.xml"
  cwd = os.getcwd()
  os.chdir(str(xml_path.parent))
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  os.chdir(cwd)
  data = mujoco.MjData(model)

  # Map DFS joint names → qpos / dof indices.
  _jids = np.array(
    [
      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
      for n in T800_DFS_JOINT_NAMES
    ],
    dtype=np.int32,
  )
  joint_qpos_adr = model.jnt_qposadr[_jids]
  joint_dof_adr = model.jnt_dofadr[_jids]

  # Per-DOF actuator force range.
  act_frcrange = model.actuator_forcerange[:, 1]
  dof_frcrange = np.zeros(model.nv)
  for act_id in range(model.nu):
    dof_id = model.actuator_trnid[act_id, 0]
    dof_frcrange[dof_id] = act_frcrange[act_id]

  root_body_id = 1  # LINK_BASE (body 0 is world)

  # ---- PD simulation ----
  first_bp = ref["base_pos"][0].cpu().numpy()
  first_bq = ref["base_quat"][0].cpu().numpy()  # xyzw
  first_dof = ref["dof_pos"][0].cpu().numpy()

  data.qpos[0:3] = first_bp
  data.qpos[3:7] = np.roll(first_bq, 1)  # xyzw → wxyz
  data.qpos[joint_qpos_adr] = first_dof
  mujoco.mj_forward(model, data)

  nbody_real = model.nbody - 1  # exclude world body
  joint_pos_log = np.zeros((num_frames, 25), dtype=np.float32)
  joint_vel_log = np.zeros((num_frames, 25), dtype=np.float32)
  body_pos_log = np.zeros((num_frames, nbody_real, 3), dtype=np.float32)
  body_quat_log = np.zeros((num_frames, nbody_real, 4), dtype=np.float32)
  body_lin_vel_log = np.zeros((num_frames, nbody_real, 3), dtype=np.float32)
  body_ang_vel_log = np.zeros((num_frames, nbody_real, 3), dtype=np.float32)

  for f in tqdm(range(num_frames), desc="PD sim"):
    ref_idx = f % num_orig
    target_dof = ref["dof_pos"][ref_idx].cpu().numpy()
    target_bp = ref["base_pos"][ref_idx].cpu().numpy()
    target_bq_xyzw = ref["base_quat"][ref_idx].cpu().numpy()
    target_bq_wxyz = np.roll(target_bq_xyzw, 1)  # xyzw → wxyz
    target_blv = ref["base_lin_vel"][ref_idx].cpu().numpy()
    target_bav = ref["base_ang_vel"][ref_idx].cpu().numpy()

    for _ in range(substeps):
      # --- joint PD ---
      cur_pos = data.qpos[joint_qpos_adr]
      cur_vel = data.qvel[joint_dof_adr]
      tau = KP_JOINT * (target_dof - cur_pos) - KD_JOINT * cur_vel
      frc = dof_frcrange[joint_dof_adr]
      tau = np.clip(tau, -frc, frc)
      data.qfrc_applied[joint_dof_adr] = tau

      # --- base PD (virtual spring to prevent falling) ---
      pos_err = target_bp - data.qpos[0:3]
      vel_err = target_blv - data.qvel[0:3]
      base_force = KP_BASE_POS * pos_err + KD_BASE_POS * vel_err

      ori_err = _ori_error(target_bq_wxyz, data.qpos[3:7])
      angvel_err = target_bav - data.qvel[3:6]
      base_torque = KP_BASE_ORI * ori_err + KD_BASE_ORI * angvel_err

      data.xfrc_applied[root_body_id, 0:3] = base_force
      data.xfrc_applied[root_body_id, 3:6] = base_torque

      mujoco.mj_step(model, data)

    # Record after substeps (skip world body 0).
    joint_pos_log[f] = data.qpos[joint_qpos_adr]
    joint_vel_log[f] = data.qvel[joint_dof_adr]
    body_pos_log[f] = data.xpos[1:].copy()
    body_quat_log[f] = data.xquat[1:].copy()
    body_lin_vel_log[f] = data.cvel[1:, 0:3].copy()
    body_ang_vel_log[f] = data.cvel[1:, 3:6].copy()

  # ---- Save ----
  output_path = Path(output)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    str(output_path),
    joint_pos=joint_pos_log,
    joint_vel=joint_vel_log,
    body_pos_w=body_pos_log,
    body_quat_w=body_quat_log,
    body_lin_vel_w=body_lin_vel_log,
    body_ang_vel_w=body_ang_vel_log,
  )
  print(f"Saved to {output_path}")
  print(f"  Frames: {joint_pos_log.shape[0]}")
  print(f"  joint_pos: {joint_pos_log.shape}")
  print(f"  body_pos_w: {body_pos_log.shape}")
  print(
    f"  Base Z range: [{body_pos_log[:, 0, 2].min():.3f}, "
    f"{body_pos_log[:, 0, 2].max():.3f}]"
  )


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
