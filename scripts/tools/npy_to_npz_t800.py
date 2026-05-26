"""Convert T800 npy motion data to mjlab npz format.

NPY format (from engineai):
  0-2:   base_pos (x, y, z)
  3-6:   base_quat (x, y, z, w)
  7-31:  joint_pos (25 joints in DFS order)
  32-35: contacts (unused)
  36-39: padding (unused)

Usage:
    uv run python scripts/tools/npy_to_npz_t800.py \
        --input /path/to/Punch_Swing_L.npy \
        --output /path/to/output.npz \
        --input-fps 30 --output-fps 50
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
from tqdm import tqdm

import mjlab
from mjlab.asset_zoo.robots.t800.t800_constants import (
  T800_DFS_JOINT_NAMES,
  get_t800_robot_cfg,
)
from mjlab.entity import Entity
from mjlab.scene import Scene, SceneCfg
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
  quat_slerp,
)


class MotionLoader:
  def __init__(
    self,
    motion_file: str,
    input_fps: float,
    output_fps: float,
    device: str,
    min_duration: float = 10.0,
    bridge_frames: int = 20,
  ):
    self.input_fps = input_fps
    self.output_fps = output_fps
    self.input_dt = 1.0 / input_fps
    self.output_dt = 1.0 / output_fps
    self.device = device
    self.min_duration = min_duration
    self.bridge_frames = bridge_frames

    self._load_npy(motion_file)
    self._interpolate()
    self._extend_if_short()
    self._compute_velocities()

  def _load_npy(self, path: str):
    raw = np.load(path, allow_pickle=True).astype(np.float32)
    motion = torch.from_numpy(raw).to(self.device)

    self.base_pos_input = motion[:, 0:3]
    # npy quat is already wxyz (w is col 3, largest magnitude ~0.9)
    self.base_quat_input = motion[:, 3:7]
    self.dof_pos_input = motion[:, 7:32]

    self.input_frames = motion.shape[0]
    self.duration = (self.input_frames - 1) * self.input_dt

  def _interpolate(self):
    times = torch.arange(
      0, self.duration, self.output_dt, device=self.device, dtype=torch.float32
    )
    self.output_frames = times.shape[0]
    phase = times / self.duration
    idx0 = (phase * (self.input_frames - 1)).floor().long()
    idx1 = torch.minimum(idx0 + 1, torch.tensor(self.input_frames - 1))
    blend = phase * (self.input_frames - 1) - idx0

    self.base_pos = self._lerp(
      self.base_pos_input[idx0], self.base_pos_input[idx1], blend.unsqueeze(1)
    )
    self.base_quat = self._slerp_batch(
      self.base_quat_input[idx0], self.base_quat_input[idx1], blend
    )
    self.dof_pos = self._lerp(
      self.dof_pos_input[idx0], self.dof_pos_input[idx1], blend.unsqueeze(1)
    )

  def _extend_if_short(self):
    min_frames = int(self.min_duration * self.output_fps) + 1
    if self.output_frames >= min_frames:
      return

    bridge = self._make_bridge()
    pieces_pos = [self.base_pos]
    pieces_quat = [self.base_quat]
    pieces_dof = [self.dof_pos]
    total = self.output_frames

    while total < min_frames:
      if self.bridge_frames > 0:
        pieces_pos.append(bridge["base_pos"])
        pieces_quat.append(bridge["base_quat"])
        pieces_dof.append(bridge["dof_pos"])
        total += self.bridge_frames
      pieces_pos.append(self.base_pos)
      pieces_quat.append(self.base_quat)
      pieces_dof.append(self.dof_pos)
      total += self.output_frames

    self.base_pos = torch.cat(pieces_pos, dim=0)
    self.base_quat = torch.cat(pieces_quat, dim=0)
    self.dof_pos = torch.cat(pieces_dof, dim=0)
    self.output_frames = self.base_pos.shape[0]
    print(
      f"Extended motion to {self.output_frames} frames ({self.output_frames / self.output_fps:.1f}s)"
    )

  def _make_bridge(self) -> dict[str, torch.Tensor]:
    blend = torch.linspace(0, 1, self.bridge_frames + 2, device=self.device)[1:-1]
    last_pos, first_pos = self.base_pos[-1], self.base_pos[0]
    last_quat, first_quat = self.base_quat[-1], self.base_quat[0]
    last_dof, first_dof = self.dof_pos[-1], self.dof_pos[0]

    bridge_pos = last_pos.unsqueeze(0) * (1 - blend.unsqueeze(1)) + first_pos.unsqueeze(
      0
    ) * blend.unsqueeze(1)
    bridge_dof = last_dof.unsqueeze(0) * (1 - blend.unsqueeze(1)) + first_dof.unsqueeze(
      0
    ) * blend.unsqueeze(1)
    bridge_quat = self._slerp_batch(
      last_quat.unsqueeze(0).expand(self.bridge_frames, -1),
      first_quat.unsqueeze(0).expand(self.bridge_frames, -1),
      blend,
    )
    return {"base_pos": bridge_pos, "base_quat": bridge_quat, "dof_pos": bridge_dof}

  def _compute_velocities(self):
    self.base_lin_vel = torch.gradient(self.base_pos, spacing=self.output_dt, dim=0)[0]
    self.dof_vel = torch.gradient(self.dof_pos, spacing=self.output_dt, dim=0)[0]
    self.base_ang_vel = self._so3_derivative(self.base_quat, self.output_dt)

  def _so3_derivative(self, quats: torch.Tensor, dt: float) -> torch.Tensor:
    q_prev, q_next = quats[:-2], quats[2:]
    q_rel = quat_mul(q_next, quat_conjugate(q_prev))
    omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
    return torch.cat([omega[:1], omega, omega[-1:]], dim=0)

  def _lerp(self, a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return a * (1 - t) + b * t

  def _slerp_batch(
    self, a: torch.Tensor, b: torch.Tensor, t: torch.Tensor
  ) -> torch.Tensor:
    result = torch.zeros_like(a)
    for i in range(a.shape[0]):
      result[i] = quat_slerp(a[i], b[i], float(t[i]))
    return result

  @property
  def current_idx(self):
    return self._idx

  def get_next_state(self):
    state = (
      self.base_pos[self._idx : self._idx + 1],
      self.base_quat[self._idx : self._idx + 1],
      self.base_lin_vel[self._idx : self._idx + 1],
      self.base_ang_vel[self._idx : self._idx + 1],
      self.dof_pos[self._idx : self._idx + 1],
      self.dof_vel[self._idx : self._idx + 1],
    )
    self._idx += 1
    done = self._idx >= self.output_frames
    if done:
      self._idx = 0
    return state, done

  _idx: int = 0


def main(
  input: str,
  output: str,
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  min_duration: float = 10.0,
  bridge_frames: int = 20,
  device: str = "cpu",
):
  """Convert T800 npy motion to mjlab npz format.

  Args:
    input: Path to input .npy file.
    output: Path to output .npz file.
    input_fps: FPS of the input npy data.
    output_fps: Desired output FPS (should match sim control freq).
    min_duration: Minimum trajectory duration in seconds (loops if shorter).
    bridge_frames: Number of interpolation frames between loops.
    device: Torch device.
  """
  if device.startswith("cuda") and not torch.cuda.is_available():
    print("[WARNING] CUDA not available, falling back to CPU.")
    device = "cpu"

  motion = MotionLoader(
    input, input_fps, output_fps, device, min_duration, bridge_frames
  )
  print(f"Motion loaded: {motion.output_frames} frames at {output_fps} fps")

  # Build scene with T800
  scene_cfg = SceneCfg(
    terrain=TerrainEntityCfg(terrain_type="plane"),
    num_envs=1,
    entities={"robot": get_t800_robot_cfg()},
  )
  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps

  scene = Scene(scene_cfg, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  robot: Entity = scene["robot"]
  joint_indexes = robot.find_joints(list(T800_DFS_JOINT_NAMES), preserve_order=True)[0]

  log: dict[str, Any] = {
    "joint_pos": [],
    "joint_vel": [],
    "body_pos_w": [],
    "body_quat_w": [],
    "body_lin_vel_w": [],
    "body_ang_vel_w": [],
  }

  scene.reset()
  print(f"Replaying {motion.output_frames} frames...")

  for _ in tqdm(range(motion.output_frames), desc="Frames"):
    (base_pos, base_quat, base_lin_vel, base_ang_vel, dof_pos, dof_vel), _ = (
      motion.get_next_state()
    )

    root_states = robot.data.default_root_state.clone()
    root_states[:, 0:3] = base_pos
    root_states[:, :2] += scene.env_origins[:, :2]
    root_states[:, 3:7] = base_quat
    root_states[:, 7:10] = base_lin_vel
    root_states[:, 10:] = base_ang_vel
    robot.write_root_state_to_sim(root_states)

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    joint_pos[:, joint_indexes] = dof_pos
    joint_vel[:, joint_indexes] = dof_vel
    robot.write_joint_state_to_sim(joint_pos, joint_vel)

    sim.forward()
    scene.update(sim.mj_model.opt.timestep)

    log["joint_pos"].append(robot.data.joint_pos[0].cpu().numpy().copy())
    log["joint_vel"].append(robot.data.joint_vel[0].cpu().numpy().copy())
    log["body_pos_w"].append(robot.data.body_link_pos_w[0].cpu().numpy().copy())
    log["body_quat_w"].append(robot.data.body_link_quat_w[0].cpu().numpy().copy())
    log["body_lin_vel_w"].append(robot.data.body_link_lin_vel_w[0].cpu().numpy().copy())
    log["body_ang_vel_w"].append(robot.data.body_link_ang_vel_w[0].cpu().numpy().copy())

  for k in log:
    log[k] = np.stack(log[k], axis=0)

  output_path = Path(output)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(str(output_path), **log)
  print(f"Saved to {output_path}")
  print(f"  Frames: {log['joint_pos'].shape[0]}")
  print(f"  joint_pos: {log['joint_pos'].shape}")
  print(f"  body_pos_w: {log['body_pos_w'].shape}")
  print(
    f"  Base Z range: [{log['body_pos_w'][:, 0, 2].min():.3f}, {log['body_pos_w'][:, 0, 2].max():.3f}]"
  )


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
