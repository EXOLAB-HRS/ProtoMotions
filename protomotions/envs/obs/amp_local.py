# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Compact AMP discriminator observation: local features of the current and the previous control frame (2026-12-21).

Form of Peng et al. 2021 (AMP, section 6 / supplementary "discriminator observations"; the ASE/IsaacGymEnvs
build_amp_observations layout), for one frame:
    root height above ground                           1
    root rotation in the heading frame (tan-norm)      6
    root linear velocity in the heading frame          3
    root angular velocity in the heading frame         3
    joint positions (dof_pos, rad)                     D
    joint velocities (dof_vel, rad/s)                  D   (only with include_dof_vel = True, the default)
    key body positions relative to the root, heading   3 K
    frame
The heading frame = yaw of the root (rotations.calc_heading_quat_inv), as in compute_humanoid_max_coords_observations.
Frames: k = 0 (current state) and k = 1 (previous control step), concatenated [frame 0, frame 1]. For human_model_v5_x
(D = 59 hinge DOFs, K = 5 key bodies Head, L_Hand, R_Hand, L_Ankle, R_Ankle (Rajagopal calcn)) one frame is
1 + 6 + 3 + 3 + 59 + 59 + 15 = 146 and two frames 292; without joint velocities (include_dof_vel False, 2026-12-21 review: the
simulated joint velocities vs the mocap's finite-difference velocities may be an easy cue) 87 per frame and 174 for two frames.

Agent and expert go through the same per-frame function amp_local_frame_obs:
- agent (env): frame 0 = EnvContext.current (state after the physics step, = state-history index 0), frame 1 =
  EnvContext.historical index 0 (= state-history index 1, one control step earlier; the buffer is refilled from the
  motion at t - k dt on a reference reset and with the current state on a default reset);
- expert (motion lib): frame k = motion_lib.get_motion_state(t - k dt) (clamped at 0), ground height 0 (flat ground, as
  compute_historical_max_coords_from_motion_lib). dt = the control dt the agent passes (env.simulator.dt), the same dt
  the state-history reset uses.
"""
from typing import List, Sequence

import torch
from torch import Tensor

from protomotions.utils import rotations

HUMAN_MODEL_V5_KEY_BODIES = ("Head", "L_Hand", "R_Hand", "L_Ankle", "R_Ankle")


def amp_local_frame_dim(num_dofs: int, num_key_bodies: int, include_dof_vel: bool = True) -> int:
    return 1 + 6 + 3 + 3 + (2 if include_dof_vel else 1) * num_dofs + 3 * num_key_bodies


def amp_local_frame_obs(root_pos: Tensor, root_rot: Tensor, root_vel: Tensor, root_ang_vel: Tensor, dof_pos: Tensor,
                        dof_vel: Tensor, key_body_pos: Tensor, ground_height: Tensor, w_last: bool = True,
                        include_dof_vel: bool = True) -> Tensor:
    """One frame. root_*: [N, 3] / [N, 4]; dof_*: [N, D]; key_body_pos: [N, K, 3] (world); ground_height: [N] or [N, 1]."""
    n = root_pos.shape[0]
    gh = ground_height.reshape(n, 1)
    heading_inv = rotations.calc_heading_quat_inv(root_rot, w_last)
    root_h = root_pos[:, 2:3] - gh
    root_rot_obs = rotations.quat_to_tan_norm(rotations.quat_mul(heading_inv, root_rot, w_last), w_last)
    local_vel = rotations.quat_rotate(heading_inv, root_vel, w_last)
    local_ang_vel = rotations.quat_rotate(heading_inv, root_ang_vel, w_last)
    k = key_body_pos.shape[1]
    rel = (key_body_pos - root_pos.unsqueeze(1)).reshape(n * k, 3)
    local_key = rotations.quat_rotate(heading_inv.unsqueeze(1).expand(n, k, 4).reshape(n * k, 4), rel, w_last).reshape(n, 3 * k)
    parts = [root_h, root_rot_obs, local_vel, local_ang_vel, dof_pos] + ([dof_vel] if include_dof_vel else []) + [local_key]
    return torch.cat(parts, dim=-1)


def _frame_from_bodies(body_pos, body_rot, body_vel, body_ang_vel, dof_pos, dof_vel, ground_height, key_ids, w_last,
                       include_dof_vel=True):
    return amp_local_frame_obs(body_pos[:, 0], body_rot[:, 0], body_vel[:, 0], body_ang_vel[:, 0], dof_pos, dof_vel,
                               body_pos[:, key_ids], ground_height, w_last, include_dof_vel)


def compute_amp_local_obs_from_state(
    rigid_body_pos: Tensor, rigid_body_rot: Tensor, rigid_body_vel: Tensor, rigid_body_ang_vel: Tensor,
    dof_pos: Tensor, dof_vel: Tensor, ground_heights: Tensor,
    historical_rigid_body_pos: Tensor, historical_rigid_body_rot: Tensor, historical_rigid_body_vel: Tensor,
    historical_rigid_body_ang_vel: Tensor, historical_dof_pos: Tensor, historical_dof_vel: Tensor,
    historical_ground_heights: Tensor, key_body_ids: Sequence[int], num_frames: int = 2, w_last: bool = True,
    include_dof_vel: bool = True,
) -> Tensor:
    """Agent side: [N, num_frames * frame_dim]; frame 0 = current state, frame k >= 1 = history index k - 1."""
    if historical_rigid_body_pos is None:
        raise ValueError("amp_local obs needs the state history (env num_state_history_steps >= num_frames - 1).")
    if historical_rigid_body_pos.shape[1] < num_frames - 1:
        raise ValueError(f"amp_local obs: {historical_rigid_body_pos.shape[1]} history steps < num_frames - 1 = {num_frames - 1}")
    key = torch.as_tensor(list(key_body_ids), device=rigid_body_pos.device, dtype=torch.long)
    frames = [_frame_from_bodies(rigid_body_pos, rigid_body_rot, rigid_body_vel, rigid_body_ang_vel, dof_pos, dof_vel,
                                 ground_heights, key, w_last, include_dof_vel)]
    for j in range(num_frames - 1):
        frames.append(_frame_from_bodies(
            historical_rigid_body_pos[:, j], historical_rigid_body_rot[:, j], historical_rigid_body_vel[:, j],
            historical_rigid_body_ang_vel[:, j], historical_dof_pos[:, j], historical_dof_vel[:, j],
            historical_ground_heights[:, j], key, w_last, include_dof_vel))
    return torch.cat(frames, dim=-1)


def compute_amp_local_obs_from_motion_lib(
    motion_lib, motion_ids: Tensor, motion_times: Tensor, dt: float, key_body_ids: Sequence[int], num_frames: int = 2,
    include_dof_vel: bool = True, **unused,
) -> Tensor:
    """Expert side: frame k = motion state at clamp(t - k dt, min 0), ground height 0. Same layout as _from_state."""
    n = motion_ids.shape[0]
    device = motion_ids.device
    key = torch.as_tensor(list(key_body_ids), device=device, dtype=torch.long)
    frames = []
    for k in range(num_frames):
        s = motion_lib.get_motion_state(motion_ids, (motion_times - k * dt).clamp(min=0.0))
        frames.append(_frame_from_bodies(s.rigid_body_pos, s.rigid_body_rot, s.rigid_body_vel, s.rigid_body_ang_vel,
                                         s.dof_pos, s.dof_vel, torch.zeros(n, device=device), key, True, include_dof_vel))
    return torch.cat(frames, dim=-1)


def key_body_ids_from_names(body_names: List[str], names: Sequence[str] = HUMAN_MODEL_V5_KEY_BODIES) -> List[int]:
    missing = [x for x in names if x not in body_names]
    if missing:
        raise ValueError(f"amp_local key bodies {missing} not in {body_names}")
    return [list(body_names).index(x) for x in names]
