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
Without the root angular velocity (include_root_ang_vel False, 2026-12-24): 3 fewer per frame. The root rotation of both frames stays, so the
mean pitch / roll rate over one control step is still readable from the pair. The yaw rate is not: each frame is expressed in its own heading,
so the discriminator no longer sees the transverse pelvis rotation speed directly (check pelvis rotation in the evaluation).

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
# chain option (2026-12-22): body L_Shoulder = humerus (driven by L_Shoulder_*; parent L_Thorax = clavicle, driven by L_Thorax_*)
HUMAN_MODEL_V5_CHAIN_BODY_PAIRS = (("Pelvis", "Chest"), ("Chest", "Head"), ("Chest", "L_Shoulder"), ("Chest", "R_Shoulder"))
HUMAN_MODEL_V5_CHAIN_DROP_BODIES = ("Torso", "Spine", "Chest", "Neck", "Head", "L_Thorax", "R_Thorax", "L_Shoulder", "R_Shoulder")
# chain noarm option (2026-12-22, gv2t_focus2_chainamp_noarm_r1): the discriminator sees no arm. Trunk / head chains only, the arm
# DOFs distal to the shoulder (Elbow, Wrist, Hand) left out as well (45 DOFs out of 59, 14 leg DOFs kept), key bodies without hands.
HUMAN_MODEL_V5_KEY_BODIES_NOARM = ("Head", "L_Ankle", "R_Ankle")
HUMAN_MODEL_V5_CHAIN_NOARM_BODY_PAIRS = (("Pelvis", "Chest"), ("Chest", "Head"))
HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES = HUMAN_MODEL_V5_CHAIN_DROP_BODIES + ("L_Elbow", "L_Wrist", "L_Hand", "R_Elbow", "R_Wrist", "R_Hand")

# chain noarm nohead option (2026-12-22, gv2t_kneefix_amp20_r1): as noarm (same 45 DOFs out) without the head: trunk chain only, feet only.
# Per frame 1 + 6 + 3 + 3 + 14 + 6 + 6 = 39; two frames + the cadence condition = 79 inputs.
HUMAN_MODEL_V5_KEY_BODIES_NOARM_NOHEAD = ("L_Ankle", "R_Ankle")
HUMAN_MODEL_V5_CHAIN_NOARM_NOHEAD_BODY_PAIRS = (("Pelvis", "Chest"),)


def amp_local_frame_dim(num_dofs: int, num_key_bodies: int, include_dof_vel: bool = True, num_chains: int = 0,
                        num_dropped_dofs: int = 0, include_root_ang_vel: bool = True) -> int:
    d = num_dofs - num_dropped_dofs
    return 1 + 6 + 3 + (3 if include_root_ang_vel else 0) + (2 if include_dof_vel else 1) * d + 6 * num_chains + 3 * num_key_bodies


def _keep_dofs(x: Tensor, drop_dof_ids) -> Tensor:
    if not drop_dof_ids:
        return x
    drop = set(int(i) for i in drop_dof_ids)
    keep = torch.as_tensor([i for i in range(x.shape[-1]) if i not in drop], device=x.device, dtype=torch.long)
    return x.index_select(-1, keep)


def chain_rot_obs(body_rot: Tensor, chain_body_pairs, w_last: bool = True, twist_pair=None, twist_scale: float = 1.0) -> Tensor:
    """body_rot [N, B, 4] (world) -> [N, 6 C]: tan-norm of quat_mul(inv(rot[base]), rot[end]) for each (base, end) id pair. twist_pair: the pair whose turn about the vertical body axis is x twist_scale."""
    out = []
    for b, e in chain_body_pairs:
        rel = rotations.quat_mul(rotations.quat_conjugate(body_rot[:, b], w_last), body_rot[:, e], w_last)
        if twist_scale != 1.0 and twist_pair is not None and (b, e) == tuple(twist_pair):
            rel = scale_twist(rel, twist_scale, w_last)
        out.append(rotations.quat_to_tan_norm(rel, w_last))
    return torch.cat(out, dim=-1)


def scale_twist(rel: Tensor, s: float, w_last: bool = True) -> Tensor:
    """relative rotation rel = swing * twist about the base's vertical body axis z, with the twist angle x s (2026-12-30; people's side only: the walking clips turn the chest about twice as far against the
    pelvis as the people of the gait judge)"""
    q = rel if w_last else torch.cat([rel[:, 1:], rel[:, :1]], dim=-1)
    a = 2.0 * torch.atan2(q[:, 2], q[:, 3])
    a = torch.atan2(a.sin(), a.cos())                                           # q and -q are the same rotation
    d = 0.5 * (s - 1.0) * a
    o = torch.zeros_like(d)
    out = rotations.quat_mul(q, torch.stack([o, o, d.sin(), d.cos()], dim=-1), True)       # the twist is the first (inner) rotation, so the extra turn goes to its right
    return out if w_last else torch.cat([out[:, 3:], out[:, :3]], dim=-1)


def amp_local_frame_obs(root_pos: Tensor, root_rot: Tensor, root_vel: Tensor, root_ang_vel: Tensor, dof_pos: Tensor,
                        dof_vel: Tensor, key_body_pos: Tensor, ground_height: Tensor, w_last: bool = True,
                        include_dof_vel: bool = True, chain_rot: Tensor = None, drop_dof_ids: Sequence[int] = None,
                        include_root_ang_vel: bool = True) -> Tensor:
    """One frame. root_*: [N, 3] / [N, 4]; dof_*: [N, D]; key_body_pos: [N, K, 3] (world); ground_height: [N] or [N, 1];
    chain_rot: [N, 6 C] (chain_rot_obs) or None; drop_dof_ids: DOF columns left out of dof_pos / dof_vel (None = all kept)."""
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
    dof_pos, dof_vel = _keep_dofs(dof_pos, drop_dof_ids), _keep_dofs(dof_vel, drop_dof_ids)
    parts = ([root_h, root_rot_obs, local_vel] + ([local_ang_vel] if include_root_ang_vel else []) + [dof_pos] + ([dof_vel] if include_dof_vel else [])
             + ([chain_rot] if chain_rot is not None else []) + [local_key])
    return torch.cat(parts, dim=-1)


def _frame_from_bodies(body_pos, body_rot, body_vel, body_ang_vel, dof_pos, dof_vel, ground_height, key_ids, w_last,
                       include_dof_vel=True, chain_body_pairs=None, drop_dof_ids=None, include_root_ang_vel=True, twist_scale=1.0):
    chain = chain_rot_obs(body_rot, chain_body_pairs, w_last, chain_body_pairs[0], twist_scale) if chain_body_pairs else None
    return amp_local_frame_obs(body_pos[:, 0], body_rot[:, 0], body_vel[:, 0], body_ang_vel[:, 0], dof_pos, dof_vel,
                               body_pos[:, key_ids], ground_height, w_last, include_dof_vel, chain, drop_dof_ids, include_root_ang_vel)


def compute_amp_local_obs_from_state(
    rigid_body_pos: Tensor, rigid_body_rot: Tensor, rigid_body_vel: Tensor, rigid_body_ang_vel: Tensor,
    dof_pos: Tensor, dof_vel: Tensor, ground_heights: Tensor,
    historical_rigid_body_pos: Tensor, historical_rigid_body_rot: Tensor, historical_rigid_body_vel: Tensor,
    historical_rigid_body_ang_vel: Tensor, historical_dof_pos: Tensor, historical_dof_vel: Tensor,
    historical_ground_heights: Tensor, key_body_ids: Sequence[int], num_frames: int = 2, w_last: bool = True,
    include_dof_vel: bool = True, chain_body_pairs: Sequence = None, drop_dof_ids: Sequence[int] = None,
    include_root_ang_vel: bool = True,
) -> Tensor:
    """Agent side: [N, num_frames * frame_dim]; frame 0 = current state, frame k >= 1 = history index k - 1."""
    if historical_rigid_body_pos is None:
        raise ValueError("amp_local obs needs the state history (env num_state_history_steps >= num_frames - 1).")
    if historical_rigid_body_pos.shape[1] < num_frames - 1:
        raise ValueError(f"amp_local obs: {historical_rigid_body_pos.shape[1]} history steps < num_frames - 1 = {num_frames - 1}")
    key = torch.as_tensor(list(key_body_ids), device=rigid_body_pos.device, dtype=torch.long)
    frames = [_frame_from_bodies(rigid_body_pos, rigid_body_rot, rigid_body_vel, rigid_body_ang_vel, dof_pos, dof_vel,
                                 ground_heights, key, w_last, include_dof_vel, chain_body_pairs, drop_dof_ids, include_root_ang_vel)]
    for j in range(num_frames - 1):
        frames.append(_frame_from_bodies(
            historical_rigid_body_pos[:, j], historical_rigid_body_rot[:, j], historical_rigid_body_vel[:, j],
            historical_rigid_body_ang_vel[:, j], historical_dof_pos[:, j], historical_dof_vel[:, j],
            historical_ground_heights[:, j], key, w_last, include_dof_vel, chain_body_pairs, drop_dof_ids, include_root_ang_vel))
    return torch.cat(frames, dim=-1)


def compute_amp_local_obs_from_motion_lib(
    motion_lib, motion_ids: Tensor, motion_times: Tensor, dt: float, key_body_ids: Sequence[int], num_frames: int = 2,
    include_dof_vel: bool = True, chain_body_pairs: Sequence = None, drop_dof_ids: Sequence[int] = None,
    include_root_ang_vel: bool = True, chain_twist_scale: float = 1.0, **unused,
) -> Tensor:
    """Expert side: frame k = motion state at clamp(t - k dt, min 0), ground height 0. Same layout as _from_state.
    chain_twist_scale: people's turn of the first chain (Pelvis -> Chest) about the vertical body axis x this (scale_twist)."""
    n = motion_ids.shape[0]
    device = motion_ids.device
    key = torch.as_tensor(list(key_body_ids), device=device, dtype=torch.long)
    frames = []
    for k in range(num_frames):
        s = motion_lib.get_motion_state(motion_ids, (motion_times - k * dt).clamp(min=0.0))
        frames.append(_frame_from_bodies(s.rigid_body_pos, s.rigid_body_rot, s.rigid_body_vel, s.rigid_body_ang_vel,
                                         s.dof_pos, s.dof_vel, torch.zeros(n, device=device), key, True, include_dof_vel,
                                         chain_body_pairs, drop_dof_ids, include_root_ang_vel, chain_twist_scale))
    return torch.cat(frames, dim=-1)


def key_body_ids_from_names(body_names: List[str], names: Sequence[str] = HUMAN_MODEL_V5_KEY_BODIES) -> List[int]:
    missing = [x for x in names if x not in body_names]
    if missing:
        raise ValueError(f"amp_local key bodies {missing} not in {body_names}")
    return [list(body_names).index(x) for x in names]


def chain_option_ids(body_names: List[str], dof_names: List[str], pairs=HUMAN_MODEL_V5_CHAIN_BODY_PAIRS,
                     drop_bodies=HUMAN_MODEL_V5_CHAIN_DROP_BODIES):
    """(chain_body_pairs as body id pairs, drop_dof_ids) by name; a DOF belongs to a body when its name is '<body>_<axis>'."""
    body_names, dof_names = list(body_names), list(dof_names)
    missing = [b for pr in pairs for b in pr if b not in body_names] + [b for b in drop_bodies if b not in body_names]
    if missing:
        raise ValueError(f"amp_local chain bodies {missing} not in {body_names}")
    ids = [(body_names.index(b), body_names.index(e)) for b, e in pairs]
    drop = [i for i, d in enumerate(dof_names) if d.rsplit("_", 1)[0] in drop_bodies]
    if any(not [d for d in dof_names if d.rsplit("_", 1)[0] == b] for b in drop_bodies):
        raise ValueError(f"amp_local chain: a body of {drop_bodies} has no DOF in {dof_names}")
    return ids, drop
