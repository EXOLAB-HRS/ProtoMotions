# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Observation of the arm and neck judge (candidate, 2026-12-29, no version name; protomotions/agents/amp/upper_style.py).

Per frame: relative rotation (tan-norm, 6 numbers) of each chain below + 2 angles (rad): rotation of the chest relative to the pelvis about the vertical body axis, and the
difference of the two hip flexion joints (where in the stride the legs are, so that the arm swing is judged together with the step).
  neck to chest and head to neck are SEPARATE: a neck bent 30 deg forward and a head bent 30 deg back cancel in chest -> head, which is what the earlier judges saw.
  Nothing else of the legs, the pelvis or the trunk's tilt: the outputs that learn from this judge cannot change them, and a lasting difference there would tell the two apart for free.
2026-12-30 option, off by default: trunk = [] (upper_style_ids(..., trunk_twist=False)) leaves the pelvis-chest rotation out. The walking clips of the motion pack turn the chest about 23 deg against the
  pelvis per stride (median of 83 clips), the people of the gait judge 12 deg; run L2 went to 22.6 deg.
2026-12-30 options, off by default: whole_body = True (upper_style_ids): the judge sees the whole body: + Pelvis -> Chest, both hips, knees and ankles (relative rotations) and the vertical direction seen from
  the pelvis (its tilt); no height, speed or heading. twist_scale (people's side only): people's pelvis-chest turn x this, 0.55 = the size of the gait judge's people (amp_local.scale_twist).
Frames: k control steps back, k in FRAME_STEPS (0, 0.133 and 0.267 s at 30 Hz). Agent: k = 0 the present state, k >= 1 the state history index k - 1. People: motion library at t - k dt (not before 0).
"""
from typing import Sequence

import torch
from torch import Tensor

from protomotions.envs.obs.amp_local import chain_rot_obs, scale_twist
from protomotions.utils import rotations

UPPER_STYLE_CHAINS = (("Chest", "Neck"), ("Neck", "Head"), ("Chest", "L_Shoulder"), ("Chest", "R_Shoulder"), ("L_Shoulder", "L_Elbow"), ("R_Shoulder", "R_Elbow"),
                      ("L_Elbow", "L_Wrist"), ("R_Elbow", "R_Wrist"))          # body names: *_Shoulder = upper arm, *_Elbow = forearm, *_Wrist = hand
WHOLE_BODY_CHAINS = (("Pelvis", "Chest"), ("Pelvis", "L_Hip"), ("Pelvis", "R_Hip"), ("L_Hip", "L_Knee"), ("R_Hip", "R_Knee"), ("L_Knee", "L_Ankle"), ("R_Knee", "R_Ankle"))      # *_Hip = thigh, *_Knee = shank, *_Ankle = foot
UPPER_STYLE_HIPS = ("L_Hip_y", "R_Hip_y")
FRAME_STEPS = (0, 4, 8)


def upper_style_ids(body_names, dof_names, chains=UPPER_STYLE_CHAINS, hips=UPPER_STYLE_HIPS, frame_steps=FRAME_STEPS, trunk_twist=True, whole_body=False):
    """static parameters of both functions, by name"""
    b, d = list(body_names), list(dof_names)
    if whole_body and not trunk_twist:
        raise ValueError("upper_style: the whole body includes the trunk")
    chains = tuple(chains) + (WHOLE_BODY_CHAINS if whole_body else ())
    return {**({"tilt": [b.index("Pelvis")]} if whole_body else {}), "chains": [[b.index(x), b.index(y)] for x, y in chains], "trunk": [b.index("Pelvis"), b.index("Chest")] if trunk_twist else [], "hips": [d.index(x) for x in hips], "frame_steps": list(frame_steps)}


def upper_style_dim(chains, frame_steps, trunk=(0, 0), tilt=()) -> int:
    return len(frame_steps) * (6 * len(chains) + (2 if len(trunk) else 1) + 3 * len(tilt))


def _frame(body_rot: Tensor, dof_pos: Tensor, chains, trunk, hips, tilt=(), twist_scale=1.0) -> Tensor:
    hip = (dof_pos[:, hips[0]] - dof_pos[:, hips[1]])[:, None]
    if len(tilt):                                                               # the world's vertical in the pelvis frame
        up = torch.zeros_like(body_rot[:, 0, :3])
        up[:, 2] = 1.0
        hip = torch.cat([hip, rotations.quat_rotate(rotations.quat_conjugate(body_rot[:, tilt[0]], True), up, True)], dim=-1)
    if not len(trunk):
        return torch.cat([chain_rot_obs(body_rot, chains, True), hip], dim=-1)
    rel = rotations.quat_mul(rotations.quat_conjugate(body_rot[:, trunk[0]], True), body_rot[:, trunk[1]], True)
    if twist_scale != 1.0:
        rel = scale_twist(rel, twist_scale, True)
    twist = 2.0 * torch.atan2(rel[:, 2], rel[:, 3])
    twist = torch.atan2(twist.sin(), twist.cos())                               # q and -q are the same rotation
    return torch.cat([chain_rot_obs(body_rot, chains, True, trunk, twist_scale), twist[:, None], hip], dim=-1)


def compute_upper_style_obs_from_state(rigid_body_rot: Tensor, dof_pos: Tensor, historical_rigid_body_rot: Tensor, historical_dof_pos: Tensor, chains: Sequence, trunk: Sequence[int],
                                       hips: Sequence[int], frame_steps: Sequence[int], tilt: Sequence[int] = ()) -> Tensor:
    if historical_rigid_body_rot is None or historical_rigid_body_rot.shape[1] < max(frame_steps):
        raise ValueError(f"upper_style obs needs {max(frame_steps)} steps of state history")
    return torch.cat([_frame(rigid_body_rot, dof_pos, chains, trunk, hips, tilt) if k == 0 else _frame(historical_rigid_body_rot[:, k - 1], historical_dof_pos[:, k - 1], chains, trunk, hips, tilt)
                      for k in frame_steps], dim=-1)


def compute_upper_style_obs_from_motion_lib(motion_lib, motion_ids: Tensor, motion_times: Tensor, dt: float, chains: Sequence, trunk: Sequence[int], hips: Sequence[int],
                                            frame_steps: Sequence[int], tilt: Sequence[int] = (), twist_scale: float = 1.0) -> Tensor:
    out = []
    for k in frame_steps:
        s = motion_lib.get_motion_state(motion_ids, (motion_times - k * dt).clamp(min=0.0))
        out.append(_frame(s.rigid_body_rot, s.dof_pos, chains, trunk, hips, tilt, twist_scale))
    return torch.cat(out, dim=-1)
