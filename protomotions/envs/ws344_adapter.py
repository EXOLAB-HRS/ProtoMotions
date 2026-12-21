# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Workshop-policy adapter human_model_v3.6 -> human_model_v5.4 (2026-12-21, human-plant-v2 output/261221/e01_workshop_policy_v54_ft).
Candidate, no version name.

Purpose: run (and continue training) the 11-19 workshop policy, trained on human_model_v3.6, on the human_model_v5.4 body with the
policy's own input / output conventions kept, so that the switch changes the BODY and not the meaning of the network's inputs and
outputs. Two pieces, both driven by one map file (built by output/261221/e01_workshop_policy_v54_ft/scripts/build_ws344_map.py from
the two MJCFs with the reviewed e13 converter wsconv.py; R_v5(b) = R_old(b) C_b for every body b):

1. Observation frame fix (obs functions below): every body rotation the policy sees is re-expressed in the old body frame,
   q_old(b) = q_v5(b) * conj(q_C(b)) (world), before the unchanged ProtoMotions max-coords / gravity / steering functions run.
   Body positions and (angular) velocities are frame-free and are passed through; body ORIGINS still differ between the models
   (segment lengths, joint centres: residual, not corrected).
2. PD action map (v36_workshop_pd_action): the policy's 59 PD outputs keep the OLD DOF order and old normalisation:
   q_old = clip(offset_old + scale_old * tanh(a) [+ workshop arm shift], old joint range); per body b with hinges:
   R_rel_v5(b) = C_parent^T R_rel_old(b, q_old) C_b, decomposed into the v5 hinges of b (intrinsic Euler for 3 canonical hinges,
   twist about the axis for one oblique hinge). Exact per joint (no clipping propagation), unlike a per-DOF affine map, because the
   arm frames differ by ~90 deg and the Euler orders differ (old x,y,z, v5 y,x,z / z,x,y). Output = v5 PD targets in v5 DOF order;
   stiffness / damping are the v5 robot's (same values per anatomical joint). The 20 VIC outputs are not touched (same vic_joints).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor

from protomotions.envs.obs.humanoid import compute_humanoid_max_coords_observations
from protomotions.envs.obs.humanoid_historical import compute_historical_max_coords_from_state
from protomotions.envs.obs.se_teacher import compute_pelvis_gravity_obs
from protomotions.envs.obs.steering import compute_steering_obs
from protomotions.utils import rotations

_CACHE: Dict = {}


def load_map(path: str) -> dict:
    if path not in _CACHE:
        _CACHE[path] = json.loads(Path(path).read_text())
    return _CACHE[path]


def _dev(path: str, device, dtype=torch.float32) -> dict:
    key = (path, str(device), dtype)
    if key not in _CACHE:
        m = load_map(path)
        t = lambda x: torch.tensor(x, device=device, dtype=dtype)  # noqa: E731
        bodies = []
        for b in m["bodies"]:
            bodies.append(dict(Cp=t(b["C_parent"]), Cb=t(b["C_body"]),
                               old_idx=[h[0] for h in b["old_hinges"]], old_ax=[t(h[1]) for h in b["old_hinges"]],
                               new_idx=[h[0] for h in b["new_hinges"]], new_ax=[t(h[1]) for h in b["new_hinges"]], seq=b["new_seq"]))
        _CACHE[key] = dict(frame_conj=rotations.quat_conjugate(t(m["frame_fix_quat_xyzw"]), True), bodies=bodies,
                           old_offset=t(m["old_pd_offset"]), old_scale=t(m["old_pd_scale"]), shift=t(m["old_target_shift"]),
                           lo=t(m["old_target_lo"]), hi=t(m["old_target_hi"]), n_new=len(m["new_dof_names"]))
    return _CACHE[key]


# ------------------------------------------------------------------ rotations (batched, float)
def hinge_matrix(axis: Tensor, angle: Tensor) -> Tensor:
    """Rodrigues: [N] angles about the unit axis [3] -> [N, 3, 3]."""
    a = axis / axis.norm()
    K = torch.zeros(3, 3, device=angle.device, dtype=angle.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -a[2], a[1], a[2], -a[0], -a[1], a[0]
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    eye = torch.eye(3, device=angle.device, dtype=angle.dtype)
    return eye + s * K + (1 - c) * (K @ K)


def euler_intrinsic(R: Tensor, seq: str) -> Tensor:
    """R [N, 3, 3] = R_i(a) R_j(b) R_k(c) (intrinsic, Tait-Bryan, seq like 'YXZ') -> [N, 3] angles (a, b, c)."""
    i, j, k = ("XYZ".index(s) for s in seq)
    e = 1.0 if (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1.0
    b = torch.asin((e * R[:, i, k]).clamp(-1.0, 1.0))
    a = torch.atan2(-e * R[:, j, k], R[:, k, k])
    c = torch.atan2(-e * R[:, i, j], R[:, i, i])
    return torch.stack((a, b, c), -1)


def twist_angle(R: Tensor, axis: Tensor) -> Tensor:
    """Swing-twist: twist angle of R [N, 3, 3] about the unit axis [3]; = 2 atan2(axis . vee(R - R^T), 1 + tr R), in (-pi, pi]."""
    a = axis / axis.norm()
    v = torch.stack((R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]), -1)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    return 2.0 * torch.atan2(v @ a, 1.0 + tr)


# ------------------------------------------------------------------ action
def old_targets(action: Tensor, map_file: str) -> Tensor:
    """Old-body PD targets the workshop policy sets (old DOF order): offset + scale tanh(a) + arm shift, clipped to the old range."""
    d = _dev(map_file, action.device, action.dtype)
    q = d["old_offset"] + d["old_scale"] * torch.tanh(action[:, : d["old_offset"].shape[0]]) + d["shift"]
    return torch.minimum(torch.maximum(q, d["lo"]), d["hi"])


def map_old_to_new(q_old: Tensor, map_file: str) -> Tensor:
    """Old joint angles [N, 59] (old order) -> v5 joint angles [N, 59] (v5 order), per joint R_v5 = C_p^T R_old C_b."""
    d = _dev(map_file, q_old.device, q_old.dtype)
    out = torch.zeros(q_old.shape[0], d["n_new"], device=q_old.device, dtype=q_old.dtype)
    for b in d["bodies"]:
        if not b["new_idx"]:
            continue
        R = torch.eye(3, device=q_old.device, dtype=q_old.dtype).expand(q_old.shape[0], 3, 3)
        for i, ax in zip(b["old_idx"], b["old_ax"]):
            R = R @ hinge_matrix(ax, q_old[:, i])
        R = b["Cp"].T @ R @ b["Cb"]
        if b["seq"] == "hinge":
            out[:, b["new_idx"][0]] = twist_angle(R, b["new_ax"][0])
        else:
            ang = euler_intrinsic(R, b["seq"])
            for k, i in enumerate(b["new_idx"]):
                out[:, i] = ang[:, k]
    return out


def v36_workshop_pd_action(action: Tensor, map_file: str, stiffness: Tensor, damping: Tensor, **_unused) -> Dict[str, Tensor]:
    """Action function (env.action_config["fn"]): workshop-policy outputs (old order / normalisation) -> v5 PD targets (v5 order)."""
    q = map_old_to_new(old_targets(action, map_file), map_file)
    n = action.shape[0]
    return {"processed_action": q.clone(), "stiffness_targets": stiffness.unsqueeze(0).expand(n, -1).clone(),
            "damping_targets": damping.unsqueeze(0).expand(n, -1).clone()}


# ------------------------------------------------------------------ observations (frame fix)
def fix_rot(body_rot: Tensor, map_file: str) -> Tensor:
    """[..., B, 4] w-last world body rotations of the v5 body -> the same segments' rotations in the old body frames."""
    c = _dev(map_file, body_rot.device, body_rot.dtype)["frame_conj"]
    return rotations.quat_mul(body_rot, c.expand_as(body_rot).contiguous(), True)


def ws344_max_coords_obs(body_pos, body_rot, body_vel, body_ang_vel, ground_height, body_contacts, local_obs, root_height_obs,
                         observe_contacts, w_last, map_file: str):
    assert w_last
    return compute_humanoid_max_coords_observations(body_pos, fix_rot(body_rot, map_file), body_vel, body_ang_vel, ground_height,
                                                    body_contacts, local_obs, root_height_obs, observe_contacts, w_last)


def ws344_historical_max_coords_obs(historical_rigid_body_pos, historical_rigid_body_rot, historical_rigid_body_vel,
                                    historical_rigid_body_ang_vel, historical_ground_heights, historical_body_contacts, map_file: str,
                                    local_obs=True, root_height_obs=True, observe_contacts=False, w_last=True, history_steps=None):
    assert w_last
    return compute_historical_max_coords_from_state(historical_rigid_body_pos, fix_rot(historical_rigid_body_rot, map_file),
                                                    historical_rigid_body_vel, historical_rigid_body_ang_vel, historical_ground_heights,
                                                    historical_body_contacts, local_obs=local_obs, root_height_obs=root_height_obs,
                                                    observe_contacts=observe_contacts, w_last=w_last, history_steps=history_steps)


def _fix_root(root_rot: Tensor, map_file: str) -> Tensor:
    c = _dev(map_file, root_rot.device, root_rot.dtype)["frame_conj"][0]
    return rotations.quat_mul(root_rot, c.expand_as(root_rot).contiguous(), True)


def ws344_pelvis_gravity_obs(root_rot, w_last, map_file: str):
    assert w_last
    return compute_pelvis_gravity_obs(_fix_root(root_rot, map_file), w_last)


def ws344_steering_obs(root_rot, tar_dir, tar_speed, tar_face_dir, map_file: str):
    return compute_steering_obs(_fix_root(root_rot, map_file), tar_dir, tar_speed, tar_face_dir)


OBS_FUNCS = {"max_coords_obs": ws344_max_coords_obs, "historical_max_coords_obs": ws344_historical_max_coords_obs,
             "se_gravity": ws344_pelvis_gravity_obs, "steering": ws344_steering_obs}
# se_specific_force uses the Head frame (C_Head = identity, checked by the map builder); cadence / terrain obs carry no body frame.
