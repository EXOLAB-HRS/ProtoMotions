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
   q_old = offset_old + scale_old * tanh(a); workshop arm shift on L/R_Shoulder_x exactly as the 11-14 kit rollout (human-controller
   scripts/hc_mc_cb_rollout.py 849-858 + mc_cb/features.py target_to_raw): ramped over 2 s from each env's own reset
   (g = clamp(progress * dt / 2, max 1)), added in target space and limited to |q - offset| <= 0.995 scale (the atanh limit);
   then q_old clipped to the old joint range (the old body cannot go further); per body b with hinges:
   R_rel_v5(b) = C_parent^T R_rel_old(b, q_old) C_b, decomposed into the v5 hinges of b (intrinsic Euler for 3 canonical hinges,
   twist about the axis for one oblique hinge). Exact per joint (no clipping propagation), unlike a per-DOF affine map, because the
   arm frames differ by ~90 deg and the Euler orders differ (old x,y,z, v5 y,x,z / z,x,y). Output = v5 PD targets in v5 DOF order;
   stiffness / damping are the v5 robot's (same values per anatomical joint). The 20 VIC outputs are not touched (same vic_joints).
   The v5 targets are clipped to the v5 joint range (share of clipped steps logged as [ws344_clip]); the Euler split is guarded at
   the gimbal singularity (|middle angle| -> 90 deg: third angle 0, first angle from the remaining rotation).
   Option ws_arm_shift_scale_schedule (2026-12-21 e02, default None = unchanged): the arm shift is also scaled by a global
   multiplier 1 -> 0 over that many env steps (arm_shift_multiplier), so a continuation can learn to hold the arms without it.
   CUDA graph: the human-model graph captures only the physics substep (robot_configs/human_model/common/dynamics.py _graph_body);
   this action function and the obs functions run eagerly before it, and their constant tensors are built once per device on the
   first call (_dev cache), never inside a capture.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor

from protomotions.envs.obs.humanoid import compute_humanoid_max_coords_observations
from protomotions.envs.obs.humanoid_historical import compute_historical_max_coords_from_state
from protomotions.envs import ws344_trim
from protomotions.envs.obs.se_teacher import compute_head_specific_force_obs, compute_pelvis_gravity_obs
from protomotions.envs.obs.steering import compute_steering_obs
from protomotions.utils import rotations

_CACHE: Dict = {}
_WARNED: Dict = {}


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
                           lo=t(m["old_target_lo"]), hi=t(m["old_target_hi"]), new_lo=t(m["new_target_lo"]), new_hi=t(m["new_target_hi"]),
                           shifted=t(m["old_target_shift"]) != 0, ramp_s=float(m["arm_ramp_s"]), atanh_limit=float(m["atanh_limit"]),
                           n_new=len(m["new_dof_names"]), calls=0, n=torch.zeros((), device=device), clip=torch.zeros(len(m["new_dof_names"]), device=device),
                           any_clip=torch.zeros((), device=device), names=m["new_dof_names"])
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
    sb = (e * R[:, i, k]).clamp(-1.0, 1.0)
    b = torch.asin(sb)
    a = torch.atan2(-e * R[:, j, k], R[:, k, k])
    c = torch.atan2(-e * R[:, i, j], R[:, i, i])
    # gimbal guard: at |b| = 90 deg only a +- c is defined; take c = 0, then R e_j = R_i(a) e_j = cos a e_j + e sin a e_k
    deg = (1.0 - sb.abs()) < 1e-9
    a = torch.where(deg, torch.atan2(e * R[:, k, j], R[:, j, j]), a)
    c = torch.where(deg, torch.zeros_like(c), c)
    return torch.stack((a, b, c), -1)


def twist_angle(R: Tensor, axis: Tensor) -> Tensor:
    """Swing-twist: twist angle of R [N, 3, 3] about the unit axis [3]; = 2 atan2(axis . vee(R - R^T), 1 + tr R), in (-pi, pi]."""
    a = axis / axis.norm()
    v = torch.stack((R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]), -1)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    return 2.0 * torch.atan2(v @ a, 1.0 + tr)


# ------------------------------------------------------------------ action
def old_targets(action: Tensor, map_file: str, ramp: Tensor = None) -> Tensor:
    """Old-body PD targets of the workshop policy (old DOF order). ramp [N] in [0, 1] (None = 1): arm-shift ramp per env.
    Shifted DOFs: off + scale clamp((q + ramp shift - off) / scale, +-0.995) (kit target_to_raw / raw_to_target); then old range."""
    d = _dev(map_file, action.device, action.dtype)
    off, sc = d["old_offset"], d["old_scale"]
    q = off + sc * torch.tanh(action[:, : off.shape[0]])
    g = torch.ones(q.shape[0], 1, device=q.device, dtype=q.dtype) if ramp is None else ramp.to(q.dtype).reshape(-1, 1)
    lim = d["atanh_limit"]
    qs = off + sc * ((q + g * d["shift"] - off) / sc).clamp(-lim, lim)
    q = torch.where(d["shifted"], qs, q)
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


def arm_ramp(env, map_file: str) -> Tensor:
    d = _dev(map_file, env.progress_buf.device)
    return (env.progress_buf.float() * float(env.dt) / d["ramp_s"]).clamp(max=1.0)


def clip_new(q: Tensor, map_file: str) -> Tensor:
    """Clip v5 targets to the v5 joint range and accumulate the clipped share (printed every 480 calls = 15 PPO epochs of 32 steps)."""
    d = _dev(map_file, q.device, q.dtype)
    out = torch.minimum(torch.maximum(q, d["new_lo"]), d["new_hi"])
    hit = (out != q)
    d["n"] += q.shape[0]; d["clip"] += hit.sum(0).to(d["clip"].dtype); d["any_clip"] += hit.any(-1).sum().to(d["clip"].dtype)
    d["calls"] += 1
    if d["calls"] % 480 == 0:
        n = float(d["n"]); fr = (d["clip"] / n).tolist(); top = sorted(zip(fr, d["names"]), reverse=True)[:6]
        print(f"[ws344_clip] calls {d['calls']} env-steps {int(n)} any-DOF clipped {float(d['any_clip']) / n:.4f} top " + " ".join(f"{nm} {f:.4f}" for f, nm in top), flush=True)
    return out


ARM_SHIFT_OVERRIDE_ENV = "HC_WS_ARM_SHIFT_MULT"


def arm_shift_multiplier(env, n: int, schedule_steps: int) -> float:
    """2026-12-21 (e02 gv2t_focus_noshift / gv2t_all / allnoamp / allnotwist): global multiplier of the kit arm shift, 1 -> 0
    linearly over schedule_steps TRAINING transitions.
    - Override (evaluation, takes precedence): env var HC_WS_ARM_SHIFT_MULT = the multiplier the policy was trained to (0 for a run
      past the ramp, e.g. gv2t_all after 15M). Evaluation tools rebuild the env without an agent, so they MUST set it.
    - Otherwise the clock = env.hc_train_step_count, set by the agent (BaseAgent) before every training rollout step and when a
      checkpoint is loaded: the agent's step_count (all ranks / envs, saved in every checkpoint), so a resumed run continues the
      ramp, evaluation rollouts and extra action-function calls do not advance it, and a fork (step_count 0) restarts it.
    - Neither (no agent, no override): RuntimeError. Never a silent full shift.
    The multiplier and its source are printed at the first call and every 480 calls as [ws344_shift]."""
    ov = os.environ.get(ARM_SHIFT_OVERRIDE_ENV, "").strip()
    if ov:
        m = float(ov)
        if not 0.0 <= m <= 1.0:
            raise ValueError(f"{ARM_SHIFT_OVERRIDE_ENV}={ov}: must be in [0, 1]")
        src, done = f"override {ARM_SHIFT_OVERRIDE_ENV}", None
    else:
        done = getattr(env, "hc_train_step_count", None)
        if done is None:
            raise RuntimeError(f"ws344 adapter: ws_arm_shift_scale_schedule={schedule_steps} but no training-step clock on the env "
                               f"(no agent, e.g. an evaluation rollout): set {ARM_SHIFT_OVERRIDE_ENV} to the trained multiplier "
                               f"(0 after the ramp)")
        m = max(0.0, 1.0 - float(done) / float(schedule_steps))
        src = "agent step_count"
    calls = getattr(env, "_ws_shift_calls", 0) + 1
    env._ws_shift_calls = calls
    if calls % 480 == 1:
        print(f"[ws344_shift] calls {calls} env-steps {done} arm-shift multiplier {m:.4f} (schedule {schedule_steps}, {src})", flush=True)
    return m


def v36_workshop_pd_action(action: Tensor, map_file: str, stiffness: Tensor, damping: Tensor, env=None,
                           ws_arm_shift_scale_schedule=None, **_unused) -> Dict[str, Tensor]:
    """Action function (env.action_config["fn"]): workshop-policy outputs (old order / normalisation) -> v5 PD targets (v5 order).
    env (passed by BaseEnv._process_action because wants_env is set) gives the per-env arm-shift ramp; None = full shift.
    ws_arm_shift_scale_schedule (None = unchanged): N env steps over which the arm shift is scaled 1 -> 0 (arm_shift_multiplier),
    on top of the per-env reset ramp; needs env."""
    ramp = arm_ramp(env, map_file) if env is not None else None
    if ws_arm_shift_scale_schedule is None and os.environ.get(ARM_SHIFT_OVERRIDE_ENV, "").strip() and not _WARNED.get("ov"):
        print(f"[ws344_shift] {ARM_SHIFT_OVERRIDE_ENV} ignored: this recipe has no ws_arm_shift_scale_schedule (full shift, as trained)", flush=True)
        _WARNED["ov"] = True
    if ws_arm_shift_scale_schedule is not None:
        if env is None:
            raise ValueError("ws_arm_shift_scale_schedule needs env (wants_env)")
        ramp = ramp * arm_shift_multiplier(env, action.shape[0], int(ws_arm_shift_scale_schedule))
    q = clip_new(map_old_to_new(old_targets(action, map_file, ramp), map_file), map_file)
    trim = ws344_trim.tables(load_map(map_file), q.device, q.dtype)      # 2026-12-30: None unless the map file has a "trim" entry
    if trim is not None:
        d = _dev(map_file, q.device, q.dtype)
        q = ws344_trim.trim_targets(q, trim, d["new_lo"], d["new_hi"])
    n = action.shape[0]
    return {"processed_action": q.clone(), "stiffness_targets": stiffness.unsqueeze(0).expand(n, -1).clone(),
            "damping_targets": damping.unsqueeze(0).expand(n, -1).clone()}


v36_workshop_pd_action.wants_env = True


# ------------------------------------------------------------------ observations (frame fix)
def fix_rot(body_rot: Tensor, map_file: str) -> Tensor:
    """[..., B, 4] w-last world body rotations of the v5 body -> the same segments' rotations in the old body frames."""
    c = _dev(map_file, body_rot.device, body_rot.dtype)["frame_conj"]
    return rotations.quat_mul(body_rot, c.expand_as(body_rot).contiguous(), True)


def policy_state(pos, rot, vel, ang, map_file: str):
    """The body state the policy is shown: the real one, or with a joint trim the one at the policy's own joint angles (ws344_trim.py)."""
    trim = ws344_trim.tables(load_map(map_file), pos.device, pos.dtype)
    return (pos, rot, vel, ang) if trim is None else ws344_trim.virtual_state(pos, rot, vel, ang, trim)


def ws344_max_coords_obs(body_pos, body_rot, body_vel, body_ang_vel, ground_height, body_contacts, local_obs, root_height_obs,
                         observe_contacts, w_last, map_file: str):
    assert w_last
    body_pos, body_rot, body_vel, body_ang_vel = policy_state(body_pos, body_rot, body_vel, body_ang_vel, map_file)
    return compute_humanoid_max_coords_observations(body_pos, fix_rot(body_rot, map_file), body_vel, body_ang_vel, ground_height,
                                                    body_contacts, local_obs, root_height_obs, observe_contacts, w_last)


def ws344_historical_max_coords_obs(historical_rigid_body_pos, historical_rigid_body_rot, historical_rigid_body_vel,
                                    historical_rigid_body_ang_vel, historical_ground_heights, historical_body_contacts, map_file: str,
                                    local_obs=True, root_height_obs=True, observe_contacts=False, w_last=True, history_steps=None):
    assert w_last
    historical_rigid_body_pos, historical_rigid_body_rot, historical_rigid_body_vel, historical_rigid_body_ang_vel = policy_state(
        historical_rigid_body_pos, historical_rigid_body_rot, historical_rigid_body_vel, historical_rigid_body_ang_vel, map_file)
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


def ws344_head_specific_force_obs(body_pos, body_rot, body_vel, body_ang_vel, historical_body_pos, historical_body_rot, historical_body_vel,
                                  historical_body_ang_vel, dt, head_idx, w_last, map_file: str):
    """compute_head_specific_force_obs on the state shown to the policy; only the configs of trimmed teachers use it (needs the whole tree)."""
    assert w_last
    _, rot, vel, _ = policy_state(body_pos, body_rot, body_vel, body_ang_vel, map_file)
    old = policy_state(historical_body_pos[:, :1], historical_body_rot[:, :1], historical_body_vel[:, :1], historical_body_ang_vel[:, :1], map_file)[2]
    return compute_head_specific_force_obs(rot, vel, old, dt, head_idx, w_last)


OBS_FUNCS = {"max_coords_obs": ws344_max_coords_obs, "historical_max_coords_obs": ws344_historical_max_coords_obs,
             "se_gravity": ws344_pelvis_gravity_obs, "steering": ws344_steering_obs}
# se_specific_force uses the Head frame (C_Head = identity, checked by the map builder); cadence / terrain obs carry no body frame.
