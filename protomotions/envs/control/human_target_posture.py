# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Knee stiffness term and posture axes term (candidate, 2026-12-29, no version name; human-plant-v2 output/261229/e02_teacher_v54_gv2t_posture_knee).
New file: no existing class is changed. Both terms are made for the separate learning signals (split_stream.py, force_stream.py): the recipes give them
environment weight 0.

Why, posture axes: five angles that no reward reads are far from people in the best teacher (kaR5, 1.0 m/s): neck 31 deg forward (people 0.6) and 16 deg to the
right, upper arms turned inward by 60 / 21 deg (people -7 / -4), hands turning about the forearm by 84 deg per stride on the right (people 7).

  ht_posture_axes = leg mean over the 5 axes of s(z);   s(z) = (1 - m) K(z) + m clamp(1 - |z| / span, 0, 1)   (m 0.5, span 16)
  z = (angle now - people's mean) / sqrt(SD between people^2 + SD within a stride^2)             a swing larger than people's lowers the score by itself
  neck_forward  tilt of the neck body's z axis from the chest's z axis, + forward          neck_side  the same, + to the left; target 0; both legs get the neck axes
  arm_inward    rotation of the upper arm about its long axis, read from the plane of the bent elbow: 0 = the forearm folds towards the front of the chest,
                + = towards the other arm
  hand_twist    rotation of the hand body about the forearm, 0 = the model's zero pose, + = the palm turns inward and back (pronation), wrapped about the target
  hand_bend     angle between hand and forearm without that rotation; one-sided: less than people is no fault
Arm axes: the arm of the leg's own side, mirrored so that + means the same on both sides. The angle of arm_inward is undefined for a straight elbow; the elbow flexion
terms keep people's 32 deg. Standing: the neck axes only (people's standing arm angles are not in the data). Targets: posture_axes_targets.json next to the robot
config (build_posture_axes_targets.py there; AMASS walking clips, 0.7-1.6 m/s, one value per axis).

Why, knee stiffness: the knee of the same teacher is 2-4 deg straighter than people's at landing and at 30-45 % of the stride. The exponential passive tissue then
gives 40-90 N m/rad and the total stiffness is above people's range (15-75) whatever the controller does. ht_knee_curve accepts 4-5 deg and does not see it.

  ht_knee_stiffness = leg mean of 1/2 exp(-(d / 0.35)^2) + 1/2 clamp(1 - d / 2, 0, 1),   d = max(0, ln(k / U), ln(k_lo / k))
  k    = total knee stiffness: active (law v4) + the TRUE passive tissue (v4_kpass_min_angle_deg changes only the part the law subtracts), the k_eff of the gain log
  k_lo, k_hi = people's range of the leg state (swing and stance blended by the leg's load as in the law, not widened)
  U    = max(k_hi, 1.25 x passive stiffness of the same tissue at people's knee angle at this percent and speed, the other joints as they are now)
The law runs before the physics of a control step, so k belongs to the state one control step before the one read now: percent index of the step's force sample.
Gate of both as knee_curve: start-up 1, invalid phase 0, x speed match; standing 1 for the knee.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from protomotions.envs.control.human_target_headarm import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteering,
                                                            HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteeringConfig)
from protomotions.envs.control.human_target_steering import LOW_SPEED_FLOOR
from protomotions.envs.control.human_target_upper import quat_to_mat, upper_score
from protomotions.envs.control.vic_steering import vic4_blend, vic4_passive_diag

PA_AXES = ("neck_forward", "neck_side", "arm_inward", "hand_twist", "hand_bend")          # order of the target file (checked at load)
PA_NECK = 2                                                                             # the first two are the same for both legs
PA_BODIES = ("Chest", "Neck", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist")
PA_LOG = ("score", *(f"score_{a}" for a in PA_AXES), *(f"absz_{a}" for a in PA_AXES), *(f"deg_{a}" for a in PA_AXES))
KS_PCT = ((0, 5), (30, 45), (95, 100))                                                    # percent of the stride of the logged stiffness means
KS_LOG = ("score", "outside", *(f"k_{a}_{b}" for a, b in KS_PCT))


def wrap_deg(x: Tensor) -> Tensor:
    """angle difference in [-180, 180) deg"""
    return torch.remainder(x + 180.0, 360.0) - 180.0


def posture_axes_deg(pos: Tensor, rot: Tensor) -> Tensor:
    """[..., 8, 3] positions and [..., 8, 4] xyzw rotations of PA_BODIES -> [..., 2 (L, R), 5] deg, axes and signs of the module text."""
    R = quat_to_mat(rot)
    chest_t = R[..., 0, :, :].transpose(-1, -2)
    n = (chest_t @ R[..., 1, :, 2:3])[..., 0]                                             # neck z axis in the chest frame
    neck = torch.stack([torch.atan2(n[..., 0], n[..., 2]), torch.asin(n[..., 1].clamp(-1, 1))], -1)
    unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    side = torch.tensor([-1.0, 1.0], device=pos.device, dtype=pos.dtype)                  # L, R; inward = +side along the chest's y axis (to the left)
    inside = lambda a: (chest_t.unsqueeze(-3) @ a.unsqueeze(-1))[..., 0]
    u = unit(inside(pos[..., 4:6, :] - pos[..., 2:4, :]))                                 # upper arm, forearm in the chest frame [..., 2, 3]
    f = unit(inside(pos[..., 6:8, :] - pos[..., 4:6, :]))
    x = torch.zeros_like(u)
    x[..., 0] = 1.0
    per = lambda a: a - (a * u).sum(-1, keepdim=True) * u
    a, b = per(x), per(f)
    # angle from the front direction to the forearm about the upper arm; for a hanging arm (u down) + goes towards -y, so the left arm's inward is +
    arm = -side * torch.atan2((torch.linalg.cross(a, b) * u).sum(-1), (a * b).sum(-1))
    qe, qw = unit(rot[..., 4:6, :]), unit(rot[..., 6:8, :])
    v, w = -qe[..., :3], qe[..., 3:]
    qv = w * qw[..., :3] + qw[..., 3:] * v + torch.linalg.cross(v, qw[..., :3])           # vector part of conj(forearm) * hand
    qs = (w * qw[..., 3:] - (v * qw[..., :3]).sum(-1, keepdim=True))[..., 0]
    axis = (R[..., 4:6, :, :].transpose(-1, -2) @ unit(pos[..., 6:8, :] - pos[..., 4:6, :]).unsqueeze(-1))[..., 0]
    s = (qv * axis).sum(-1)
    twist = -side * torch.atan2(2 * s * qs, qs ** 2 - s ** 2)
    bend = 2 * torch.atan2((qv - s.unsqueeze(-1) * axis).norm(dim=-1), torch.hypot(s, qs))
    return torch.rad2deg(torch.cat([neck.unsqueeze(-2).expand(*arm.shape, 2), torch.stack([arm, twist, bend], -1)], -1))


def posture_axes_z(deg: Tensor, mean: Tensor, sd: Tensor) -> Tensor:
    z = wrap_deg(deg - mean) / sd
    return torch.cat([z[..., :-1], z[..., -1:].clamp_min(0.0)], -1)                       # hand_bend one-sided


def knee_stiffness_score(k: Tensor, lo: Tensor, up: Tensor):
    """(score, d)"""
    d = torch.maximum(torch.log(k / up), torch.log(lo / k)).clamp_min(0.0)
    return 0.5 * torch.exp(-(d / 0.35) ** 2) + 0.5 * (1 - d / 2).clamp(0, 1), d


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_posture.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffVicSteering"
    knee_stiffness_passive_margin: float = 1.25


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffVicSteering(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteering):
    """knee, force, thorax, effort, head and arm curve steering + ht_knee_stiffness."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._init_knee_stiffness()

    def _init_knee_stiffness(self):
        c, dev = self.config, self._tar_speed.device
        n = len(self._tar_speed)
        if c.vic_law != "v4" or self._kpm_cols is None:
            raise NotImplementedError("knee_stiffness reads the knee's gains where v4_kpass_min_angle_deg is applied: law v4 with that option only")
        legs = self._leg[self._kpm_cols].tolist()
        if sorted(legs) != [0, 1] or c.v4_kc_speed_gamma or any("L_Knee_y".endswith(j) for j in c.v4_preact_joints):
            raise NotImplementedError("knee_stiffness: one VIC knee per leg, people's range blended from the leg state only")
        self._ks_col = self._kpm_cols[torch.tensor([legs.index(0), legs.index(1)], device=dev)]           # VIC columns of the L, R knee
        self._ks_dof = None                                                               # [N, DOF] pose the gains of this step were computed at
        self._ks_k, self._ks_lo, self._ks_hi = (torch.ones(n, 2, device=dev) for _ in range(3))
        self._ks_acc = torch.zeros(1 + 2 * len(KS_LOG), device=dev, dtype=torch.float64)
        self._ks_last = None

    # the two methods below are called by the law once per control step, before the physics
    def _kpass_min_angle_gains(self, dof_pos, q, *a):
        self._ks_dof = dof_pos.detach().clone()
        return super()._kpass_min_angle_gains(dof_pos, q, *a)

    def _kpass_min_angle_log(self, out, wl, q, kp, k_pass):
        super()._kpass_min_angle_log(out, wl, q, kp, k_pass)
        m = self._ks_col
        w = wl[:, self._leg]
        lk, h = vic4_blend(w, self._v4_lk)[:, m], vic4_blend(w, self._v4_h)[:, m]
        k = (self._see_series_k(kp) if self.config.v4_imp_see_series else kp) + k_pass
        self._ks_k[:], self._ks_lo[:], self._ks_hi[:] = k[:, m], torch.exp(lk - h), torch.exp(lk + h)

    def people_knee_deg(self, p: Tensor) -> Tensor:
        """knee_curve's target angle at the percent index p [N, 2], deg"""
        T, sp = self._kc_T, self._kc_T["speed"]
        x = self._tar_speed.clamp(max(float(sp[0]), LOW_SPEED_FLOOR), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = (x - sp[i]) / (sp[i + 1] - sp[i])
        return torch.lerp(T["angle"][i[:, None], p], T["angle"][i[:, None] + 1, p], a[:, None])

    def knee_stiffness_limit(self, p: Tensor) -> Tensor:
        """U [N, 2]. One knee is replaced at a time, so a tissue that spans both would be read with the other knee as it is."""
        people, idx = torch.deg2rad(self.people_knee_deg(p)), self._idx[self._ks_col]
        k = []
        for leg in (0, 1):
            q = self._ks_dof.clone()
            q[:, idx[leg]] = people[:, leg].to(q.dtype)
            k.append(vic4_passive_diag(self._v4_model, q, idx[leg:leg + 1])[0][:, 0])
        return torch.maximum(self._ks_hi, self.config.knee_stiffness_passive_margin * torch.stack(k, -1))

    def compute_scores(self):
        s = super().compute_scores()
        _, pf = self.knee_curve_index()
        if self._ks_dof is None:                                                          # before the first control step: no gains yet
            sc, d = torch.ones_like(self._ks_k), torch.zeros_like(self._ks_k)
        else:
            sc, d = knee_stiffness_score(self._ks_k, self._ks_lo, self.knee_stiffness_limit(pf))
        s["knee_stiffness"] = self.gate(sc, self._valid)
        self._ks_last = (sc, d, pf)
        return s

    def _pa_walk(self):
        return (self._tar_speed >= self.config.cadence_min_speed) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)

    def step(self):
        super().step()
        if self._ks_last is None:
            return
        sc, d, pf = self._ks_last
        ok = (self._pa_walk()[:, None] & self._valid).double()                            # [N, 2] legs
        w = torch.stack([ok, ok] + [ok * ((pf >= a) & (pf <= b)) for a, b in KS_PCT], -1)
        x = torch.stack([sc, (d > 0).to(sc.dtype)] + [self._ks_k] * len(KS_PCT), -1).double()
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        self._ks_acc[0] += ok.sum()
        self._ks_acc[1:] += torch.cat([(x * w).sum((0, 1)), w.sum((0, 1))])

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._ks_acc.tolist()
        self._ks_acc.zero_()
        if a[0] < 1:
            print(f"[v50_kneestiff] epoch {epoch} no steady walking samples", flush=True)
            return
        F = len(KS_LOG)
        out = {k: a[1 + i] / a[1 + F + i] if a[1 + F + i] >= 1 else float("nan") for i, k in enumerate(KS_LOG)}
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/kneestiff_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        print(f"[v50_kneestiff] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f}, outside people's range {100 * out['outside']:.1f} % of these samples | total knee stiffness "
              + ", ".join(f"{p}-{q} %: {out[f'k_{p}_{q}']:.0f}" for p, q in KS_PCT) + " N m/rad", flush=True)


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffPostureVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_posture.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffPostureVicSteering"
    posture_axes_file: str = ""                   # a relative path starts at the protomotions package
    posture_axes_sha256: str = ""
    posture_axes_linear_mix: float = 0.5
    posture_axes_span: float = 16.0


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffPostureVicSteering(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffVicSteering):
    """+ ht_posture_axes."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._load_posture_axes(self._tar_speed.device)

    def _load_posture_axes(self, dev):
        import protomotions

        path = Path(self.config.posture_axes_file)
        raw = (path if path.is_absolute() else Path(protomotions.__file__).resolve().parent / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.config.posture_axes_sha256:
            raise RuntimeError(f"posture axes {self.config.posture_axes_file}: SHA differs from the recipe's")
        d = json.loads(raw)
        m, sb, sw = (torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev) for k in ("mean", "sd_between", "sd_within"))
        ok = d["name"] == "posture_axes" and tuple(d["axes"]) == PA_AXES and m.shape == sb.shape == sw.shape == (len(PA_AXES),)
        # signs and size: neck near upright and not to a side, arms turned a little outward, the palms turned inward, hands nearly straight
        if not (ok and abs(m[0]) < 10 and m[1] == 0 and -20 < m[2] < 10 and 10 < m[3] < 50 and 0 < m[4] < 20 and (sb > 0).all() and (sw > 0).all()):
            raise RuntimeError(f"posture axes {self.config.posture_axes_file}: layout or sign")
        self._pa_mean, self._pa_sd = m, (sb ** 2 + sw ** 2).sqrt()
        bodies = list(self.env.robot_config.kinematic_info.body_names)
        self._pa_body = torch.tensor([bodies.index(b) for b in PA_BODIES], device=dev)
        self._pa_acc = torch.zeros(3, 1 + len(PA_LOG), device=dev, dtype=torch.float64)      # both legs, L, R
        self._pa_last = None

    def posture_axes_now(self) -> Tensor:
        st = self.env.simulator.get_robot_state()
        return posture_axes_deg(st.rigid_body_pos[:, self._pa_body], st.rigid_body_rot[:, self._pa_body])

    def compute_scores(self):
        s = super().compute_scores()
        c = self.config
        deg = self.posture_axes_now()                                                     # [N, 2, 5]
        z = posture_axes_z(deg, self._pa_mean, self._pa_sd)
        sc = upper_score(z, c.posture_axes_linear_mix, c.posture_axes_span)
        leg = sc.mean(-1)
        s["posture_axes"] = self.gate(leg, self._valid, sc[:, 0, :PA_NECK].mean(-1))
        self._pa_last = torch.cat([leg[..., None], sc, z.abs(), self._pa_mean + wrap_deg(deg - self._pa_mean)], -1)
        return s

    def step(self):
        super().step()
        if self._pa_last is None:
            return
        ok = (self._pa_walk()[:, None] & self._valid).double()
        x = torch.nan_to_num(self._pa_last.double(), nan=0.0, posinf=0.0, neginf=0.0)
        leg = torch.cat([ok.sum(0)[:, None], (x * ok[..., None]).sum(0)], -1)                 # [2, 1 + F]
        self._pa_acc += torch.cat([leg.sum(0, keepdim=True), leg])

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._pa_acc.tolist()
        self._pa_acc.zero_()
        if a[0][0] < 1:
            print(f"[v50_postureaxes] epoch {epoch} no steady walking samples", flush=True)
            return
        out = {k: a[0][1 + i] / a[0][0] for i, k in enumerate(PA_LOG) if not k.startswith("deg_")}
        for i, k in enumerate(PA_LOG):                                                    # angles: the neck once, the arms per side
            if k in ("deg_neck_forward", "deg_neck_side"):
                out[k] = a[0][1 + i] / a[0][0]
            elif k.startswith("deg_"):
                out.update({f"{k}_{s}": a[1 + j][1 + i] / a[1 + j][0] for j, s in enumerate("LR") if a[1 + j][0] >= 1})
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/posture_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        deg = lambda x: "/".join(f"{out[k]:.0f}" for k in (f"deg_{x}", f"deg_{x}_L", f"deg_{x}_R") if k in out)
        print(f"[v50_postureaxes] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f} | "
              + ", ".join(f"{x} {deg(x)} deg |z| {out[f'absz_{x}']:.2f}" for x in PA_AXES), flush=True)
