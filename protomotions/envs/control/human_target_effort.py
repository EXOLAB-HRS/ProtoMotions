# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Effort curve term (candidate, 2026-12-26, no version name; human-plant-v2 output/261226/e10_teacher_v54_gv2t_resid_effort, recipe
gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_r1). New file: no existing class is changed.

Why: the best teacher (A3 last) has a normal peak hip torque but its hip does 1.9 / 1.7 / 1.6 x people's positive work at 0.8 / 1.0 / 1.4 m/s
(e08 README). No reward reads the hip power over the stride; the sagittal term reads one number (H1, weight share 0.2).

  ht_effort_curve = leg mean of sum_i EF_SHARE_i s(z_i), i = hip moment, hip power, ankle power (curves, now) and hip, knee, ankle positive work, knee negative work (last stride),  s(z) = (1 - m) K(z) + m clamp(1 - |z| / span, 0, 1)
  (m 0.5, span 8, gate and gait percent of the force sample as knee_curve), z = (value now - people's mean curve(pct)) / tolerance(pct)
  work = positive (knee also negative) work of the leg's last whole stride, J/kg: rings, 101 points and 10 Hz low-pass of human_target_sagittal, angle and moment at the same instant
  (pairing "step"), two-sided against people's. Why: with the hip moment scaled down at the same motion, the hip curves alone score best at 0 - 0.25 (power) of A3's, below people's
  work (about 0.5 - 0.6), and nothing read the knee's work, so hip work could move into the knee. The shares are the simplest ones that pass the scaling and the transfer test of
  e10 scripts/work_scaling.py. Ankle: the ankle power curve alone does not say how much: the teacher's push-off comes about 3 % of the stride late, where people's SD is small, so a LARGER
  push-off scores lower even at 0.8 m/s, where the teacher's work is below people's (e10 README).
  power = net joint moment of this control step x joint angular velocity, W/kg, + = generating; hip moment N m/kg, + = flexing (internal)

Angular velocity, option effort_curve_pairing:
  "validator" (default)  (q[t+1] - q[t-1]) / 2 dt, q[t+1] = the state read now, q[t] = the state at the start of this control step. The recorder of
      gait_val_v2 pairs the mean moment of the step with the state at its START; this is that pairing, known without delay. Against the validator's
      own curve (10 Hz low-pass, gradient of the angle; A3 last, 0.8 - 1.4 m/s): r 0.993 hip, 0.991 - 0.998 ankle, rms 0.045 - 0.13 W/kg, so no filter is needed.
  "step"  (q[t+1] - q[t]) / dt: moment and velocity at the same instant (work of the step). The validator's pairing is half a control step off
      and reads less ankle work than the simulated ankle does (1.0 m/s: 0.15 instead of 0.21 J/kg per stride); see e10 README. The recipe uses "step".
tolerance = sqrt(SD^2 + rms^2) x (1 + ratio_tolerance_gain |rho* - 1|), x LOW_SPEED_TOL below 0.65 m/s. SD between people; rms = the difference
between the raw "step" signal and the time-aligned 10 Hz curve (measured, in the target file), which keeps z finite where people's ankle power is always zero.
Targets: effort_curve_targets.json next to the robot config (e10 scripts/build_effort_targets.py): the validator's design people only, linear in the
commanded speed over 0.8 / 1.0 / 1.4 m/s, clamped at the ends as ht_sagittal.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from protomotions.envs.control.human_target_sagittal import SG_LOW, SG_RING, gradient_101, ring_sample
from protomotions.envs.control.human_target_steering import LOW_SPEED_TOL, N_ANG
from protomotions.envs.control.human_target_thorax import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig)
from protomotions.envs.control.human_target_upper import upper_score
from protomotions.envs.control.human_target_vicgap import lowpass_periodic

EF_HIP, EF_ANKLE = 0, 2                                                 # columns of the angle and of the moment signals of _sig / _sg_kin
EF_CURVES = ("hip_moment", "hip_power", "ankle_power")                  # order of the target file (checked at load)
EF_WORKS = ("hip_work", "knee_work", "knee_absorption", "ankle_work")     # J/kg per stride, all >= 0: positive work hip / knee, negative work knee (size), positive work ankle
EF_WORK_FROM = ((0, 1.0), (1, 1.0), (1, -1.0), (2, 1.0))                # (joint column, sign of the power that counts)
EF_SHARE = (1 / 12, 1 / 12, 1 / 6, 1 / 6, 1 / 4, 1 / 12, 1 / 6)         # EF_CURVES + EF_WORKS, sum 1; design choice (e10 README)
EF_LOG = ("score", *(f"score_{c}" for c in EF_CURVES), *(f"absz_{c}" for c in EF_CURVES), *(f"score_{c}" for c in EF_WORKS), *(f"absz_{c}" for c in EF_WORKS), *EF_WORKS, "hip_positive_power", "ankle_positive_power")
EF_WINDOW = (0.10, 0.30)                                                # part of the stride of the logged hip moment (the finding's window)


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_effort.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteering"
    effort_curve_file: str = ""                   # a relative path starts at the protomotions package
    effort_curve_sha256: str = ""
    effort_curve_linear_mix: float = 0.5
    effort_curve_span: float = 8.0
    effort_curve_pairing: str = "validator"       # or "step"


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteering(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering):
    """knee, force and thorax curve steering + ht_effort_curve."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._load_effort_curve(self._tar_speed.device)

    def _load_effort_curve(self, dev):
        import protomotions

        c = self.config
        if c.effort_curve_pairing not in ("validator", "step"):
            raise ValueError(f"effort_curve_pairing {c.effort_curve_pairing}")
        path = Path(c.effort_curve_file)
        raw = (path if path.is_absolute() else Path(protomotions.__file__).resolve().parent / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != c.effort_curve_sha256:
            raise RuntimeError(f"effort curves {c.effort_curve_file}: SHA differs from the recipe's")
        d = json.loads(raw)
        t = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev)
        m, sd, rms = t("mean"), t("sd"), t("signal_rms")
        # signs: early stance hip extends (-) and generates, the hip flexes at 50 %, the ankle generates its push-off burst between 40 and 70 %
        ok = d["name"] == "effort_curves" and tuple(d["curves"]) == EF_CURVES and m.shape == (len(d["speed"]), 3, 101) == sd.shape and rms.shape == (len(d["speed"]), 3)
        if not (ok and (m[:, 0, 5] < -0.1).all() and (m[:, 0, 50] > 0.1).all() and (m[:, 2, 40:71].amax(-1) > 1).all() and (rms > 0).all()):
            raise RuntimeError(f"effort curves {c.effort_curve_file}: layout or sign")
        self._ef_T = {"speed": t("speed"), "mean": m, "tol": (sd ** 2 + rms[..., None] ** 2).sqrt()}
        self._ef_W = [torch.tensor(d["work"][k], dtype=torch.float32, device=dev) for k in ("mean", "sd")]
        if not (self._ef_W[0].shape == self._ef_W[1].shape == (len(d["speed"]), len(EF_WORKS)) and (self._ef_W[0] > 0).all() and (self._ef_W[1] > 0).all() and tuple(d["work"]["names"]) == EF_WORKS):
            raise RuntimeError(f"effort curves {c.effort_curve_file}: work")
        self._ef_work = torch.zeros(len(self._tar_speed), 2, len(EF_WORKS), device=dev)                    # J/kg, last whole stride of each leg
        self._ef_work_ok = torch.zeros(len(self._tar_speed), 2, dtype=torch.bool, device=dev)
        self._ef_acc = torch.zeros(2 + len(EF_LOG) + 1, device=dev, dtype=torch.float64)
        self._ef_last = None

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) and hasattr(self, "_ef_work"):
            self._ef_work[env_ids] = 0.0
            self._ef_work_ok[env_ids] = False

    def update_gait(self):
        """keeps each leg's joint work of its last whole stride (the strides human_target_sagittal scores)"""
        before, tc_prev = self._leg_strides.clone(), self._sg_tc.clone()
        super().update_gait()
        now = self.env.progress_buf.float()[:, None].expand(-1, 2)
        whole = (self._leg_strides > before) & (before >= 1) & (now - tc_prev <= SG_RING - 3)
        if not bool(whole.any()):
            return
        w = self.stride_work((now - tc_prev).clamp(0, SG_RING - 3), (now - self._sg_tc).clamp(0, 1))
        good = whole & torch.isfinite(w).all(-1)
        self._ef_work[:] = torch.where(good[..., None], w, self._ef_work)
        self._ef_work_ok |= good

    def stride_work(self, age_a, age_b):
        """EF_WORKS (J/kg, [N, 2, 4]) between the landings age_a and age_b (control steps back, force time axis). The ring's state is the one at the END of its step:
        age + 0.5 = the middle of the step whose mean moment is at age, age + 1 = its start (the validator's pairing)."""
        p = torch.arange(101, device=age_a.device, dtype=torch.float32) / 100.0
        age = age_b[..., None] + (age_a - age_b)[..., None] * (1.0 - p)
        T_s = ((age_a - age_b) * self.env.dt).clamp_min(1e-3)
        q = ring_sample(self._sg_kin[..., :3], self._sg_head, age + (0.5 if self.config.effort_curve_pairing == "step" else 1.0))
        m = ring_sample(self._sg_frc[..., :3], self._sg_head, age)                                       # [N, 2, 101, 3] hip, knee, ankle
        q, m = (lowpass_periodic(y.transpose(-1, -2), T_s[..., None], self.config.sagittal_lowpass_hz) for y in (q, m))
        power = m * gradient_101(torch.deg2rad(q), T_s[..., None] / 100.0)                             # [N, 2, 3, 101]
        return torch.stack([torch.trapezoid((s * power[..., j, :]).clamp_min(0.0), dim=-1) for j, s in EF_WORK_FROM], -1) * T_s[..., None] / 100.0

    def work_z(self):
        """z of the last stride's EF_WORKS, [N, 2, 4]."""
        i, a, k = self._effort_speed()
        m, sd = (torch.lerp(x[i], x[i + 1], a[:, None]) for x in self._ef_W)
        return (self._ef_work - m[:, None]) / (sd * k[:, None])[:, None]

    def _effort_speed(self):
        """lower speed row, fraction to the next one, widening of the tolerance, [N] each."""
        v, sp = self._tar_speed, self._ef_T["speed"]
        u = v.clamp(float(sp[0]), float(sp[-1]))
        i = (torch.bucketize(u, sp, right=True) - 1).clamp(0, len(sp) - 2)
        k = (1 + self.config.ratio_tolerance_gain * (self.target_ratio() - 1).abs()) * torch.where(v < SG_LOW, LOW_SPEED_TOL, 1.0)
        return i, (u - sp[i]) / (sp[i + 1] - sp[i]), k

    def effort_now(self):
        """hip moment (N m/kg), hip power, ankle power (W/kg) of this control step, [N, 2, 3]."""
        h, dt = self._sg_head, self.env.dt
        q = lambda back: self._sg_kin[:, (h - back) % SG_RING][..., [EF_HIP, EF_ANKLE]]                # deg; back 0 = the state read now
        w = torch.deg2rad((q(0) - q(2)) / (2 * dt) if self.config.effort_curve_pairing == "validator" else (q(0) - q(1)) / dt)
        mom = self._sig[..., [N_ANG + EF_HIP, N_ANG + EF_ANKLE]]
        return torch.cat([mom[..., :1], mom * w], -1)

    def effort_curve_z(self, x):
        """z of effort_now() values against people's curve at the force sample's percent, [N, 2, 3]."""
        T, (_, p), (i, a, k) = self._ef_T, self.knee_curve_index(), self._effort_speed()
        at = lambda k: torch.lerp(T[k][i[:, None], :, p], T[k][i[:, None] + 1, :, p], a[:, None, None])              # [N, 2, 3]
        return (x - at("mean")) / (at("tol") * k[:, None, None])

    def compute_scores(self):
        s = super().compute_scores()
        c = self.config
        x = self.effort_now()
        z = self.effort_curve_z(x)
        sc = upper_score(z, c.effort_curve_linear_mix, c.effort_curve_span)
        zw = self.work_z()
        sw = upper_score(zw, c.effort_curve_linear_mix, c.effort_curve_span)
        leg = (torch.cat([sc, sw], -1) * torch.tensor(EF_SHARE, device=sc.device)).sum(-1)
        s["effort_curve"] = self.gate(leg, self._valid & self._ef_work_ok)
        self._ef_last = torch.cat([leg[..., None], sc, z.abs(), sw, zw.abs(), self._ef_work, x[..., 1:].clamp_min(0.0), x[..., :1]], -1)
        return s

    def step(self):
        super().step()
        if self._ef_last is None:
            return
        walk = (self._tar_speed >= self.config.cadence_min_speed) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        ok = (walk[:, None] & self._valid & self._ef_work_ok).double()                          # [N, 2] legs
        win = ok * ((self._pct >= EF_WINDOW[0]) & (self._pct <= EF_WINDOW[1]))
        w = torch.cat([ok[..., None].expand(-1, -1, len(EF_LOG)), win[..., None]], -1)
        x = torch.nan_to_num(self._ef_last.double(), nan=0.0, posinf=0.0, neginf=0.0)
        self._ef_acc[0] += ok.sum()
        self._ef_acc[1] += win.sum()
        self._ef_acc[2:] += (x * w).sum((0, 1))

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._ef_acc.tolist()
        self._ef_acc.zero_()
        if a[0] < 1:
            print(f"[v50_effortcurve] epoch {epoch} no steady walking samples", flush=True)
            return
        out = {k: a[2 + i] / a[0] for i, k in enumerate(EF_LOG)}
        out["hip_moment_10_30"] = a[-1] / a[1] if a[1] >= 1 else float("nan")
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/effortcurve_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        print(f"[v50_effortcurve] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f} | "
              + ", ".join(f"{c} {out[f'score_{c}']:.3f} |z| {out[f'absz_{c}']:.2f}" for c in EF_CURVES)
              + "".join(f", {c} {out[f'score_{c}']:.3f} |z| {out[f'absz_{c}']:.2f}" for c in EF_WORKS) + " || J/kg per stride " + " ".join(f"{c} {out[c]:.3f}" for c in EF_WORKS) + f" | mean positive power hip {out['hip_positive_power']:.3f}, ankle {out['ankle_positive_power']:.3f} W/kg | hip moment at 10-30 % "
              f"{out['hip_moment_10_30']:.3f} N m/kg (- = extending)", flush=True)
