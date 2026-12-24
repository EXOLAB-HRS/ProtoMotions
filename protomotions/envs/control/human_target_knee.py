# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Knee curve term (candidate, 2026-12-24, no version name; human-plant-v2 output/261224/e04_teacher_v54_gv2t_kneecurve, recipe
gv2t_kneefix_amp40_m2_kc4_r1). New file: no existing class is changed.

Why: every gv2t policy so far stands on a knee held at or behind straight. Run M2 (kneefix_amp40_kl3_mom15 s3202, epoch 850, right leg, 1.0 m/s,
10 % of the stride; target table in brackets): knee -1.5 deg (11.2 +- 5.2), net knee moment about +0.27 N m/kg, flexing (-0.15 +- 0.15,
extending); the active extension moment in stance is below 7 N m in 99 % of the samples. The rewards that read this curve cannot pull it back:
human_angles / human_moments average z^2 over 7 / 4 signals before a kernel without a linear part, so one joint 2-3 SD off moves the score by
a few hundredths, and knee_landing_focus reads two numbers per stride. The AMASS pack flexes the knee 13-19 deg in loading, so the
discriminator does not ask for the straight knee.

  ht_knee_curve = leg mean of 1/2 s(z_angle) + 1/2 s(z_moment),   s(z) = (1 - m) K(z) + m clamp(1 - |z| / span, 0, 1)   (m 0.5, span 8)
  z_angle  = (knee flexion now - people's mean curve(pct)) / tolerance(pct), absolute angle, no stride mean removed
  z_moment = the same with the net knee moment (N m/kg, + flexion = the sign of the angle; the solver moment of human_moments)

over the whole stride, each leg; gate = HumanTargetSteering.gate (start-up 1, invalid phase 0, x speed match, 1 without a walking command).
Targets: angle_mean / moment_mean and *_tol_total (between people, absolute curves) of the table human_angles reads, linear in the
commanded speed from 0.6 m/s; tolerance x the table's speed factor x (1 + ratio_tolerance_gain |rho* - 1|), LOW_SPEED_TOL below that, as there.
Gait percent = the validator's axis (human_target_focus3 "pct"): the state read now is one control step later than the force sample of the
same step. human_angles reads its table up to about 3 % of the stride earlier, 9 deg at the swing knee's 3 deg per %; an absolute curve
cannot afford that.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

from protomotions.envs.control.human_target_focus3 import (HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig)
from protomotions.envs.control.human_target_steering import LOW_SPEED_FLOOR, LOW_SPEED_TOL, N_ANG
from protomotions.envs.control.human_target_upper import upper_score

KNEE = 1                                              # column of the knee in angle_* and moment_* (hip, knee, ankle, ...), checked at load
KC_LOG = ("score", "score_angle", "score_moment", "absz_angle", "absz_moment", "loading_angle", "loading_moment")
KC_LOADING = (0.05, 0.20)                             # gait fraction of the logged loading means


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_knee.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteering"
    knee_curve_linear_mix: float = 0.5
    knee_curve_span: float = 8.0


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteering(HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering):
    """focus3 steering + ht_knee_curve."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._load_knee_curve(np.load(config.targets_file), self._tar_speed.device)     # SHA checked by HumanTargetSteering

    def _load_knee_curve(self, d, dev):
        if not (str(d["angle_names"][KNEE]).startswith("knee") and str(d["moment_names"][KNEE]).startswith("knee")):
            raise RuntimeError(f"knee curve targets: column {KNEE} is {d['angle_names'][KNEE]} / {d['moment_names'][KNEE]}")
        t = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=dev)
        self._kc_T = {"speed": t(d["speed"]), "angle": t(d["angle_mean"][..., KNEE]), "angle_tol": t(d["angle_tol_total"][:, KNEE]),
                      "moment": t(d["moment_mean"][..., KNEE]), "moment_tol": t(d["moment_tol_total"][:, KNEE]),
                      "factor_angle": t(d["factor_angle"]), "factor_kinetic": t(d["factor_kinetic"])}
        used = d["speed"] >= LOW_SPEED_FLOOR - 1e-6
        if (d["factor_angle"][used] < 1).any() or (d["factor_kinetic"][used] < 1).any():
            raise RuntimeError("knee curve targets: a speed at or above the floor has no valid target")
        self._kc_acc = torch.zeros(1 + 2 * len(KC_LOG), device=dev, dtype=torch.float64)
        self._kc_last = None

    def knee_curve_index(self):
        """nearest gait percent ([N, 2] long) of the state read now and of the force / moment sample of this step, validator's axis."""
        stride = self._leg_stride.clamp_min(1.0)
        steps = self._pct * stride + (self._leg_onset - self._sg_tc).clamp(0.0, 1.0)
        at = lambda x: ((x / stride).clamp(0, 1) * 100).round().long()
        return at(steps + 1.0), at(steps)

    def knee_curve_z(self):
        """(z of the knee angle, z of the knee moment), [N, 2] each."""
        T, v, sp = self._kc_T, self._tar_speed, self._kc_T["speed"]
        x = v.clamp(max(float(sp[0]), LOW_SPEED_FLOOR), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = (x - sp[i]) / (sp[i + 1] - sp[i])
        near = torch.where(a < 0.5, i, i + 1)
        wide = 1 + self.config.ratio_tolerance_gain * (self.target_ratio() - 1).abs()
        low = v < LOW_SPEED_FLOOR - 0.05
        tol = lambda k: (torch.where(low, LOW_SPEED_TOL, T[k][near]) * wide)[:, None]
        curve = lambda k, p: torch.lerp(T[k][i[:, None], p], T[k][i[:, None] + 1, p], a[:, None])
        ps, pf = self.knee_curve_index()
        return ((self._sig[..., KNEE] - curve("angle", ps)) / (T["angle_tol"][ps] * tol("factor_angle")),
                (self._sig[..., N_ANG + KNEE] - curve("moment", pf)) / (T["moment_tol"][pf] * tol("factor_kinetic")))

    def compute_scores(self):
        s = super().compute_scores()
        c = self.config
        za, zm = self.knee_curve_z()
        sa, sm = (upper_score(z, c.knee_curve_linear_mix, c.knee_curve_span) for z in (za, zm))
        s["knee_curve"] = self.gate(0.5 * (sa + sm), self._valid)
        self._kc_last = torch.stack([0.5 * (sa + sm), sa, sm, za.abs(), zm.abs(), self._sig[..., KNEE], self._sig[..., N_ANG + KNEE]], -1)
        return s

    def step(self):
        super().step()
        if self._kc_last is None:
            return
        walk = (self._tar_speed >= self.config.cadence_min_speed) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        ok = (walk[:, None] & self._valid).double()                                       # [N, 2] legs
        load = ok * ((self._pct >= KC_LOADING[0]) & (self._pct <= KC_LOADING[1]))
        w = torch.stack([ok] * 5 + [load] * 2, -1)
        x = torch.nan_to_num(self._kc_last.double(), nan=0.0, posinf=0.0, neginf=0.0)
        self._kc_acc[0] += ok.sum()
        self._kc_acc[1:] += torch.cat([(x * w).sum((0, 1)), w.sum((0, 1))])

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._kc_acc.tolist()
        self._kc_acc.zero_()
        if a[0] < 1:
            print(f"[v50_kneecurve] epoch {epoch} no steady walking samples", flush=True)
            return
        F = len(KC_LOG)
        out = {k: a[1 + i] / a[1 + F + i] if a[1 + F + i] >= 1 else float("nan") for i, k in enumerate(KC_LOG)}
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/kneecurve_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        print(f"[v50_kneecurve] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f} (angle {out['score_angle']:.3f} |z| "
              f"{out['absz_angle']:.2f}, moment {out['score_moment']:.3f} |z| {out['absz_moment']:.2f}) || 5-20 % of the stride: knee "
              f"{out['loading_angle']:.1f} deg, moment {out['loading_moment']:.3f} N m/kg (- = extending)", flush=True)
