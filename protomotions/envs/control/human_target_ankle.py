# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Ankle curve term (candidate, 2026-12-25, no version name; human-plant-v2 output/261225, round 4, recipes gv2t_kneefix_amp40_m2_*ac4_r1).
New file: no existing class is changed.

Why: no gv2t policy pushes off like people at 1.0 m/s. Run C2 (kc4_fx4_mom30_up30_th18 s3202, epoch 850): ankle power peak 1.43 W/kg (people 2.47 +-
0.57), largest plantarflexion at 67.6 % of the stride (65.0 +- 1.4). The moment is people's (peak -1.30 N m/kg, people -1.26 +- 0.11); the angle is
late: +5.9 deg at 60 % of the stride (people -2.7), +7.7 deg at 76 % (1.5), -11.2 deg at 8 % (-5.6). The ankle turns slowly while the moment acts, so
the power is small. pushoff_focus reads numbers per stride, and tripling its weight (runs N2, P1) did not raise this peak; human_angles averages z^2
over seven angles before a kernel without a linear part.

  ht_ankle_curve = leg mean of 1/2 s(z_angle) + 1/2 s(z_moment),   s(z) = (1 - m) K(z) + m clamp(1 - |z| / span, 0, 1)   (m 0.5, span 8)
  z_angle  = (ankle dorsiflexion now - people's mean curve(pct)) / tolerance(pct), absolute angle, no stride mean removed
  z_moment = the same with the net ankle moment (N m/kg, + dorsiflexion = the sign of the angle)

= the formula of ht_knee_curve on the ankle column: same tables, speed interpolation, tolerance factors, gait percents (state / force sample) and gate.
Two classes, because the term is used with and without thorax_curve; the shared part is AnkleCurveMixin.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from protomotions.envs.control.human_target_force import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering,
                                                          HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig)
from protomotions.envs.control.human_target_steering import LOW_SPEED_FLOOR, LOW_SPEED_TOL, N_ANG
from protomotions.envs.control.human_target_thorax import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig)
from protomotions.envs.control.human_target_upper import upper_score

ANKLE = 2                                             # column of the ankle in angle_* and moment_*, checked at load
AK_LOG = ("score", "score_angle", "score_moment", "absz_angle", "absz_moment", "pushoff_angle", "swing_angle")
AK_WINDOWS = ((56, 64), (72, 84))                     # gait percents (the term's own, validator's axis) of the two logged mean angles


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceAnkleVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_ankle.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceAnkleVicSteering"
    ankle_curve_linear_mix: float = 0.5
    ankle_curve_span: float = 8.0


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxAnkleVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_ankle.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxAnkleVicSteering"
    ankle_curve_linear_mix: float = 0.5
    ankle_curve_span: float = 8.0


class AnkleCurveMixin:
    """+ ht_ankle_curve, on a steering that has the knee curve term."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._load_ankle_curve(np.load(config.targets_file), self._tar_speed.device)    # SHA checked by HumanTargetSteering

    def _load_ankle_curve(self, d, dev):
        if not (str(d["angle_names"][ANKLE]) == str(d["moment_names"][ANKLE]) == "ankle_dorsiflexion"):
            raise RuntimeError(f"ankle curve targets: column {ANKLE} is {d['angle_names'][ANKLE]} / {d['moment_names'][ANKLE]}")
        i = int(np.argmin(np.abs(d["speed"] - 1.0)))
        a, m = d["angle_mean"][i, :, ANKLE], d["moment_mean"][i, :, ANKLE]
        if not (a[48] > 5 and a[64] < 0 and m[48] < -1 and min(d["angle_tol_total"][:, ANKLE].min(), d["moment_tol_total"][:, ANKLE].min()) > 0):
            raise RuntimeError("ankle curve targets: no dorsiflexed ankle with a plantarflexing moment at 48 % and plantarflexed ankle at 64 % of the stride")
        t = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=dev)
        self._ak_T = {"angle": t(d["angle_mean"][..., ANKLE]), "angle_tol": t(d["angle_tol_total"][:, ANKLE]),
                      "moment": t(d["moment_mean"][..., ANKLE]), "moment_tol": t(d["moment_tol_total"][:, ANKLE])}
        self._ak_acc = torch.zeros(1 + 2 * len(AK_LOG), device=dev, dtype=torch.float64)
        self._ak_last = self._ak_pct = None

    def ankle_curve_z(self):
        """(z of the ankle angle, z of the ankle moment), [N, 2] each; as knee_curve_z."""
        T, K, v, sp = self._ak_T, self._kc_T, self._tar_speed, self._kc_T["speed"]
        x = v.clamp(max(float(sp[0]), LOW_SPEED_FLOOR), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = (x - sp[i]) / (sp[i + 1] - sp[i])
        near = torch.where(a < 0.5, i, i + 1)
        wide = 1 + self.config.ratio_tolerance_gain * (self.target_ratio() - 1).abs()
        low = v < LOW_SPEED_FLOOR - 0.05
        tol = lambda k: (torch.where(low, LOW_SPEED_TOL, K[k][near]) * wide)[:, None]
        curve = lambda k, p: torch.lerp(T[k][i[:, None], p], T[k][i[:, None] + 1, p], a[:, None])
        ps, pf = self.knee_curve_index()
        return ((self._sig[..., ANKLE] - curve("angle", ps)) / (T["angle_tol"][ps] * tol("factor_angle")),
                (self._sig[..., N_ANG + ANKLE] - curve("moment", pf)) / (T["moment_tol"][pf] * tol("factor_kinetic")))

    def compute_scores(self):
        s = super().compute_scores()
        c = self.config
        za, zm = self.ankle_curve_z()
        sa, sm = (upper_score(z, c.ankle_curve_linear_mix, c.ankle_curve_span) for z in (za, zm))
        s["ankle_curve"] = self.gate(0.5 * (sa + sm), self._valid)
        ang = self._sig[..., ANKLE].clone()
        self._ak_last, self._ak_pct = torch.stack([0.5 * (sa + sm), sa, sm, za.abs(), zm.abs(), ang, ang], -1), self.knee_curve_index()[0]
        return s

    def step(self):
        super().step()
        if self._ak_last is None:
            return
        walk = (self._tar_speed >= self.config.cadence_min_speed) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        ok = (walk[:, None] & self._valid).double()                                       # [N, 2] legs
        w = torch.stack([ok] * 5 + [ok * ((self._ak_pct >= lo) & (self._ak_pct <= hi)) for lo, hi in AK_WINDOWS], -1)
        x = torch.nan_to_num(self._ak_last.double(), nan=0.0, posinf=0.0, neginf=0.0)
        self._ak_acc[0] += ok.sum()
        self._ak_acc[1:] += torch.cat([(x * w).sum((0, 1)), w.sum((0, 1))])

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._ak_acc.tolist()
        self._ak_acc.zero_()
        if a[0] < 1:
            print(f"[v50_anklecurve] epoch {epoch} no steady walking samples", flush=True)
            return
        F = len(AK_LOG)
        out = {k: a[1 + i] / a[1 + F + i] if a[1 + F + i] >= 1 else float("nan") for i, k in enumerate(AK_LOG)}
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/anklecurve_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        print(f"[v50_anklecurve] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f} (angle {out['score_angle']:.3f} |z| "
              f"{out['absz_angle']:.2f}, moment {out['score_moment']:.3f} |z| {out['absz_moment']:.2f}) || ankle angle (deg, + dorsiflexed): 56-64 % of the "
              f"stride {out['pushoff_angle']:.1f}, 72-84 % {out['swing_angle']:.1f}", flush=True)


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceAnkleVicSteering(AnkleCurveMixin, HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering):
    """knee curve + force curve steering + ht_ankle_curve."""


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxAnkleVicSteering(AnkleCurveMixin, HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering):
    """knee curve + force curve + thorax curve steering + ht_ankle_curve."""
