# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Thorax curve term (candidate, 2026-12-25, no version name; human-plant-v2 output/261225/e03_teacher_v54_gv2t_thoraxcurve, recipe
gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_r1). New file: no existing class is changed.

Why: run C2 (kc4_fx4_mom30_up30_th18, s3202) passes gait_val_v2 L1-L5 at epoch 850 and fails L6 on one family, the thorax: 1.0 m/s, epochs
700 / 850 / last, thorax against pelvis rotation range 26 / 28 / 27 deg (people 12.4 +- 2.8), thorax tilt range 5.8 / 6.0 / 6.4 deg
(2.9 +- 0.9). Tripling the weights of the terms that read these quantities (thorax_focus, upper3_focus) did not shrink them (rotation in
C1, without the higher weights: 21 / 21 / 25 deg): they read one range per stride, known after landing, and give no direction within the stride.
trunk_posture (weight 0.3) reads the curves, but averages z^2 over four signals before a kernel without a linear part.

  ht_thorax_curve = leg mean of 1/2 s(z_rot) + 1/2 s(z_tilt),   s(z) = (1 - m) K(z) + m clamp(1 - |z| / span, 0, 1)   (m 0.5, span 8)
  z_rot  = (thorax against pelvis rotation now, + = this leg's shoulder forward - people's mean curve(pct)) / tolerance
           absolute angle: a constant twist is a fault (people's mean 0 by symmetry); tolerance = sqrt(tol_shape(pct)^2 + tol_offset^2)
  z_tilt = (thorax tilt in the walking direction now, + = forward - its mean over this leg's last whole stride - people's curve(pct)) / tol_shape(pct)
           the stride mean is left to posture_means / upper_targets / thorax_focus, which hold it inside people's band

over the whole stride, each leg, once that leg has one whole stride; gate and gait percent (validator's axis, state now) as knee_curve.
Channels: HumanTargetUpperSteering._u_now (rotation matrices of the pelvis and chest bodies, validator's definition). Targets: trunk_shape,
trunk_tol_shape, trunk_tol_offset of the table trunk_posture reads (Van Criekinge 53 design people, 1.0-1.6 m/s, no speed dependence).
Tolerance x (1 + ratio_tolerance_gain |rho* - 1|), x LOW_SPEED_TOL below 0.85 m/s (no Van Criekinge person there), as ht_upper.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from protomotions.envs.control.human_target_force import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering,
                                                          HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig)
from protomotions.envs.control.human_target_steering import LOW_SPEED_TOL
from protomotions.envs.control.human_target_upper import CH, FEATS, VC_LOW, upper_score

TC_ROT, TC_TILT = CH.index("trunk_rot"), CH.index("thorax_tilt")         # columns of _u_now
TC_LEAN_MEAN = FEATS.index("thorax_lean_mean")                          # column of _u_feat: mean thorax tilt of the leg's last whole stride
TC_LOG = ("score", "score_rot", "score_tilt", "absz_rot", "absz_tilt", "abs_rot", "abs_tilt")


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_thorax.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering"
    thorax_curve_linear_mix: float = 0.5
    thorax_curve_span: float = 8.0


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering):
    """knee curve + force curve steering + ht_thorax_curve."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._load_thorax_curve(np.load(config.targets_file), self._tar_speed.device)   # SHA checked by HumanTargetSteering

    def _load_thorax_curve(self, d, dev):
        t = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=dev)
        names = [str(x) for x in d["trunk_names"]]
        r, l = names.index("rotation_ipsi_shoulder_fwd"), names.index("lean_world")
        shape, tol = d["trunk_shape"], d["trunk_tol_shape"]
        # at landing the ipsi shoulder is back, half a stride later forward; rotation mean 0
        if not (shape[0, r] < -3 and shape[50, r] > 3 and abs(d["trunk_offset"][r]) < 1e-6 and tol[:, [r, l]].min() > 0):
            raise RuntimeError("thorax curve targets: rotation_ipsi_shoulder_fwd is not back at landing / forward at 50 % of the stride")
        if (float(d["trunk_sign_R"][2]), float(d["trunk_sign_L"][2])) != (1.0, -1.0):
            raise RuntimeError("thorax curve targets: + turn is not to the left")
        self._tx_T = {"rot": t(shape[:, r]), "rot_tol": t(np.sqrt(tol[:, r] ** 2 + d["trunk_tol_offset"][r] ** 2)),
                      "tilt": t(shape[:, l]), "tilt_tol": t(tol[:, l])}
        self._tx_side = torch.tensor([-1.0, 1.0], device=dev)                           # L, R leg: + turn (to the left) brings the RIGHT shoulder forward
        self._tx_acc = torch.zeros(1 + len(TC_LOG), device=dev, dtype=torch.float64)
        self._tx_last = None

    def thorax_curve_now(self):
        """(rotation, + = ipsi shoulder forward; tilt about its last whole-stride mean), deg, [N, 2] each."""
        return self._u_now[..., TC_ROT] * self._tx_side, self._u_now[..., TC_TILT] - self._u_feat[..., TC_LEAN_MEAN]

    def thorax_curve_z(self):
        """(z of the rotation, z of the tilt), [N, 2] each."""
        T, (rot, tilt), (p, _) = self._tx_T, self.thorax_curve_now(), self.knee_curve_index()
        k = 1 + self.config.ratio_tolerance_gain * (self.target_ratio() - 1).abs()
        k = (k * torch.where(self._tar_speed < VC_LOW, LOW_SPEED_TOL, 1.0))[:, None]
        return (rot - T["rot"][p]) / (T["rot_tol"][p] * k), (tilt - T["tilt"][p]) / (T["tilt_tol"][p] * k)

    def compute_scores(self):
        s = super().compute_scores()
        c = self.config
        zr, zt = self.thorax_curve_z()
        sr, st = (upper_score(z, c.thorax_curve_linear_mix, c.thorax_curve_span) for z in (zr, zt))
        s["thorax_curve"] = self.gate(0.5 * (sr + st), self._valid & self._u_ok)
        rot, tilt = self.thorax_curve_now()
        self._tx_last = torch.stack([0.5 * (sr + st), sr, st, zr.abs(), zt.abs(), rot.abs(), tilt.abs()], -1)
        return s

    def step(self):
        super().step()
        if self._tx_last is None:
            return
        walk = (self._tar_speed >= self.config.cadence_min_speed) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        ok = (walk[:, None] & self._valid & self._u_ok).double()                          # [N, 2] legs
        x = torch.nan_to_num(self._tx_last.double(), nan=0.0, posinf=0.0, neginf=0.0)
        self._tx_acc[0] += ok.sum()
        self._tx_acc[1:] += (x * ok[..., None]).sum((0, 1))

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._tx_acc.tolist()
        self._tx_acc.zero_()
        if a[0] < 1:
            print(f"[v50_thoraxcurve] epoch {epoch} no steady walking samples", flush=True)
            return
        out = {k: a[1 + i] / a[0] for i, k in enumerate(TC_LOG)}
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/thoraxcurve_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        print(f"[v50_thoraxcurve] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f} (rotation {out['score_rot']:.3f} |z| "
              f"{out['absz_rot']:.2f}, tilt {out['score_tilt']:.3f} |z| {out['absz_tilt']:.2f}) || mean |angle| over the stride: thorax against pelvis "
              f"rotation {out['abs_rot']:.2f} deg (people 4.0), tilt about its stride mean {out['abs_tilt']:.2f} deg (people 0.4)", flush=True)
