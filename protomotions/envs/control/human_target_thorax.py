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

Option thorax_curve_lab_file (2026-12-26, round 7, default None = off, nothing changes): a third part, the thorax rotation in the frame of
the commanded direction (channel thorax_rotation of human_target_focus3, the validator's thorax_rotation_rom):
  ht_thorax_curve = leg mean of 1/3 s(z_rot) + 1/3 s(z_tilt) + 1/3 s(z_lab)
  z_lab = (rotation now, + = this leg's shoulder forward - its mean over this leg's last whole stride - people's curve(pct)) / SD(pct)
Why: z_rot is the difference between two bodies and does not hold the thorax itself. 1.0 m/s, epoch 850 / last: run A 11.0 / 8.9 deg, run B with
the same term 17.5 / 17.0 deg, E2 17.6 / 18.6 deg (people 7.6 +- 1.7) at a thorax against pelvis range of 20-23 deg in all of them.
Curve file: scripts/build_thorax_rotation_targets.py of human-plant-v2 output/261226/e06_teacher_v54_gv2t_round7 (the validator's design people,
18 at 1.0 m/s, 23 at 1.4 m/s; 0.8 m/s = the 1.0 m/s curve), linear in the commanded speed.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from protomotions.envs.control.human_target_focus3 import F3_CH
from protomotions.envs.control.human_target_force import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering,
                                                          HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig)
from protomotions.envs.control.human_target_sagittal import SG_RING
from protomotions.envs.control.human_target_steering import LOW_SPEED_TOL
from protomotions.envs.control.human_target_upper import CH, FEATS, VC_LOW, upper_score

TC_ROT, TC_TILT = CH.index("trunk_rot"), CH.index("thorax_tilt")         # columns of _u_now
TC_LEAN_MEAN = FEATS.index("thorax_lean_mean")                          # column of _u_feat: mean thorax tilt of the leg's last whole stride
TC_LOG = ("score", "score_rot", "score_tilt", "absz_rot", "absz_tilt", "abs_rot", "abs_tilt")
TC_LAB = F3_CH.index("thorax_rotation")                                 # column of _f3_ring: thorax yaw in the commanded direction, + = to the left
TC_LAB_LOG = ("score_lab", "absz_lab", "abs_lab")                       # logged only with thorax_curve_lab_file


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_thorax.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering"
    thorax_curve_linear_mix: float = 0.5
    thorax_curve_span: float = 8.0
    thorax_curve_lab_file: Optional[str] = None      # JSON of the thorax rotation curve; a relative path starts at the protomotions package; None = off
    thorax_curve_lab_sha256: Optional[str] = None


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering):
    """knee curve + force curve steering + ht_thorax_curve."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._load_thorax_curve(np.load(config.targets_file), self._tar_speed.device)   # SHA checked by HumanTargetSteering
        if config.thorax_curve_lab_file:
            self._load_thorax_lab(config.thorax_curve_lab_file, config.thorax_curve_lab_sha256, self._tar_speed.device)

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
        self._tx_lab = None

    def _load_thorax_lab(self, file, sha, dev):
        import protomotions

        path = Path(file)
        raw = (path if path.is_absolute() else Path(protomotions.__file__).resolve().parent / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise RuntimeError(f"thorax rotation curve {file}: SHA differs from the recipe's")
        d = json.loads(raw)
        t = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev)
        m, s = t("mean"), t("sd")
        # at landing the ipsi shoulder is back, half a stride later forward; the stride mean is removed
        if d["name"] != "thorax_rotation" or m.shape != (len(d["speed"]), 101) or s.shape != m.shape or not (s.min() > 0 and (m[:, 0] < -1).all() and (m[:, 50] > 1).all() and m[:, :100].mean(1).abs().max() < 1e-3):
            raise RuntimeError(f"thorax rotation curve {file}: layout, sign or stride mean")
        self._tx_lab = {"speed": t("speed"), "mean": m, "sd": s}
        n = len(self._tar_speed)
        self._tx_lab_sum, self._tx_lab_n, self._tx_lab_mean = (torch.zeros(n, 2, device=dev) for _ in range(3))
        self._tx_lab_ok = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._tx_acc = torch.zeros(1 + len(TC_LOG) + len(TC_LAB_LOG), device=dev, dtype=torch.float64)

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) and getattr(self, "_tx_lab", None) is not None:
            for x in (self._tx_lab_sum, self._tx_lab_n, self._tx_lab_mean):
                x[env_ids] = 0.0
            self._tx_lab_ok[env_ids] = False

    def thorax_lab_now(self):
        """thorax rotation in the frame of the commanded direction, + = ipsi shoulder forward, deg, [N, 2]."""
        return self._f3_ring[:, self._sg_head % SG_RING][..., TC_LAB] * self._tx_side

    def update_gait(self):
        """keeps each leg's mean thorax rotation over its last whole stride (landing to landing)"""
        before = self._leg_strides.clone() if self._tx_lab is not None else None
        super().update_gait()
        if self._tx_lab is None:
            return
        landed = self._leg_strides > before
        self._thorax_lab_accumulate(landed, landed & (before >= 1))

    def _thorax_lab_accumulate(self, landed, whole):
        self._tx_lab_mean[:] = torch.where(whole, self._tx_lab_sum / self._tx_lab_n.clamp_min(1.0), self._tx_lab_mean)
        self._tx_lab_ok |= whole
        self._tx_lab_sum[:] = torch.where(landed, 0.0, self._tx_lab_sum) + self.thorax_lab_now()
        self._tx_lab_n[:] = torch.where(landed, 0.0, self._tx_lab_n) + 1.0

    def thorax_lab_z(self):
        """z of the thorax rotation about its last whole-stride mean, [N, 2]."""
        T, v, (p, _) = self._tx_lab, self._tar_speed, self.knee_curve_index()
        sp = T["speed"]
        x = v.clamp(float(sp[0]), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = ((x - sp[i]) / (sp[i + 1] - sp[i]))[:, None]
        at = lambda k: torch.lerp(T[k][i[:, None], p], T[k][i[:, None] + 1, p], a)
        k = 1 + self.config.ratio_tolerance_gain * (self.target_ratio() - 1).abs()
        k = (k * torch.where(v < VC_LOW, LOW_SPEED_TOL, 1.0))[:, None]
        return (self.thorax_lab_now() - self._tx_lab_mean - at("mean")) / (at("sd") * k)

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
        rot, tilt = self.thorax_curve_now()
        if self._tx_lab is None:
            s["thorax_curve"] = self.gate(0.5 * (sr + st), self._valid & self._u_ok)
            self._tx_last = torch.stack([0.5 * (sr + st), sr, st, zr.abs(), zt.abs(), rot.abs(), tilt.abs()], -1)
            return s
        zl = self.thorax_lab_z()
        sl = upper_score(zl, c.thorax_curve_linear_mix, c.thorax_curve_span)
        leg = (sr + st + sl) / 3
        s["thorax_curve"] = self.gate(leg, self._valid & self._u_ok & self._tx_lab_ok)
        self._tx_last = torch.stack([leg, sr, st, zr.abs(), zt.abs(), rot.abs(), tilt.abs(), sl, zl.abs(), (self.thorax_lab_now() - self._tx_lab_mean).abs()], -1)
        return s

    def step(self):
        super().step()
        if self._tx_last is None:
            return
        walk = (self._tar_speed >= self.config.cadence_min_speed) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        ok = walk[:, None] & self._valid & self._u_ok
        ok = (ok if self._tx_lab is None else ok & self._tx_lab_ok).double()              # [N, 2] legs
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
        out = {k: a[1 + i] / a[0] for i, k in enumerate(TC_LOG + (TC_LAB_LOG if self._tx_lab is not None else ()))}
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/thoraxcurve_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        print(f"[v50_thoraxcurve] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f} (rotation {out['score_rot']:.3f} |z| "
              f"{out['absz_rot']:.2f}, tilt {out['score_tilt']:.3f} |z| {out['absz_tilt']:.2f}) || mean |angle| over the stride: thorax against pelvis "
              f"rotation {out['abs_rot']:.2f} deg (people 4.0), tilt about its stride mean {out['abs_tilt']:.2f} deg (people 0.4)"
              + (f" || lab rotation {out['score_lab']:.3f} |z| {out['absz_lab']:.2f}, about its stride mean {out['abs_lab']:.2f} deg (people's curve 1.7)" if self._tx_lab is not None else ""), flush=True)
