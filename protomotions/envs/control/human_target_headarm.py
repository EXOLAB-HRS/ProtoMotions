# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Head and arm curve term (candidate, 2026-12-27, no version name; human-plant-v2 output/261227/e03_teacher_v54_gv2t_headarm). New file: no
existing class is changed.

Why: the best teacher (kaR2_avg, passes gait_val_v2 L1-L6) turns its head left and right by 41 deg per stride (people 5 +- 2) around a mean of 24 deg to
the right, swings the shoulders by 30 deg (left) and 10 deg (right) and walks with nearly straight elbows (mean flexion 8 / 16 deg, people 32 +- 5). No
reward reads the head's rotation; the arm terms read one number per stride or both arms together.

  ht_upper_curve = leg mean of 1/3 S(head rotation) + 1/3 S(shoulder flexion) + 1/3 S(elbow flexion), the arm of the leg's own side
  S = 1/2 s(z_abs) + 1/2 s(z_shape),   s(z) = (1 - m) K(z) + m clamp(1 - |z| / span, 0, 1)   (m 0.5, span 16)
  z_abs   = (angle now - people's mean curve(pct)) / sqrt(SD_shape(pct)^2 + SD_mean^2)          level and shape: a constant turn or a straight elbow is a fault
  z_shape = (angle now - its mean over this leg's last whole stride - people's shape(pct)) / SD_shape(pct)          swing range and timing alone
Head rotation: yaw of the head body in the frame of the commanded direction, + = this leg's shoulder side forward (sign of the validator's head_rotation);
its mean target is 0 (straight ahead), not the people's 0.7 / -0.5 deg. Shoulder and elbow flexion: channels of HumanTargetUpperSteering._u_now.
Standing: s(head yaw / SD_mean) alone; people's standing arm angles are not in the data.
Gate and gait percent (validator's axis, state now) as knee_curve; tolerance widening as ht_upper. Targets: headarm_curve_targets.json next to the robot config
(e03 scripts/build_headarm_targets.py), the validator's design people only, linear in the commanded speed.
2026-12-28, option by the target file (headarm_curve_targets_abd.json, 4 curves instead of 3): shoulder abduction as a fourth part, 1/4 each. Why: the run with the
3 curves (kaR4) brought head, shoulder and elbow flexion into people's range, and its arms went out to 23 deg of abduction (people 10.5 +- 3.8): the only abduction term of the separate
signal (frontal_shape) reads its shape and range, not its mean. With the 3-curve file nothing changes.
Made for the separate learning signal of protomotions/agents/amp/split_stream.py: the recipe gives the term environment weight 0.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from protomotions.envs.control.human_target_effort import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteering,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteeringConfig)
from protomotions.envs.control.human_target_steering import LOW_SPEED_TOL
from protomotions.envs.control.human_target_upper import CH, VC_LOW, quat_to_mat, rot_z, upper_score, yxz_deg

HA_CH = ("head_rotation", "shoulder_flexion", "elbow_flexion")           # order of the target file (checked at load)
HA_CH4 = HA_CH + ("shoulder_abduction",)                                # 2026-12-28: target file with a fourth curve; which one is decided by the file
HA_ARM = [CH.index("sh_flex"), CH.index("elbow"), CH.index("sh_abd")]     # columns of _u_now, order of HA_CH4[1:]


def ha_log(ch):
    return ("score", *(f"score_{c}" for c in ch), *(f"absz_{c}" for c in ch), *(f"abszshape_{c}" for c in ch))


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_headarm.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteering"
    upper_curve_file: str = ""                    # a relative path starts at the protomotions package
    upper_curve_sha256: str = ""
    upper_curve_linear_mix: float = 0.5
    upper_curve_span: float = 16.0


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteering(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteering):
    """knee, force, thorax and effort curve steering + ht_upper_curve."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._load_upper_curve(self._tar_speed.device)

    def _load_upper_curve(self, dev):
        import protomotions

        path = Path(self.config.upper_curve_file)
        raw = (path if path.is_absolute() else Path(protomotions.__file__).resolve().parent / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.config.upper_curve_sha256:
            raise RuntimeError(f"head and arm curves {self.config.upper_curve_file}: SHA differs from the recipe's")
        d = json.loads(raw)
        t = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev)
        m, shape, sd, sdm = t("mean"), t("shape"), t("sd_shape"), t("sd_mean")
        n, ch = len(d["speed"]), tuple(d["channels"])
        nc = len(ch)
        # signs: the arm is back at the landing of its own leg and forward half a stride later; the elbow is bent, more when the arm is forward
        ok = d["name"] == "headarm_curves" and ch in (HA_CH, HA_CH4) and shape.shape == (n, nc, 101) == sd.shape and m.shape == (n, nc) == sdm.shape
        if not (ok and (shape[:, 1, 0] < -5).all() and (shape[:, 1, 50] > 5).all() and (m[:, 2] > 15).all() and (shape[:, 2, 50] > shape[:, 2, 0]).all()
                and (nc == 3 or bool(((m[:, 3] > 3) & (m[:, 3] < 20)).all()))                       # + = away from the trunk
                and (sd > 0).all() and (sdm > 0).all() and (m[:, 0] == 0).all() and shape[..., :100].mean(-1).abs().max() < 1e-3):
            raise RuntimeError(f"head and arm curves {self.config.upper_curve_file}: layout or sign")
        self._ha_T = {"speed": t("speed"), "mean": m, "shape": shape, "sd": sd, "sd_mean": sdm}
        self._ha_ch, self._ha_arm = ch, HA_ARM[:nc - 1]
        e = len(self._tar_speed)
        self._ha_now, self._ha_sum, self._ha_mean = (torch.zeros(e, 2, nc, device=dev) for _ in range(3))
        self._ha_n = torch.zeros(e, 2, device=dev)
        self._ha_ok = torch.zeros(e, 2, dtype=torch.bool, device=dev)
        self._ha_acc = torch.zeros(1 + len(ha_log(ch)), device=dev, dtype=torch.float64)
        self._ha_last = None

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) and hasattr(self, "_ha_ok"):
            for x in (self._ha_now, self._ha_sum, self._ha_mean, self._ha_n):
                x[env_ids] = 0.0
            self._ha_ok[env_ids] = False

    def head_yaw(self):
        """head rotation in the frame of the commanded direction, deg, + = to the left, [N]"""
        st = self.env.simulator.get_robot_state()
        heading = torch.atan2(self._tar_dir[:, 1], self._tar_dir[:, 0])
        return yxz_deg(rot_z(-heading) @ quat_to_mat(st.rigid_body_rot[:, self._u_body[2]]))[:, 2]

    def update_gait(self):
        """keeps the three angles now and each leg's mean of them over its last whole stride (landing to landing)"""
        before = self._leg_strides.clone()
        super().update_gait()
        self._upper_curve_accumulate(self._leg_strides > before, before >= 1, self.head_yaw())

    def _upper_curve_accumulate(self, landed, had_one, yaw):
        self._ha_now[:] = torch.cat([(yaw[:, None] * self._tx_side)[..., None], self._u_now[..., self._ha_arm]], -1)
        whole = landed & had_one
        self._ha_mean[:] = torch.where(whole[..., None], self._ha_sum / self._ha_n.clamp_min(1.0)[..., None], self._ha_mean)
        self._ha_ok |= whole
        self._ha_sum[:] = torch.where(landed[..., None], 0.0, self._ha_sum) + self._ha_now
        self._ha_n[:] = torch.where(landed, 0.0, self._ha_n) + 1.0

    def _upper_curve_speed(self):
        v, sp = self._tar_speed, self._ha_T["speed"]
        u = v.clamp(float(sp[0]), float(sp[-1]))
        i = (torch.bucketize(u, sp, right=True) - 1).clamp(0, len(sp) - 2)
        k = (1 + self.config.ratio_tolerance_gain * (self.target_ratio() - 1).abs()) * torch.where(v < VC_LOW, LOW_SPEED_TOL, 1.0)
        return i, (u - sp[i]) / (sp[i + 1] - sp[i]), k

    def upper_curve_z(self):
        """(z_abs, z_shape), [N, 2, 3 or 4] each."""
        T, (p, _), (i, a, k) = self._ha_T, self.knee_curve_index(), self._upper_curve_speed()
        at = lambda x: torch.lerp(T[x][i[:, None], :, p], T[x][i[:, None] + 1, :, p], a[:, None, None])         # [N, 2, 3]
        con = lambda x: torch.lerp(T[x][i], T[x][i + 1], a[:, None])[:, None]                                  # [N, 1, 3]
        shape, sd, k = at("shape"), at("sd"), k[:, None, None]
        return (self._ha_now - con("mean") - shape) / ((sd ** 2 + con("sd_mean") ** 2).sqrt() * k), (self._ha_now - self._ha_mean - shape) / (sd * k)

    def compute_scores(self):
        s = super().compute_scores()
        c = self.config
        za, zs = self.upper_curve_z()
        sc = 0.5 * (upper_score(za, c.upper_curve_linear_mix, c.upper_curve_span) + upper_score(zs, c.upper_curve_linear_mix, c.upper_curve_span))
        leg = sc.mean(-1)
        i, a, _ = self._upper_curve_speed()
        stand = upper_score(self._ha_now[:, 0, 0] / torch.lerp(self._ha_T["sd_mean"][i, 0], self._ha_T["sd_mean"][i + 1, 0], a), c.upper_curve_linear_mix, c.upper_curve_span)
        s["upper_curve"] = self.gate(leg, self._valid & self._ha_ok, stand)
        self._ha_last = torch.cat([leg[..., None], sc, za.abs(), zs.abs()], -1)
        return s

    def step(self):
        super().step()
        if self._ha_last is None:
            return
        walk = (self._tar_speed >= self.config.cadence_min_speed) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        ok = (walk[:, None] & self._valid & self._ha_ok).double()                               # [N, 2] legs
        x = torch.nan_to_num(self._ha_last.double(), nan=0.0, posinf=0.0, neginf=0.0)
        self._ha_acc[0] += ok.sum()
        self._ha_acc[1:] += (x * ok[..., None]).sum((0, 1))

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._ha_acc.tolist()
        self._ha_acc.zero_()
        if a[0] < 1:
            print(f"[v50_uppercurve] epoch {epoch} no steady walking samples", flush=True)
            return
        out = {k: a[1 + i] / a[0] for i, k in enumerate(ha_log(self._ha_ch))}
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/uppercurve_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        print(f"[v50_uppercurve] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f} | "
              + ", ".join(f"{c} {out[f'score_{c}']:.3f} |z| {out[f'absz_{c}']:.2f} (about its stride mean {out[f'abszshape_{c}']:.2f})" for c in self._ha_ch), flush=True)
