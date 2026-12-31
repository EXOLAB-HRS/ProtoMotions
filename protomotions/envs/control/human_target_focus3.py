"""Focus3 terms (candidate, 2026-12-22, no version name; human-plant-v2 output/261223/e01_teacher_v54_gv2t_focus3, recipes
gv2t_focus3_r1 / gv2t_focus3_ampbal_r1). New file: no existing class is changed.

Why (gait_val_v2 rows still out in the focus2 chain-AMP no-arm run, epoch 850, 1.0 m/s; people in brackets): propulsion peak 0.051 BW
(0.179), ankle A2 1.24 W/kg (2.78), stance 65.4 % (60.4), knee swing peak 41 deg (60), hip quasi-stiffness 0.302 (0.145), thorax
rotation range in the lab 15.5 deg (7.6), elbow flexion mean 13 deg (30), shoulder abduction range 12-17 deg (6.3), thorax obliquity
curve R2 0.007 (right range, wrong timing). No reward reads the lab-frame thorax rotation, the swing knee peak, the quasi-stiffness, the
abduction range or the frontal curves; the first group sits in a 10-feature term (0.007 per SD). Four scores, each a leg mean of

  s = (1 - m) K(z) + m clamp(1 - |z| / span, 0, 1)                (upper_score, m 0.5, span 8), gated by HumanTargetSteering.gate:

  ht_pushoff_focus    grf_ap_propulsion_peak, ankle_power_A2, knee_power_K4, stance_pct: z of ht_sagittal (self._sg_z);   valid & _sg_ok
  ht_upper3_focus     thorax_rotation_rom (ln), elbow_flexion_mean, arm_contra_hip_lag                                    valid & _f3_ok
  ht_impedance_focus  hip_qs_extension, knee_qs_weight_acceptance, knee_swing_peak                                        valid & _f3_ok
  ht_frontal_shape    shoulder_abduction(pct) and thorax_obliquity(pct), stride mean removed, now; shoulder_abduction_rom (ln)  valid & _f3_ok

New stride features = gait_val_v2 (gait_val/features.py, upper.py) on the last whole stride of the leg, landing to landing (40 N
crossing times and force / state time axes of human_target_sagittal), 101 points, 10 Hz periodic low-pass:
  thorax_rotation_rom   range of the thorax yaw (y-x-z angles of the Chest body in the frame of the commanded direction; the validator
                        uses the direction travelled in the stride: same range on a straight walk)
  elbow_flexion_mean    mean of -Elbow_y over 0-99 %
  arm_contra_hip_lag    first-harmonic lag (% stride) of the ipsi shoulder flexion RELATIVE TO THE CHEST behind the contralateral hip.
                        NOT the arm_leg_lag feature of ht_upper: that one is HumanTargetSteering._arm_lag, the raw Shoulder_y angle
                        without the clavicle / scapula DOFs, which on the parent run differs from the validator row by 3 (L) and 9.5 (R) %
                        of the stride although its target table was built with the validator's definition
  hip_qs_extension      quasi_stiffness of (hip, mom_hip) from argmax hip 0-20 % to 20 + argmin hip 20-70 %
  knee_qs_weight_acceptance   quasi_stiffness of (knee, mom_knee) from 0 to argmax knee 0-30 %
                        k = -slope of the least-squares line moment (N m/kg) against angle (rad). The validator judges k / (g l); the
                        target file holds the people's k / (g l) x g l of the simulated body, so z is the same in N m/kg/rad
  knee_swing_peak       max knee 50-100 %
  shoulder_abduction_rom   range of the ipsi shoulder abduction (relative to the chest)
A quasi-stiffness window shorter than 5 points or without angle change is undefined: the validator leaves the stride out (NaN). A reward
cannot leave it out without paying for it, so z = F3_Z_CAP there (score 0; on the parent run 80 % of the knee windows are undefined: the
knee never flexes in loading). |z| is limited to F3_Z_CAP everywhere (score there 0.001).

frontal_shape: error now = (value - mean of the last stride's curve - human mean curve(pct)) / human between-person SD(pct). thorax
obliquity is ipsi side up (+): l x the second y-x-z angle, l = +1 on the left leg, -1 on the right (upper.angles_deg). pct is the
validator's time axis: the state read now is one control step later than the force sample of the same step (human_target_sagittal
"timing"), so pct = (steps since the landing step + 1 + (landing step - crossing time)) / stride; ht_upper's shape term adds 0.5 step
and ignores the crossing time, i.e. reads the table up to 1 step (about 3 % of the stride) earlier.

Targets: scripts/build_focus3_targets.py (people exposed in the validator's default declaration only), linear in the commanded speed
over 0.8 / 1.0 / 1.4 m/s; tolerance x (1 + ratio_tolerance_gain |rho* - 1|) and x LOW_SPEED_TOL below 0.65 m/s (sagittal features) /
0.85 m/s (upper features and curves, VC has no 0.8 m/s band), as the parent terms. SD floors are in the target file.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import os

import numpy as np
import torch
from torch import Tensor

from protomotions.envs.control.human_target_focus import (HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering,
                                                          HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig)
from protomotions.envs.control.human_target_sagittal import SAG_FEATS, SG_LOW, SG_RING, ring_sample
from protomotions.envs.control.human_target_steering import LOW_SPEED_TOL
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering, HumanTargetSymSteeringConfig
from protomotions.envs.control.human_target_upper import CH, VC_LOW, quat_to_mat, rot_z, upper_score, yxz_deg
from protomotions.envs.control.human_target_vicgap import lowpass_periodic

# stride features, column order of the target file (checked at load)
F3_FEATS = ("thorax_rotation_rom", "elbow_flexion_mean", "arm_contra_hip_lag", "hip_qs_extension", "knee_qs_weight_acceptance",
            "knee_swing_peak", "shoulder_abduction_rom")
F3_KIND = ("log", "lin", "lin", "lin", "lin", "lin", "log")
F3_GROUP = ("upper", "upper", "upper", "sagittal", "sagittal", "sagittal", "upper")
F3_SHAPES = ("shoulder_abduction", "thorax_obliquity")
# term -> (z source, features)
FOCUS3 = {"pushoff_focus": ("sagittal", ("grf_ap_propulsion_peak", "ankle_power_A2", "knee_power_K4", "stance_pct")),
          "upper3_focus": ("own", ("thorax_rotation_rom", "elbow_flexion_mean", "arm_contra_hip_lag")),
          "impedance_focus": ("own", ("hip_qs_extension", "knee_qs_weight_acceptance", "knee_swing_peak")),
          "frontal_shape": ("own", ("shoulder_abduction_rom",))}                  # + the two instantaneous curve errors
FOCUS3_IDX = {k: tuple((SAG_FEATS if src == "sagittal" else F3_FEATS).index(f) for f in feats) for k, (src, feats) in FOCUS3.items()}
F3_CH = ("thorax_rotation", "thorax_obliquity_ipsi", "shoulder_abduction", "elbow_flexion", "shoulder_flexion")   # ring channels, deg
F3_Z_CAP = 30.0
F3_MIN_POINTS = 5                                   # gait_val.features.quasi_stiffness: fewer samples -> undefined


def quasi_stiffness_torch(angle_deg: Tensor, moment: Tensor, i0: Tensor, i1: Tensor) -> Tensor:
    """gait_val.features.quasi_stiffness (k only): -slope of moment against angle (rad) by least squares over samples i0..i1 of
    [..., 101] curves; NaN when the window has fewer than 5 samples or no angle change."""
    idx = torch.arange(angle_deg.shape[-1], device=angle_deg.device)
    w = ((idx >= i0[..., None]) & (idx <= i1[..., None])).to(angle_deg.dtype)
    a, n = torch.deg2rad(angle_deg), w.sum(-1)
    nn = n.clamp_min(1.0)[..., None]
    da = (a - (a * w).sum(-1, keepdim=True) / nn) * w
    dm = (moment - (moment * w).sum(-1, keepdim=True) / nn) * w
    saa = (da * da).sum(-1)
    k = -(da * dm).sum(-1) / saa.clamp_min(1e-20)
    return torch.where((n >= F3_MIN_POINTS) & (saa > 1e-12), k, torch.full_like(k, float("nan")))


def phase_lag_pct_torch(arm: Tensor, contra_hip: Tensor) -> Tensor:
    """gait_val.upper.phase_lag_pct: lag of arm behind contra_hip, % of the stride, first harmonic of points 0-99 (+ = arm later)."""
    t = torch.arange(100, device=arm.device, dtype=arm.dtype) * (2 * math.pi / 100)
    c, s = torch.cos(t), -torch.sin(t)
    re = lambda y: ((y[..., :100] - y[..., :100].mean(-1, keepdim=True)) * c).sum(-1)
    im = lambda y: ((y[..., :100] - y[..., :100].mean(-1, keepdim=True)) * s).sum(-1)
    ar, ai, hr, hi = re(arm), im(arm), re(contra_hip), im(contra_hip)
    return torch.rad2deg(torch.atan2(hi * ar - hr * ai, hr * ar + hi * ai)) / 3.6           # angle(F_hip / F_arm)


def focus3_features(kin: Tensor, mom: Tensor, up: Tensor, contra_hip: Tensor) -> Tensor:
    """Low-passed 101-point curves -> [..., 7] in F3_FEATS order (ranges in deg, not ln).
    kin [..., 3, 101] hip / knee / ankle (deg), mom [..., 3, 101] (N m/kg), up [..., 5, 101] in F3_CH order, contra_hip [..., 101]."""
    hip, knee = kin[..., 0, :], kin[..., 1, :]
    rng = lambda y: y.amax(-1) - y.amin(-1)
    rot, _, abd, elbow, flex = up.unbind(-2)
    k_hip = quasi_stiffness_torch(hip, mom[..., 0, :], hip[..., :21].argmax(-1), 20 + hip[..., 20:71].argmin(-1))
    k_knee = quasi_stiffness_torch(knee, mom[..., 1, :], torch.zeros_like(knee[..., 0], dtype=torch.long), knee[..., :31].argmax(-1))
    return torch.stack([rng(rot), elbow[..., :100].mean(-1), phase_lag_pct_torch(flex, contra_hip), k_hip, k_knee,
                        knee[..., 50:101].amax(-1), rng(abd)], -1)


CHEST_PATH_ENV, CHEST_PATH_SAMPLES, CHEST_TURN_COS = "HC_CHEST_PATH", 33, math.cos(math.radians(8.0))


def chest_path(xy: Tensor, direction: Tensor):
    """xy [N, 2, P, 2]: chest positions (m) at equally spaced times over the last stride of each leg, newest first (the last sample = one stride
    ago); direction [N, 2]: unit walking direction. Sideways path (+ = left, mm) without the straight-line drift over that stride:
    -> (value now against the stride's mean [N, 2], range over the stride [N, 2])."""
    y = 1000.0 * (xy[..., 1] * direction[:, None, None, 0] - xy[..., 0] * direction[:, None, None, 1])
    a = torch.linspace(0.0, 1.0, y.shape[-1], device=y.device, dtype=y.dtype)
    y = y - y[..., :1]
    y = y - a * y[..., -1:]
    return -y[..., :-1].mean(-1), y.amax(-1) - y.amin(-1)


@dataclass
class HumanTargetFocus3SteeringConfig(HumanTargetSymSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_focus3.HumanTargetFocus3Steering"
    focus3_targets_file: str = ""
    focus3_targets_sha256: str = ""
    focus3_linear_mix: float = 0.5
    focus3_span: float = 8.0


class HumanTargetFocus3Steering(HumanTargetSymSteering):
    """Mixin: needs HumanTargetUpperSteering and HumanTargetSagittalSteering later in the MRO (rings _sg_kin / _sg_frc and landing
    times _sg_tc, channels _u_now, z _sg_z)."""

    def __init__(self, config, env):
        super().__init__(config, env)
        c = config
        raw = open(c.focus3_targets_file, "rb").read()
        if hashlib.sha256(raw).hexdigest() != c.focus3_targets_sha256:
            raise RuntimeError(f"focus3 targets {c.focus3_targets_file}: SHA differs from the recipe's")
        d = np.load(c.focus3_targets_file)
        names = lambda k: tuple(str(x) for x in d[k])
        if (names("feat_names"), names("feat_kind"), names("feat_group"), names("shape_names")) != (F3_FEATS, F3_KIND, F3_GROUP, F3_SHAPES):
            raise RuntimeError(f"focus3 targets: layout {d['feat_names']} {d['feat_kind']} {d['feat_group']} {d['shape_names']}")
        n, dev = len(self._tar_speed), self._tar_speed.device
        self._f3_T = {k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev) for k in ("speed", "feat_mean", "feat_sd", "shape_mean", "shape_sd")}
        self._f3_sources = json.loads(str(d["sources_json"]))
        self._f3_is_log = torch.tensor([k == "log" for k in F3_KIND], device=dev)
        self._f3_is_upper = torch.tensor([g == "upper" for g in F3_GROUP], device=dev)
        self._f3_side = torch.tensor([1.0, -1.0], device=dev)                       # ipsi sign of the thorax obliquity: L +1, R -1
        self._f3_ring = torch.zeros(n, SG_RING, 2, len(F3_CH), device=dev)          # same head index as _sg_kin
        self._f3_feat = torch.zeros(n, 2, len(F3_FEATS), device=dev)                # scored form (ln for ranges)
        self._f3_mean = torch.zeros(n, 2, len(F3_SHAPES), device=dev)               # last stride's curve means (deg)
        self._f3_ok = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._f3_n_z = sum(len(f) for _, f in FOCUS3.values()) + len(F3_SHAPES)
        self._f3_acc = torch.zeros(1 + len(FOCUS3) + self._f3_n_z + 4 * len(F3_FEATS), device=dev, dtype=torch.float64)
        self._f3_last = None
        self._cp = None                                                              # 2027-01-01: sideways path of the chest, off when HC_CHEST_PATH is unset
        v = os.environ.get(CHEST_PATH_ENV, "").strip()
        if v:                                                                        # HC_CHEST_PATH = <targets json>:<weight>
            path, w = v.rsplit(":", 1)
            raw = open(path, "rb").read()
            j = json.loads(raw)
            t = lambda k: torch.tensor(j[k], dtype=torch.float32, device=dev)
            self._cp = dict(w=float(w), speed=t("speed"), curve=t("curve_mm"), sd=t("sd_mm"), rng=t("range_mm"), rng_sd=t("range_sd_mm"))
            if self._cp["curve"].shape != (len(j["speed"]), 101) or not 0.0 < float(w) <= 10.0:
                raise ValueError(f"{CHEST_PATH_ENV}={v}: targets {tuple(self._cp['curve'].shape)}, weight {w}")
            self._cp_ring = torch.zeros(n, SG_RING, 2, 4, device=dev)                # chest x, y and commanded direction; same head index as _sg_kin
            self._cp_acc = torch.zeros(6, device=dev, dtype=torch.float64)
            print(f"[chest_path] frontal_shape + {float(w):g} x chest path score, targets {hashlib.sha256(raw).hexdigest()[:16]} range {j['range_mm']} mm at {j['speed']} m/s", flush=True)

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) and hasattr(self, "_f3_ring"):
            self._f3_ring[env_ids] = 0.0
            self._f3_feat[env_ids] = 0.0
            self._f3_mean[env_ids] = 0.0
            self._f3_ok[env_ids] = False
            if self._cp is not None:
                self._cp_ring[env_ids] = 0.0

    def _focus3_now(self) -> Tensor:
        """[N, 2, 5] F3_CH channels of this control step (after HumanTargetUpperSteering.update_gait set _u_now)."""
        x = self._u_now
        chest = quat_to_mat(self.env.simulator.get_robot_state().rigid_body_rot[:, self._u_body[1]])
        heading = torch.atan2(self._tar_dir[:, 1], self._tar_dir[:, 0])
        rot = yxz_deg(rot_z(-heading) @ chest)[:, 2:3].expand(-1, 2)
        col = lambda k: x[..., CH.index(k)]
        return torch.stack([rot, col("thorax_obl") * self._f3_side, col("sh_abd"), col("elbow"), col("sh_flex")], -1)

    def update_gait(self):
        before, tc_prev = self._leg_strides.clone(), self._sg_tc.clone()
        super().update_gait()
        landed = self._leg_strides > before
        h = self._sg_head
        self._f3_ring[:, h] = self._focus3_now()
        if self._cp is not None:
            xy = self.env.simulator.get_robot_state().rigid_body_pos[:, self._u_body[1], :2]
            self._cp_ring[:, h] = torch.cat([xy, self._tar_dir[:, :2]], -1)[:, None].expand(-1, 2, -1)
        now = self.env.progress_buf.float()[:, None].expand(-1, 2)
        whole = landed & (before >= 1) & (now - tc_prev <= SG_RING - 3)              # the strides human_target_sagittal scores
        if not bool(whole.any()):
            return
        age_a, age_b = (now - tc_prev).clamp(0, SG_RING - 3), (now - self._sg_tc).clamp(0, 1)
        p = torch.arange(101, device=now.device, dtype=torch.float32) / 100.0
        age = age_b[..., None] + (age_a - age_b)[..., None] * (1.0 - p)              # force time axis; states one step later (age + 1)
        kin = ring_sample(self._sg_kin, h, age + 1.0).movedim(-1, -2)                # [N, 2, 3, 101]
        contra = ring_sample(self._sg_kin.flip(2)[..., :1], h, age + 1.0).movedim(-1, -2)
        up = ring_sample(self._f3_ring, h, age + 1.0).movedim(-1, -2)
        mom = ring_sample(self._sg_frc[..., :3], h, age).movedim(-1, -2)
        y = torch.cat([kin, contra, up, mom], -2)
        T_s = ((age_a - age_b) * self.env.dt).clamp_min(1e-3)
        y = lowpass_periodic(y, T_s[..., None].expand(y.shape[:-1]), self.config.sagittal_lowpass_hz)
        kin, contra, up, mom = y.split((3, 1, len(F3_CH), 3), -2)
        f = focus3_features(kin, mom, up, contra[..., 0, :])
        f = torch.where(self._f3_is_log, f.clamp_min(1e-3).log(), f)
        qs = torch.tensor([k.endswith(("extension", "acceptance")) for k in F3_FEATS], device=f.device)
        good = whole & (torch.isfinite(f) | qs).all(-1)                              # an undefined quasi-stiffness stays NaN (z cap)
        self._f3_feat[:] = torch.where(good[..., None], f, self._f3_feat)
        means = torch.stack([up[..., F3_CH.index("shoulder_abduction"), :100].mean(-1), up[..., F3_CH.index("thorax_obliquity_ipsi"), :100].mean(-1)], -1)
        self._f3_mean[:] = torch.where(good[..., None], means, self._f3_mean)
        self._f3_ok |= good

    def _focus3_targets(self):
        """(mean [N, F], tolerance [N, F], curves [N, 2 shapes, 101], curve tolerance) at the commanded speed."""
        T, v = self._f3_T, self._tar_speed
        sp = T["speed"]
        x = v.clamp(float(sp[0]), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = (x - sp[i]) / (sp[i + 1] - sp[i])
        at = lambda k: torch.lerp(T[k][i], T[k][i + 1], a.view(-1, *([1] * (T[k].dim() - 1))))
        wide = 1 + self.config.ratio_tolerance_gain * (self.target_ratio() - 1).abs()
        k_sag, k_up = wide * torch.where(v < SG_LOW, LOW_SPEED_TOL, 1.0), wide * torch.where(v < VC_LOW, LOW_SPEED_TOL, 1.0)
        k = torch.where(self._f3_is_upper, k_up[:, None], k_sag[:, None])
        return at("feat_mean"), at("feat_sd") * k, at("shape_mean"), at("shape_sd") * k_up[:, None, None]

    def _focus3_pct_index(self) -> Tensor:
        """[N, 2] nearest gait percent of the state read now on the validator's time axis (see the module text)."""
        steps = self._pct * self._leg_stride.clamp_min(1.0) + 1.0 + (self._leg_onset - self._sg_tc).clamp(0.0, 1.0)
        return ((steps / self._leg_stride.clamp_min(1.0)).clamp(0, 1) * 100).round().long()

    def focus3_z(self):
        """(z of the stride features [N, 2, F], z of the two curves now [N, 2, 2]), limited to +-F3_Z_CAP."""
        mu, tol, sh, shs = self._focus3_targets()
        cap = lambda z: torch.nan_to_num(z, nan=F3_Z_CAP, posinf=F3_Z_CAP, neginf=-F3_Z_CAP).clamp(-F3_Z_CAP, F3_Z_CAP)
        z = cap((self._f3_feat - mu[:, None]) / tol[:, None])
        pk = self._focus3_pct_index()                                                # [N, 2]
        x = self._f3_ring[:, self._sg_head % SG_RING][..., [F3_CH.index("shoulder_abduction"), F3_CH.index("thorax_obliquity_ipsi")]]
        ar = torch.arange(len(pk), device=pk.device)[:, None]
        zc = (x - self._f3_mean - sh[ar, :, pk]) / shs[ar, :, pk]
        return z, cap(zc)

    def focus3_scores(self):
        """{term: [N, 2] leg scores} and {term: [N, 2, k] z} of this step."""
        c = self.config
        z, zc = self.focus3_z()
        src = {"sagittal": self._sg_z.clamp(-F3_Z_CAP, F3_Z_CAP), "own": z}
        zs = {k: src[s][..., list(FOCUS3_IDX[k])] for k, (s, _) in FOCUS3.items()}
        zs["frontal_shape"] = torch.cat([zs["frontal_shape"], zc], -1)
        return {k: upper_score(v, c.focus3_linear_mix, c.focus3_span).mean(-1) for k, v in zs.items()}, zs

    def chest_path_score(self):
        """[N, 2] leg score of the chest's sideways path: 1/2 s(path now against people's curve) + 1/2 s(range over the last stride against people's),
        s = the score of the other focus3 terms; 0 while the command turned by more than 8 deg within the stride or the stride is not recorded."""
        c, T, v = self.config, self._cp, self._tar_speed
        stride = self._leg_stride.clamp(1.0, SG_RING - 3)
        age = torch.linspace(0.0, 1.0, CHEST_PATH_SAMPLES, device=v.device)[None, None] * stride[..., None]
        x = ring_sample(self._cp_ring, self._sg_head, age)
        now, rng = chest_path(x[..., :2], self._tar_dir[:, :2])
        sp = T["speed"]
        u = v.clamp(float(sp[0]), float(sp[-1]))
        i = (torch.bucketize(u, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = (u - sp[i]) / (sp[i + 1] - sp[i])
        at = lambda k: torch.lerp(T[k][i], T[k][i + 1], a.view(-1, *([1] * (T[k].dim() - 1))))
        ar, pk = torch.arange(len(v), device=v.device)[:, None], self._focus3_pct_index()
        wide = (1 + c.ratio_tolerance_gain * (self.target_ratio() - 1).abs()) * torch.where(v < VC_LOW, LOW_SPEED_TOL, 1.0)
        zc = (now * self._f3_side - at("curve")[ar, pk]) / (at("sd")[ar, pk] * wide[:, None])
        zr = (rng - at("rng")[:, None]) / (at("rng_sd") * wide)[:, None]
        z = torch.stack([zc, zr], -1).clamp(-F3_Z_CAP, F3_Z_CAP)
        straight = (x[..., 2:] * self._tar_dir[:, None, None, :2]).sum(-1).amin(-1) >= CHEST_TURN_COS
        ok = straight & (self.env.progress_buf.float()[:, None] > stride + 1)
        return torch.where(ok, upper_score(z, c.focus3_linear_mix, c.focus3_span).mean(-1), torch.zeros_like(rng)), z, rng, ok

    def compute_scores(self):
        s = super().compute_scores()
        legs, zs = self.focus3_scores()
        if self._cp is not None:
            cp, z, rng, ok = self.chest_path_score()
            legs["frontal_shape"] = legs["frontal_shape"] + self._cp["w"] * cp
            m = (ok & self._valid & self._f3_ok).double()
            self._cp_acc += torch.stack([m.sum(), (cp * m).sum(), (z[..., 0].abs() * m).sum(), (z[..., 1].abs() * m).sum(), (rng * m).sum(), ((rng ** 2) * m).sum()])
        ok = {"sagittal": self._sg_ok, "own": self._f3_ok}
        for k, (src, _) in FOCUS3.items():
            s[k] = self.gate(legs[k], self._valid & ok[src])
        self._f3_last = ({k: s[k] for k in FOCUS3}, zs)
        return s

    def step(self):
        super().step()
        if self._f3_last is None:
            return
        walk = self._tar_speed >= self.config.cadence_min_speed
        ok = walk & self._f3_ok.all(-1) & self._sg_ok.all(-1) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        ok = ok.double()
        score, zs = self._f3_last
        cols = [score[k] for k in FOCUS3] + [z for k in FOCUS3 for z in zs[k].abs().mean(1).unbind(-1)]
        f = self._f3_feat
        fin = torch.isfinite(f)
        val = torch.where(fin, f, torch.zeros_like(f)).clamp(-200.0, 200.0)
        cols = torch.cat([torch.stack(cols, -1).double(), val.flatten(1).double(), fin.flatten(1).double()], -1)
        self._f3_acc[0] += ok.sum()
        self._f3_acc[1:] += (cols * ok[:, None]).sum(0)

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        if self._cp is not None:
            n_, sc, z1, z2, r1, r2 = self._cp_acc.tolist()
            self._cp_acc.zero_()
            if n_ > 0:
                print(f"[chest_path] epoch {epoch} score {sc / n_:.3f} |z| curve {z1 / n_:.2f} range {z2 / n_:.2f} | chest side to side {r1 / n_:.1f} mm (SD {max(r2 / n_ - (r1 / n_) ** 2, 0.0) ** 0.5:.1f}) n {int(n_)}", flush=True)
        a = self._f3_acc.tolist()
        self._f3_acc.zero_()
        n, F = a[0], len(F3_FEATS)
        if n < 1:
            print(f"[v50_focus3] epoch {epoch} no steady walking samples", flush=True)
            return
        out, parts, j = {}, [], 1 + len(FOCUS3)
        for i, (k, (_, feats)) in enumerate(FOCUS3.items()):
            out[f"focus3_{k}"] = a[1 + i] / n
            zs = []
            for f in feats + (tuple(f"{x}_curve" for x in F3_SHAPES) if k == "frontal_shape" else ()):
                out[f"focus3_absz_{f}"] = a[j] / n
                zs.append(f"{f} {a[j] / n:.2f}")
                j += 1
            parts.append(f"{k} {out[f'focus3_{k}']:.3f} (|z| " + ", ".join(zs) + ")")
        vals = []
        for i, k in enumerate(F3_FEATS):
            for si, side in enumerate("LR"):
                cnt = a[j + 2 * F + si * F + i]
                v = a[j + si * F + i] / cnt if cnt >= 1 else float("nan")
                out[f"focus3_{k}_{side}"] = math.exp(v) if F3_KIND[i] == "log" else v
            vals.append(f"{k} {out[f'focus3_{k}_L']:.2f}/{out[f'focus3_{k}_R']:.2f}")
        for k in ("hip_qs_extension", "knee_qs_weight_acceptance"):
            i = F3_FEATS.index(k)
            out[f"focus3_{k}_defined"] = (a[j + 2 * F + i] + a[j + 3 * F + i]) / (2 * n)
            vals.append(f"{k} defined {out[f'focus3_{k}_defined']:.2f}")
        dev = self._tar_speed.device
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/{k}"] = torch.tensor(v, device=dev)
        print(f"[v50_focus3] epoch {epoch} (gated score of walking samples; |z| L/R mean, cap {F3_Z_CAP:g}) " + " | ".join(parts)
              + " || L/R (deg, %, N m/kg/rad) " + " ".join(vals), flush=True)


# ---------------------------------------------------------------------------------------------------- combination (gv2t focus3)


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig(HumanTargetFocus3SteeringConfig,
                                                                    HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_focus3.HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering"


class HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering(HumanTargetFocus3Steering,
                                                              HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering):
    """focus steering (HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering) + the four focus3 scores."""
