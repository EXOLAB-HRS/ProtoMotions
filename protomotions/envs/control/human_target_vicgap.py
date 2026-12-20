"""Gap terms on the v5.4 VIC teacher (candidate, 2026-12-20, no version name; human-plant-v2 output/261220/e10_teacher_v54_gap_runs).

Three steering classes for continuations of run A + B (ft-v54teacher-to-posesym-vic-r1-s3202, HumanTargetSymVicSteering):

  HumanTargetUpperVicSteering         VU  = A + B + upper_targets (human_target_upper.HumanTargetUpperSteering, unchanged)
  HumanTargetFrontalVicSteering       VF  = A + B + frontal_targets (this file, HumanTargetFrontalSteering)
  HumanTargetUpperFrontalVicSteering  VUF = A + B + both

MRO (VUF): UpperFrontalVic -> Upper -> Frontal -> Sym -> HumanTargetVic -> HumanTarget -> Vic -> CadenceGaitPercent; every
method of Upper / Frontal calls super(), so each class adds its own score on top of the A + B steering.

Why frontal_targets (e10 README, diagnosis): no reward reads hip internal rotation (Hip_z) except the left-right symmetry table,
the hip adduction and pelvis obliquity / rotation enter human_angles only through the SHAPE part (z^2 averaged over 7 channels,
kernel only, no offsets for adduction / obliquity / rotation), and the vertical ground force is one of 5 kernel channels per step
(the first peak, 5-6 SD above people on A + B / A, sits where K(z) has slope ~0.02 per SD and lasts ~5 % of the stride). The
validator rows are per-stride features, so this score uses the same per-stride features, defined exactly as gait_val_v1 /
additions_261220 define them (curves of the last whole stride of that leg, landing to landing (40 N), resampled to 101 points,
zero-phase periodic low-pass |H| = 1 / (1 + (f / 10 Hz)^4) with the linear drift kept (features.lowpass_periodic)):

  pelvis_obliquity_rom, pelvis_rotation_rom   max - min of the ipsi pelvis obliquity / rotation (HumanTargetSteering signals 5, 6;
                                              rotation relative to the commanded heading, the validator uses the stride travel)
  hip_adduction_rom, hip_adduction_mean       Hip_x x (+1 R, -1 L) (signal 3), range and mean over 0-99 %
  hip_rotation_mean                           Hip_z x (+1 R, -1 L) mean over 0-99 % (internal +; convention_x.ik50_sign)
  grf_vertical_peak1                          max of the vertical foot force (BW, control-step mean) over 0 .. stance_idx // 2,
                                              stance_idx = round(clip(stance %, 10, 95)) (features._peak1)

  z_f = (x_f - mu_f(v)) / (sd_f(v) k),   s_f = (1 - m) K(z_f) + m clamp(1 - |z_f| / span, 0, 1)   (upper_score, m = 0.5, span 16)
  leg score = mean_f s_f,  ht_frontal = gate(leg scores, valid & stride features present)  (HumanTargetSteering.gate)

mu, sd = between-person mean and SD of the person means of the e10 design people (18-64 y, overground) at 0.8 / 1.0 / 1.4 m/s
(e10 scripts/build_frontal_targets.py), linear in the commanded speed, clamped at the ends; k = 1 + 2 |rho* - 1| (cadence widening
of the other terms) x 1.5 below 0.65 m/s (LOW_SPEED_TOL; no band there). span 16 keeps every A / A + B value on the linear part
(largest parent |z| 10.6, GRF first peak of A).
"""
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np
import torch
from torch import Tensor

from protomotions.envs.control.human_target_steering import LOW_SPEED_TOL
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering, HumanTargetSymSteeringConfig
from protomotions.envs.control.human_target_upper import (HumanTargetUpperSteering, HumanTargetUpperSteeringConfig,
                                                          upper_score)
from protomotions.envs.control.human_target_vic import HumanTargetVicSteering, HumanTargetVicSteeringConfig

FRONTAL_FEATS = ("pelvis_obliquity_rom", "pelvis_rotation_rom", "hip_adduction_rom", "hip_adduction_mean", "hip_rotation_mean",
                 "grf_vertical_peak1")
FR_CH = ("pelvis_obl", "pelvis_rot", "hip_add", "hip_rot", "fz")       # per-step channels per side
FR_RING = 100                         # control steps kept (3.3 s at 30 Hz; max_stride_s 3.0 s = 90 steps)
FR_LOW = 0.65                         # m/s, below the 0.8 m/s band (0.8 - 0.15)


def lowpass_periodic(x: Tensor, T_s: Tensor, fc: float = 10.0) -> Tensor:
    """gait_val features.lowpass_periodic batched: x [..., 101] one stride (x[100] = next landing), T_s [...] stride time (s)."""
    n = x.shape[-1] - 1
    r = torch.arange(n + 1, device=x.device, dtype=x.dtype) / n
    d = (x[..., -1] - x[..., 0])[..., None]
    y = (x - d * r)[..., :-1]
    f = torch.arange(n // 2 + 1, device=x.device, dtype=x.dtype) / T_s[..., None]
    g = 1.0 / (1.0 + (f / fc) ** 4)
    Y = torch.fft.irfft(torch.fft.rfft(y, dim=-1) * g, n=n, dim=-1)
    return torch.cat([Y, Y[..., :1]], -1) + d * r


def stride_features(curves: Tensor, stance_pct: Tensor) -> Tensor:
    """[..., 101, 5] low-passed curves (FR_CH order) + stance % [...] -> [..., 6] features (FRONTAL_FEATS order)."""
    rom = lambda y: y.amax(-1) - y.amin(-1)
    c = curves.movedim(-1, -2)                                                       # [..., 5, 101]
    st = torch.round(stance_pct.clamp(10.0, 95.0)).long() // 2                       # last index of the first half of stance
    idx = torch.arange(101, device=curves.device)
    fz = c[..., 4, :].masked_fill(idx > st[..., None], -1e6).amax(-1)
    return torch.stack([rom(c[..., 0, :]), rom(c[..., 1, :]), rom(c[..., 2, :]), c[..., 2, :100].mean(-1), c[..., 3, :100].mean(-1), fz], -1)


@dataclass
class HumanTargetFrontalSteeringConfig(HumanTargetSymSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_vicgap.HumanTargetFrontalSteering"
    frontal_targets_file: str = ""
    frontal_targets_sha256: str = ""
    frontal_linear_mix: float = 0.5
    frontal_span: float = 16.0
    frontal_lowpass_hz: float = 10.0


class HumanTargetFrontalSteering(HumanTargetSymSteering):
    def __init__(self, config, env):
        super().__init__(config, env)
        c = config
        raw = open(c.frontal_targets_file, "rb").read()
        if hashlib.sha256(raw).hexdigest() != c.frontal_targets_sha256:
            raise RuntimeError(f"frontal targets {c.frontal_targets_file}: SHA differs from the recipe's")
        d = np.load(c.frontal_targets_file)
        if tuple(str(x) for x in d["feat_names"]) != FRONTAL_FEATS:
            raise RuntimeError(f"frontal targets: feature order {d['feat_names']} != {FRONTAL_FEATS}")
        n, dev = len(self._tar_speed), self._tar_speed.device
        T = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev)
        self._F = {k: T(k) for k in ("speed", "feat_mean", "feat_sd")}
        self._f_sources = json.loads(str(d["sources_json"]))
        names = list(env.robot_config.kinematic_info.dof_names)
        self._f_hipz = torch.tensor([names.index(f"{s}_Hip_z") for s in "LR"], device=dev)
        self._f_ring = torch.zeros(n, FR_RING, 2, len(FR_CH), device=dev)
        self._f_i = -1
        self._f_feat = torch.zeros(n, 2, len(FRONTAL_FEATS), device=dev)
        self._f_ok = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._f_acc = torch.zeros(1 + 2 * len(FRONTAL_FEATS), device=dev, dtype=torch.float64)

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) and hasattr(self, "_f_ring"):
            self._f_ring[env_ids] = 0.0
            self._f_feat[env_ids] = 0.0
            self._f_ok[env_ids] = False

    def _frontal_now(self) -> Tensor:
        """[N, 2, 5] channels of this control step (after HumanTargetSteering.update_gait set _sig and _frc)."""
        q = torch.rad2deg(self.env.simulator.get_robot_state().dof_pos[:, self._f_hipz])               # [N, 2] raw Hip_z
        hip_rot = q * torch.tensor([-1.0, 1.0], device=q.device)
        s = self._sig
        return torch.stack([s[..., 5], s[..., 6], s[..., 3], hip_rot, self._frc[..., 2]], -1)

    def _stride_curves(self, T_steps: Tensor) -> Tensor:
        """[N, 2, 101, 5] last stride of each leg (T_steps [N, 2] control steps, landing to landing), resampled linearly."""
        p = torch.arange(101, device=T_steps.device, dtype=torch.float32) / 100.0
        age = T_steps[..., None] * (1.0 - p)                                                          # [N, 2, 101], 0 = now
        a0 = age.floor().clamp(0, FR_RING - 1)
        a1 = (a0 + 1).clamp(max=FR_RING - 1)
        w = (age - a0)[..., None]
        i0 = torch.remainder(self._f_i - a0.long(), FR_RING)
        i1 = torch.remainder(self._f_i - a1.long(), FR_RING)
        N = T_steps.shape[0]
        ar = torch.arange(N, device=T_steps.device)[:, None, None]
        side = torch.arange(2, device=T_steps.device)[None, :, None]
        x0, x1 = self._f_ring[ar, i0, side], self._f_ring[ar, i1, side]                               # [N, 2, 101, 5]
        return x0 + w * (x1 - x0)

    def update_gait(self):
        before = self._leg_strides.clone()
        super().update_gait()
        landed = self._leg_strides > before
        whole = landed & (before >= 1) & (self._leg_stride <= FR_RING - 1)
        self._f_i = (self._f_i + 1) % FR_RING
        self._f_ring[:, self._f_i] = self._frontal_now()
        if bool(whole.any()):
            Tst = self._leg_stride.float()
            cur = self._stride_curves(Tst)
            lp = lowpass_periodic(cur.movedim(-1, -2), (Tst * self.env.dt)[..., None].expand(-1, -1, len(FR_CH)),
                                  self.config.frontal_lowpass_hz).movedim(-2, -1)
            f = stride_features(lp, self._stance_pct)
            self._f_feat[:] = torch.where(whole[..., None], f, self._f_feat)
            self._f_ok |= whole

    def _frontal_targets(self):
        F, c = self._F, self.config
        v = self._tar_speed
        sp = F["speed"]
        x = v.clamp(float(sp[0]), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = ((x - sp[i]) / (sp[i + 1] - sp[i]))[:, None]
        mu = torch.lerp(F["feat_mean"][i], F["feat_mean"][i + 1], a)
        sd = torch.lerp(F["feat_sd"][i], F["feat_sd"][i + 1], a)
        k = (1 + c.ratio_tolerance_gain * (self.target_ratio() - 1).abs()) * torch.where(v < FR_LOW, LOW_SPEED_TOL, 1.0)
        return mu, sd * k[:, None]

    def frontal_leg_scores(self):
        """[N, 2] score of each leg's last stride and the z values [N, 2, F]."""
        c = self.config
        mu, tol = self._frontal_targets()
        z = (self._f_feat - mu[:, None]) / tol[:, None]
        return upper_score(z, c.frontal_linear_mix, c.frontal_span).mean(-1), z

    def compute_scores(self):
        s = super().compute_scores()
        leg, z = self.frontal_leg_scores()
        self._f_z = z
        s["frontal"] = self.gate(leg, self._valid & self._f_ok)
        return s

    def step(self):
        super().step()
        walk = self._tar_speed >= self.config.cadence_min_speed
        ok = (walk & self._f_ok.all(-1) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)).double()
        self._f_acc[0] += ok.sum()
        x = (self._f_feat.double() * ok[:, None, None]).sum(0)
        self._f_acc[1:] += x.flatten()

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._f_acc.tolist()
        self._f_acc.zero_()
        n, F = a[0], len(FRONTAL_FEATS)
        if n < 1:
            print(f"[v50_frontal] epoch {epoch} no steady walking samples", flush=True)
            return
        out = {f"frontal_{k}_{s}": a[1 + si * F + j] / n for si, s in enumerate("LR") for j, k in enumerate(FRONTAL_FEATS)}
        dev = self._tar_speed.device
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/{k}"] = torch.tensor(v, device=dev)
        print(f"[v50_frontal] epoch {epoch} (deg, BW; L/R stride) " + " ".join(
            f"{k} {out[f'frontal_{k}_L']:.2f}/{out[f'frontal_{k}_R']:.2f}" for k in FRONTAL_FEATS), flush=True)


# ---------------------------------------------------------------------------------------------------- VIC combinations
@dataclass
class HumanTargetUpperVicSteeringConfig(HumanTargetUpperSteeringConfig, HumanTargetVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_vicgap.HumanTargetUpperVicSteering"


@dataclass
class HumanTargetFrontalVicSteeringConfig(HumanTargetFrontalSteeringConfig, HumanTargetVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_vicgap.HumanTargetFrontalVicSteering"


@dataclass
class HumanTargetUpperFrontalVicSteeringConfig(HumanTargetUpperSteeringConfig, HumanTargetFrontalSteeringConfig,
                                               HumanTargetVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_vicgap.HumanTargetUpperFrontalVicSteering"


class HumanTargetUpperVicSteering(HumanTargetUpperSteering, HumanTargetVicSteering):
    pass


class HumanTargetFrontalVicSteering(HumanTargetFrontalSteering, HumanTargetVicSteering):
    pass


class HumanTargetUpperFrontalVicSteering(HumanTargetUpperSteering, HumanTargetFrontalSteering, HumanTargetVicSteering):
    pass
