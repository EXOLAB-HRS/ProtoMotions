"""Sagittal / kinetic per-stride human targets ht_sagittal (candidate, 2026-12-21, no version name; human-plant-v2
output/261221/e02_teacher_v54_gv2_targets). New file: nothing else in ProtoMotions is changed.

Why: the gait_val_v2 rows of the workshop-policy continuation (ws344 epoch 1071) that no reward reads per stride: knee loading peak
-4.6 deg (human 20), knee / ankle at landing, swing knee peak and push-off times, stance 67 % (60), propulsion peak 0.08 BW
(0.17), ankle push-off power A2 1.37 W/kg (2.78), knee K4 4x, hip H1 2x. human_angles / human_moments / ground_force score the
same curves only through a phase kernel averaged over channels (no slope several SD out); the validator rows are per-stride
features, so this score uses the per-stride features themselves, defined as gait_val_v2 (gait_val/features.py, sim_metrics.py,
segment.py) defines them. Same score form as ht_frontal (human_target_vicgap.py):

  z_f = (x_f - mu_f(v)) / (sd_f(v) k),   s_f = (1 - m) K(z_f) + m clamp(1 - |z_f| / span, 0, 1)   (upper_score, m 0.5, span 16)
  leg score = mean_f s_f,  ht_sagittal = gate(leg scores, valid & stride features present)  (HumanTargetSteering.gate)

mu, sd = between-person mean / SD of the gait_val_v2 reference person values of the people the validator's default exposure
declaration already lists as exposed (WBDS + VC design), at 0.8 / 1.0 / 1.4 m/s, linear in the commanded speed, clamped at the
ends (e02 scripts/build_sagittal_targets.py); k = 1 + ratio_tolerance_gain |rho* - 1|, x LOW_SPEED_TOL below 0.65 m/s.

Stride of leg l (validator rules, on the control-rate signals the validator reads from a rollout):
  landing   vertical foot force crossing 40 N, time interpolated linearly between the two control samples (segment._cross; the
            landing itself is HumanTargetSteering's rule, the validator also needs 3 unloaded samples before it)
  toe-off   last 40 N down-crossing inside the stride, interpolated (segment.last_offload); stance_pct = (toe-off - land) / T
  curves    hip / knee / ankle flexion (deg, human convention = HumanTargetSteering signals 0-2), sagittal net moments (solver
            torque, internal, N m/kg = signals 7-9), fore force (ground on foot, BW, projected on the pelvis travel direction
            between the two landings, as sim_metrics does), sampled on 101 points (linear), 10 Hz periodic low-pass with drift
  timing    the gait_val recorder stores the joint state at the START of a control step and the force / torque means over it;
            here the state is read at the END of the step, so kinematic samples are placed one control step later on the
            force time axis (age + 1) to reproduce the validator's alignment exactly
  features  knee_loading_peak max knee 0-30 %, knee_at_landing knee[0], ankle_at_landing ankle[0], knee_swing_peak_time
            50 + argmax knee 50-100, stance_pct, ankle_pushoff_time 50 + argmin ankle 50-80, grf_ap_propulsion_peak max fore
            over st // 2 .. st (st = round(clip(stance, 10, 95))), ankle_power_A2 max 40-70 %, knee_power_K4 min 75-100 %,
            hip_power_H1 max 0-20 %; power = moment x d(angle rad)/dt (np.gradient form, dt = T / 100)
Strides with no toe-off inside them are not scored (feature set kept from the last good stride, as the frontal term does).
"""
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np
import torch
from torch import Tensor

from protomotions.envs.control.human_target_steering import LOW_SPEED_TOL, N_ANG
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering, HumanTargetSymSteeringConfig
from protomotions.envs.control.human_target_upper import (HumanTargetUpperSteering, HumanTargetUpperSteeringConfig,
                                                          upper_score)
from protomotions.envs.control.human_target_vic import HumanTargetSymVicSteering, HumanTargetSymVicSteeringConfig
from protomotions.envs.control.human_target_vicgap import (HumanTargetFrontalSteering, HumanTargetFrontalSteeringConfig,
                                                           lowpass_periodic)
from protomotions.envs.control.human_target_wsref_r2 import (HumanTargetWsPoseGroupSteering,
                                                             HumanTargetWsPoseGroupSteeringConfig)

SAG_FEATS = ("knee_loading_peak", "knee_at_landing", "ankle_at_landing", "knee_swing_peak_time", "stance_pct", "ankle_pushoff_time",
             "grf_ap_propulsion_peak", "ankle_power_A2", "knee_power_K4", "hip_power_H1")
KIN_CH = ("hip", "knee", "ankle")                     # per leg, deg (human convention)
FRC_CH = ("mom_hip", "mom_knee", "mom_ankle", "fx", "fy", "fz")   # per leg: N m/kg, world horizontal force (BW), vertical force (N)
SG_RING = 100                                         # control steps kept (3.3 s at 30 Hz; max stride 3 s = 90 steps + 2)
SG_LOW = 0.65                                         # m/s, below the 0.8 m/s band (0.8 - 0.15)
SG_THR_N = 40.0                                       # N, gait_val config.CONTACT_N


def gradient_101(y: Tensor, h: Tensor) -> Tensor:
    """np.gradient along the last axis (101 points, spacing h = y.shape[:-1]): central inside, one-sided first order at the ends."""
    h = h[..., None]
    mid = (y[..., 2:] - y[..., :-2]) / (2 * h)
    return torch.cat([(y[..., 1:2] - y[..., :1]) / h, mid, (y[..., -1:] - y[..., -2:-1]) / h], -1)


def sagittal_features(kin: Tensor, mom: Tensor, fore: Tensor, T_s: Tensor, stance_pct: Tensor) -> Tensor:
    """Per-stride features of low-passed 101-point curves.
    kin [..., 3, 101] hip / knee / ankle (deg), mom [..., 3, 101] (N m/kg), fore [..., 101] (BW), T_s [...] (s), stance_pct [...]
    -> [..., 10] in SAG_FEATS order."""
    hip, knee, ankle = kin.unbind(-2)
    w = lambda y, lo, hi: y[..., lo:hi + 1]
    st = torch.round(stance_pct.clamp(10.0, 95.0)).long()
    idx = torch.arange(101, device=kin.device)
    win = (idx >= (st // 2)[..., None]) & (idx <= st[..., None])
    prop = fore.masked_fill(~win, -1e9).amax(-1)
    vel = gradient_101(torch.deg2rad(kin), (T_s / 100.0)[..., None].expand_as(kin[..., 0]))                            # rad/s
    pw = mom * vel                                                                    # [..., 3, 101] W/kg
    p_hip, p_knee, p_ankle = pw.unbind(-2)
    return torch.stack([w(knee, 0, 30).amax(-1), knee[..., 0], ankle[..., 0], 50.0 + w(knee, 50, 100).argmax(-1).float(),
                        stance_pct, 50.0 + w(ankle, 50, 80).argmin(-1).float(), prop,
                        w(p_ankle, 40, 70).amax(-1), w(p_knee, 75, 100).amin(-1), w(p_hip, 0, 20).amax(-1)], -1)


def ring_sample(ring: Tensor, head: int, age: Tensor) -> Tensor:
    """Linear interpolation of a ring [N, R, 2, C] (head = index of the newest entry, age 0) at ages [N, 2, P] (control steps
    back, fractional) -> [N, 2, P, C]."""
    R = ring.shape[1]
    a0 = age.floor().clamp(0, R - 1)
    a1 = (a0 + 1).clamp(max=R - 1)
    w = (age - a0)[..., None]
    i0 = torch.remainder(head - a0.long(), R)
    i1 = torch.remainder(head - a1.long(), R)
    N = ring.shape[0]
    ar = torch.arange(N, device=ring.device)[:, None, None]
    side = torch.arange(2, device=ring.device)[None, :, None]
    x0, x1 = ring[ar, i0, side], ring[ar, i1, side]
    return x0 + w * (x1 - x0)


def stride_from_rings(kin_ring: Tensor, frc_ring: Tensor, xy_ring: Tensor, head: int, age_a: Tensor, age_b: Tensor, dt: float,
                      body_weight: float, lowpass_hz: float = 10.0):
    """One stride per leg from the rings. age_a / age_b [N, 2] = ages (control steps, force time axis) of the stride's first and
    second landing. kin_ring [N, R, 2, 3] deg, frc_ring [N, R, 2, 6], xy_ring [N, R, 2, 2] (root xy, same for both legs).
    Kinematic samples (kin, xy) are read at age + 1 (state stored at the end of the step = validator's next sample).
    Returns (features [N, 2, 10], stance_pct [N, 2] (NaN = no toe-off), T_s [N, 2])."""
    dev = kin_ring.device
    p = torch.arange(101, device=dev, dtype=torch.float32) / 100.0
    age = age_b[..., None] + (age_a - age_b)[..., None] * (1.0 - p)                   # [N, 2, 101] force time axis
    T_s = (age_a - age_b) * dt
    kin = ring_sample(kin_ring, head, age + 1.0).movedim(-1, -2)                       # [N, 2, 3, 101]
    frc = ring_sample(frc_ring, head, age)                                             # [N, 2, 101, 6]
    xy_a = ring_sample(xy_ring, head, age_a[..., None] + 1.0)[..., 0, :]               # [N, 2, 2]
    xy_b = ring_sample(xy_ring, head, age_b[..., None] + 1.0)[..., 0, :]
    d = xy_b - xy_a
    u = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    fore = (frc[..., 3:5] * u[..., None, :]).sum(-1)                                   # [N, 2, 101] BW
    mom = frc[..., :3].movedim(-1, -2)
    T3 = T_s[..., None].expand(-1, -1, 3)
    kin = lowpass_periodic(kin, T3, lowpass_hz)
    mom = lowpass_periodic(mom, T3, lowpass_hz)
    fore = lowpass_periodic(fore, T_s, lowpass_hz)
    stance = toe_off_pct(frc_ring[..., 5], head, age_a, age_b)
    return sagittal_features(kin, mom, fore, T_s, torch.nan_to_num(stance, nan=60.0)), stance, T_s


def toe_off_pct(fz_ring: Tensor, head: int, age_a: Tensor, age_b: Tensor, thr: float = SG_THR_N) -> Tensor:
    """segment.last_offload on the force time axis: the last sample k in [ceil(t_a), floor(t_b)] with f[k-1] >= thr > f[k],
    crossing time interpolated; returned as % of the stride ([N, 2], NaN when the foot never unloads). fz_ring [N, R, 2]."""
    N, R = fz_ring.shape[:2]
    dev = fz_ring.device
    j = torch.arange(R - 1, device=dev, dtype=torch.float32)                           # age of sample k (k = now - j)
    ring = fz_ring.permute(0, 2, 1)                                                    # [N, 2, R]
    idx = torch.remainder(head - j.long(), R)
    f_k, f_km1 = ring[..., idx], ring[..., torch.remainder(idx - 1, R)]                # [N, 2, R - 1]
    # sample k lies in [ceil(t_a), floor(t_b)]  <=>  age j in [ceil(age_b), floor(age_a)]
    inside = (j >= torch.ceil(age_b - 1e-6)[..., None]) & (j <= torch.floor(age_a + 1e-6)[..., None])
    down = inside & (f_km1 >= thr) & (f_k < thr)
    jj = torch.where(down, j, torch.full_like(j, 1e9)).amin(-1)                        # most recent crossing = smallest age
    ok = jj < 1e8
    jc = jj.clamp(max=R - 2).long()
    fk = torch.gather(f_k, -1, jc[..., None])[..., 0]
    fkm1 = torch.gather(f_km1, -1, jc[..., None])[..., 0]
    frac = (thr - fkm1) / torch.where((fk - fkm1).abs() > 1e-9, fk - fkm1, torch.full_like(fk, -1e-9))
    age_off = jc.float() + 1.0 - frac                                                  # crossing between samples k - 1 and k
    pct = (age_a - age_off) / (age_a - age_b).clamp_min(1e-6) * 100.0
    return torch.where(ok, pct, torch.full_like(pct, float("nan")))


@dataclass
class HumanTargetSagittalSteeringConfig(HumanTargetSymSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_sagittal.HumanTargetSagittalSteering"
    sagittal_targets_file: str = ""
    sagittal_targets_sha256: str = ""
    sagittal_linear_mix: float = 0.5
    sagittal_span: float = 16.0
    sagittal_lowpass_hz: float = 10.0


class HumanTargetSagittalSteering(HumanTargetSymSteering):
    def __init__(self, config, env):
        super().__init__(config, env)
        c = config
        raw = open(c.sagittal_targets_file, "rb").read()
        if hashlib.sha256(raw).hexdigest() != c.sagittal_targets_sha256:
            raise RuntimeError(f"sagittal targets {c.sagittal_targets_file}: SHA differs from the recipe's")
        d = np.load(c.sagittal_targets_file)
        if tuple(str(x) for x in d["feat_names"]) != SAG_FEATS:
            raise RuntimeError(f"sagittal targets: feature order {d['feat_names']} != {SAG_FEATS}")
        n, dev = len(self._tar_speed), self._tar_speed.device
        T = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev)
        self._sg_T = {k: T(k) for k in ("speed", "feat_mean", "feat_sd")}
        self._sg_sources = json.loads(str(d["sources_json"]))
        self._sg_kin = torch.zeros(n, SG_RING, 2, len(KIN_CH), device=dev)
        self._sg_frc = torch.zeros(n, SG_RING, 2, len(FRC_CH), device=dev)
        self._sg_xy = torch.zeros(n, SG_RING, 2, 2, device=dev)
        self._sg_head = -1
        self._sg_tc = torch.zeros(n, 2, device=dev)              # landing crossing time (control steps, force axis) of the last landing
        self._sg_feat = torch.zeros(n, 2, len(SAG_FEATS), device=dev)
        self._sg_ok = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._sg_acc = torch.zeros(2 + 2 * len(SAG_FEATS), device=dev, dtype=torch.float64)

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) and hasattr(self, "_sg_kin"):
            self._sg_kin[env_ids] = 0.0
            self._sg_frc[env_ids] = 0.0
            self._sg_xy[env_ids] = 0.0
            self._sg_tc[env_ids] = 0.0
            self._sg_feat[env_ids] = 0.0
            self._sg_ok[env_ids] = False

    def _sagittal_now(self):
        """(kin [N, 2, 3], frc [N, 2, 6], root xy [N, 2]) of this control step (after HumanTargetSteering.update_gait)."""
        st = self.env.simulator.get_robot_state()
        s = self._sig
        kin = s[..., 0:3]
        mom = s[..., N_ANG:N_ANG + 3]
        force = getattr(self.env.simulator, "foot_force_w", None)
        if force is None:
            fr = torch.zeros(s.shape[0], 2, 3, device=s.device)
        else:
            fr = torch.cat([force[..., :2] / (self.config.body_mass * 9.81), force[..., 2:3]], -1)
        return kin, torch.cat([mom, fr], -1), st.rigid_body_pos[:, 0, :2]

    def update_gait(self):
        before = self._leg_strides.clone()
        super().update_gait()
        landed = self._leg_strides > before
        kin, frc, xy = self._sagittal_now()
        prev = self._sg_frc[:, self._sg_head % SG_RING, :, 5] if self._sg_head >= 0 else torch.zeros_like(frc[..., 5])
        self._sg_head = (self._sg_head + 1) % SG_RING
        self._sg_kin[:, self._sg_head] = kin
        self._sg_frc[:, self._sg_head] = frc
        self._sg_xy[:, self._sg_head] = xy[:, None]
        now = self.env.progress_buf.float()[:, None].expand(-1, 2)
        f = frc[..., 5]
        den = torch.where((f - prev).abs() > 1e-9, f - prev, torch.ones_like(f))
        tc = now - 1.0 + ((SG_THR_N - prev) / den).clamp(0.0, 1.0)                         # segment._cross
        whole = landed & (before >= 1) & (now - self._sg_tc <= SG_RING - 3)
        if bool(whole.any()):
            age_a, age_b = now - self._sg_tc, now - tc
            feat, stance, _ = stride_from_rings(self._sg_kin, self._sg_frc, self._sg_xy, self._sg_head,
                                                age_a.clamp(0, SG_RING - 3), age_b.clamp(0, 1), self.env.dt,
                                                self.config.body_mass * 9.81, self.config.sagittal_lowpass_hz)
            good = whole & torch.isfinite(stance) & torch.isfinite(feat).all(-1)
            self._sg_feat[:] = torch.where(good[..., None], feat, self._sg_feat)
            self._sg_ok |= good
        self._sg_tc[:] = torch.where(landed, tc, self._sg_tc)

    def _sagittal_targets(self):
        F, c = self._sg_T, self.config
        v = self._tar_speed
        sp = F["speed"]
        x = v.clamp(float(sp[0]), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = ((x - sp[i]) / (sp[i + 1] - sp[i]))[:, None]
        mu = torch.lerp(F["feat_mean"][i], F["feat_mean"][i + 1], a)
        sd = torch.lerp(F["feat_sd"][i], F["feat_sd"][i + 1], a)
        k = (1 + c.ratio_tolerance_gain * (self.target_ratio() - 1).abs()) * torch.where(v < SG_LOW, LOW_SPEED_TOL, 1.0)
        return mu, sd * k[:, None]

    def sagittal_leg_scores(self):
        """[N, 2] score of each leg's last stride and the z values [N, 2, F]."""
        c = self.config
        mu, tol = self._sagittal_targets()
        z = (self._sg_feat - mu[:, None]) / tol[:, None]
        return upper_score(z, c.sagittal_linear_mix, c.sagittal_span).mean(-1), z

    def compute_scores(self):
        s = super().compute_scores()
        leg, z = self.sagittal_leg_scores()
        self._sg_z = z
        s["sagittal"] = self.gate(leg, self._valid & self._sg_ok)
        return s

    def step(self):
        super().step()
        walk = self._tar_speed >= self.config.cadence_min_speed
        ok = (walk & self._sg_ok.all(-1) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)).double()
        self._sg_acc[0] += ok.sum()
        self._sg_acc[2:] += (self._sg_feat.double() * ok[:, None, None]).sum(0).flatten()
        if hasattr(self, "_sg_z"):
            self._sg_acc[1] += (self._sg_z.abs().mean((1, 2)).double() * ok).sum()

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._sg_acc.tolist()
        self._sg_acc.zero_()
        n, F = a[0], len(SAG_FEATS)
        if n < 1:
            print(f"[v50_sagittal] epoch {epoch} no steady walking samples", flush=True)
            return
        out = {f"sagittal_{k}_{s}": a[2 + si * F + j] / n for si, s in enumerate("LR") for j, k in enumerate(SAG_FEATS)}
        out["sagittal_abs_z_mean"] = a[1] / n
        dev = self._tar_speed.device
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/{k}"] = torch.tensor(v, device=dev)
        print(f"[v50_sagittal] epoch {epoch} (deg, %, BW, W/kg; L/R stride) |z| {out['sagittal_abs_z_mean']:.2f} " + " ".join(
            f"{k} {out[f'sagittal_{k}_L']:.2f}/{out[f'sagittal_{k}_R']:.2f}" for k in SAG_FEATS), flush=True)


# ---------------------------------------------------------------------------------------------------- combination (gv2t)


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalVicSteeringConfig(HumanTargetWsPoseGroupSteeringConfig, HumanTargetUpperSteeringConfig,
                                                              HumanTargetFrontalSteeringConfig, HumanTargetSagittalSteeringConfig,
                                                              HumanTargetSymVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_sagittal.HumanTargetWsGroupUpperFrontalSagittalVicSteering"


class HumanTargetWsGroupUpperFrontalSagittalVicSteering(HumanTargetWsPoseGroupSteering, HumanTargetUpperSteering,
                                                        HumanTargetFrontalSteering, HumanTargetSagittalSteering,
                                                        HumanTargetSymVicSteering):
    """ws344 steering (HumanTargetWsPoseGroupSymVicSteering: A + B VIC + ws pose groups, still computed and logged) + upper +
    frontal + sagittal human targets. Every method of the four score classes calls super()."""
