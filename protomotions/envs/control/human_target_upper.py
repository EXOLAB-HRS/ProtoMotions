"""Upper-body human targets on the v5.x human-target steering (candidate, 2026-12-20, no version name; run
ft-posesymA-to-upper-r1, human-plant-v2 output/261220/e09_teacher_v54_upper_body).

Why (e09 README, diagnosis): the v5.4 teacher and its posture + symmetry continuation walk with the thorax 31-41 deg forward,
the head pitching through 52-58 deg per stride, the thorax twisting 49-51 deg against the pelvis and the left arm held raised
(shoulder flexion L - R 50 deg, abduction L - R 43 deg, gait_val_v1 additions_261220 L2u / L4u). The existing upper terms do
not see these quantities or have no slope there:
  vic_upper_prior   shoulder flexion RANGE (raw Shoulder_y, not relative to the thorax) and arm timing: no mean, no abduction,
                    no scapula (Thorax) DOFs; kernel only (no slope 10 SD out)
  trunk_posture     Torso + Spine + Chest relative to the pelvis and the thorax lean (2/3 shape, 1/3 offset, z^2 averaged,
                    kernel only): at 41 deg lean z = 9.5 and K < 0.03 with ~0 slope
  posture_means     linear part 1 - |z| / 4 is 0 beyond 4 SD (thorax lean z 9.5, trunk z 5.8)
  head_*            exp(-x^2): 0.02 at the parent, no slope; no head pitch at all
This class adds ONE score, ht_upper, from per-stride features defined exactly as the validator defines them (lab frame for the
thorax and head, shoulder relative to the CHEST body, so scapula DOFs count), each compared with the VC DESIGN people's mean and
between-person SD (e09 scripts/build_upper_targets.py; the validator's held-out VC people are not used). The head pitch MEAN
is not scored (its human zero is the head-band frame); head pitch and roll RANGES are:

  z_f = (x_f - mu_f(v)) / (sd_f(v) * k),     'log' features (ranges): x = ln(range in deg)
  s_f = (1 - m) K(z_f) + m clamp(1 - |z_f| / span, 0, 1),   K(z) = 1 / (1 + z^2 / 2)      (posture_score form, m = 0.5)
  leg score = 1/2 mean(trunk / head features of that leg's stride) + 1/2 mean(ipsi-arm features)
  ht_upper  = gate(leg scores, valid) (HumanTargetSteering.gate); off a walking command: the instantaneous thorax lean and shoulder
              means against the 1.0 m/s means (engineering choice: no standing data in VC)

span = 16 (posture_means: 4): the parent's largest |z| is 12.4 (right arm lag) and 12.0 (left shoulder flexion mean), so every
parent value is on the linear part; with span 4 most of them would have no slope, which is the failure above. k = cadence
tolerance widening of the other terms (1 + 2 |rho* - 1|) x 1.5 below 0.85 m/s (no VC person there; 1.0 m/s targets used).
The ipsi-arm shape term is instantaneous: (shoulder flexion - its stride mean - target shape(pct)) / shape SD(pct).
"""
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np
import torch
from torch import Tensor

from protomotions.envs.control.human_target_steering import LOW_SPEED_TOL, kernel
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering, HumanTargetSymSteeringConfig

SIDES = ("L", "R")
# stride features, column order of the target file (checked at load)
# head pitch MEAN is not a target (2026-12-20 review): the human pitch zero is the head-band marker frame, not an anatomical zero,
# so the mean carries a frame offset of unknown size. The head pitch / roll RANGES are offset-free and kept.
TRUNK_FEATS = ("thorax_lean_mean", "thorax_tilt_rom", "thorax_obliquity_rom", "thorax_pelvis_rotation_rom", "pelvis_rotation_rom",
               "head_pitch_rom", "head_roll_rom")
ARM_FEATS = ("shoulder_flexion_mean", "shoulder_abduction_mean", "elbow_flexion_rom", "arm_leg_lag")
FEATS = TRUNK_FEATS + ARM_FEATS
SH_MEAN = FEATS.index("shoulder_flexion_mean")         # column of the stride shoulder flexion mean in _u_feat
# per-step channels accumulated over each leg's stride: 6 trunk / head (shared) + 3 of the ipsi arm
CH = ("thorax_tilt", "thorax_obl", "trunk_rot", "pelvis_rot", "head_pitch", "head_roll", "sh_flex", "sh_abd", "elbow")
VC_LOW = 0.85                         # m/s, lower edge of the 1.0 m/s band (no VC person below)


def upper_score(z: Tensor, mix: float = 0.5, span: float = 16.0) -> Tensor:
    """posture_score with a wider linear span: (1 - mix) K(z) + mix clamp(1 - |z| / span, 0, 1)."""
    return (1 - mix) * kernel(z) + mix * (1 - z.abs() / span).clamp(0, 1)


def quat_to_mat(q: Tensor) -> Tensor:
    """xyzw -> rotation matrix [..., 3, 3] (columns = body axes in the world)."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def yxz_deg(R: Tensor) -> Tensor:
    """Intrinsic y-x-z angles (R = Ry(a) Rx(b) Rz(c)) in deg: gait_val_v1 additions convention_x.yxz."""
    a = torch.atan2(R[..., 0, 2], R[..., 2, 2])
    b = -torch.asin(R[..., 1, 2].clamp(-1, 1))
    c = torch.atan2(R[..., 1, 0], R[..., 1, 1])
    return torch.rad2deg(torch.stack([a, b, c], -1))


def rot_z(psi: Tensor) -> Tensor:
    c, s, o = torch.cos(psi), torch.sin(psi), torch.zeros_like(psi)
    return torch.stack([c, -s, o, s, c, o, o, o, o + 1], -1).view(*psi.shape, 3, 3)


def upper_channels(R_pelvis: Tensor, R_chest: Tensor, R_head: Tensor, R_sh: Tensor, elbow_y_deg: Tensor, heading: Tensor) -> Tensor:
    """Per-step channels [N, 2, 9] (index 1 = side; trunk / head channels equal on both sides, their sign does not matter for a
    range). heading = travel direction (rad, + left of x). R_sh [N, 2, 3, 3] = L, R shoulder (humerus) bodies; elbow_y_deg [N, 2]
    raw Elbow_y. Validator convention (convention_x.upper_channels): thorax / head = yxz(Rz(-psi) R) (tilt +forward),
    shoulder = yxz(Rc^T Ru) x [-1, f, f] with f = +1 R / -1 L, abduction = -second angle, elbow flexion = -Elbow_y,
    thorax rotation against the pelvis = atan2(E10, E11) of E = Rp^T Rc (convention_x.trunk_rel up to the side sign),
    pelvis rotation = yaw of Rz(-psi) Rp (ik_model.pelvis_angles)."""
    Rz = rot_z(-heading)
    tw = yxz_deg(Rz @ R_chest)
    hw = yxz_deg(Rz @ R_head)
    E = R_pelvis.transpose(-1, -2) @ R_chest
    trunk_rot = torch.rad2deg(torch.atan2(E[..., 1, 0], E[..., 1, 1]))
    P = Rz @ R_pelvis
    pel_rot = torch.rad2deg(torch.atan2(P[..., 1, 0], P[..., 0, 0]))
    sh = yxz_deg(R_chest.transpose(-1, -2)[:, None] @ R_sh)                                      # [N, 2, 3]
    f = torch.tensor([-1.0, 1.0], device=sh.device)
    flex, abd = -sh[..., 0], -(f * sh[..., 1])
    shared = torch.stack([tw[:, 0], tw[:, 1], trunk_rot, pel_rot, hw[:, 0], hw[:, 1]], -1)[:, None].expand(-1, 2, -1)
    return torch.cat([shared, torch.stack([flex, abd, -elbow_y_deg], -1)], -1)


@dataclass
class HumanTargetUpperSteeringConfig(HumanTargetSymSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_upper.HumanTargetUpperSteering"
    upper_targets_file: str = ""
    upper_targets_sha256: str = ""
    upper_linear_mix: float = 0.5
    upper_span: float = 16.0
    upper_shape: bool = True                     # instantaneous ipsi shoulder-flexion shape term in the arm group


class HumanTargetUpperSteering(HumanTargetSymSteering):
    def __init__(self, config, env):
        super().__init__(config, env)
        c = config
        raw = open(c.upper_targets_file, "rb").read()
        if hashlib.sha256(raw).hexdigest() != c.upper_targets_sha256:
            raise RuntimeError(f"upper targets {c.upper_targets_file}: SHA differs from the recipe's")
        d = np.load(c.upper_targets_file)
        if tuple(str(x) for x in d["feat_names"]) != FEATS:
            raise RuntimeError(f"upper targets: feature order {d['feat_names']} != {FEATS}")
        n, dev = len(self._tar_speed), self._tar_speed.device
        T = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev)
        self._U = {k: T(k) for k in ("speed", "feat_mean", "feat_sd", "sh_shape", "sh_shape_sd")}
        # named _u_is_log because VicSteering keeps its co-activation gain log as _u_log (review 12-20, VU smoke job 10360)
        self._u_is_log = torch.tensor([str(k) == "log" for k in d["feat_kind"]], device=dev)
        self._u_sources = json.loads(str(d["sources_json"]))
        bodies = list(env.robot_config.kinematic_info.body_names)
        names = list(env.robot_config.kinematic_info.dof_names)
        self._u_body = torch.tensor([bodies.index(b) for b in ("Pelvis", "Chest", "Head", "L_Shoulder", "R_Shoulder")], device=dev)
        self._u_elbow = torch.tensor([names.index(f"{s}_Elbow_y") for s in SIDES], device=dev)
        z = lambda *s: torch.zeros(n, *s, device=dev)
        C = len(CH)
        self._u_sum, self._u_max, self._u_min, self._u_cnt = z(2, C), z(2, C) - 1e6, z(2, C) + 1e6, z(2)
        self._u_feat = z(2, len(FEATS) - 1)          # stride features except the lag (from HumanTargetSteering._arm_lag)
        self._u_now = z(2, C)
        self._u_ok = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._u_acc = torch.zeros(1 + 2 * len(FEATS), device=dev, dtype=torch.float64)

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) and hasattr(self, "_u_sum"):
            self._u_sum[env_ids] = 0.0
            self._u_max[env_ids] = -1e6
            self._u_min[env_ids] = 1e6
            self._u_cnt[env_ids] = 0.0
            self._u_feat[env_ids] = 0.0
            self._u_now[env_ids] = 0.0
            self._u_ok[env_ids] = False

    def _upper_now(self) -> Tensor:
        st = self.env.simulator.get_robot_state()
        R = quat_to_mat(st.rigid_body_rot[:, self._u_body])                                    # [N, 5, 3, 3]
        heading = torch.atan2(self._tar_dir[:, 1], self._tar_dir[:, 0])
        return upper_channels(R[:, 0], R[:, 1], R[:, 2], R[:, 3:5], torch.rad2deg(st.dof_pos[:, self._u_elbow]), heading)

    def update_gait(self):
        before = self._leg_strides.clone()
        super().update_gait()
        landed = self._leg_strides > before
        whole = landed & (before >= 1)
        x = self._upper_now()
        self._u_now[:] = x
        mean = self._u_sum / self._u_cnt.clamp_min(1)[..., None]
        rng = (self._u_max - self._u_min).clamp_min(1e-3)
        # features: lean mean, tilt / obliquity / thorax-pelvis rotation / pelvis rotation ranges, head pitch / roll ranges,
        # shoulder flexion mean, abduction mean, elbow range; ln for the ranges
        f = torch.stack([mean[..., 0], rng[..., 0].log(), rng[..., 1].log(), rng[..., 2].log(), rng[..., 3].log(),
                         rng[..., 4].log(), rng[..., 5].log(), mean[..., 6], mean[..., 7], rng[..., 8].log()], -1)
        self._u_feat[:] = torch.where(whole[..., None], f, self._u_feat)
        self._u_ok |= whole
        keep = (~landed).float()[..., None]
        self._u_sum[:] = self._u_sum * keep + x
        self._u_cnt[:] = self._u_cnt * keep[..., 0] + 1
        self._u_max[:] = torch.where(landed[..., None], x, torch.maximum(self._u_max, x))
        self._u_min[:] = torch.where(landed[..., None], x, torch.minimum(self._u_min, x))

    def _upper_targets(self):
        """(mean [N, F], tolerance [N, F], shape [N, 101], shape tolerance [N, 101]) at the commanded speed."""
        U, c = self._U, self.config
        v = self._tar_speed
        a = ((v - U["speed"][0]) / (U["speed"][1] - U["speed"][0])).clamp(0, 1)[:, None]
        mu = torch.lerp(U["feat_mean"][0].expand(len(v), -1), U["feat_mean"][1].expand(len(v), -1), a)
        sd = torch.lerp(U["feat_sd"][0].expand(len(v), -1), U["feat_sd"][1].expand(len(v), -1), a)
        sh = torch.lerp(U["sh_shape"][0].expand(len(v), -1), U["sh_shape"][1].expand(len(v), -1), a)
        shs = torch.lerp(U["sh_shape_sd"][0].expand(len(v), -1), U["sh_shape_sd"][1].expand(len(v), -1), a)
        k = (1 + c.ratio_tolerance_gain * (self.target_ratio() - 1).abs()) * torch.where(v < VC_LOW, LOW_SPEED_TOL, 1.0)
        return mu, sd * k[:, None], sh, shs * k[:, None]

    def upper_leg_scores(self):
        """[N, 2] score of each leg's stride (trunk / head features of that stride, ipsi arm), and the z values [N, 2, F]."""
        c = self.config
        mu, tol, sh, shs = self._upper_targets()
        # HumanTargetSteering._arm_lag[:, leg] is the arm OPPOSITE to that leg: the ipsi arm of leg l is _arm_lag[:, 1 - l]
        lag = self._arm_lag.flip(-1)
        x = torch.cat([self._u_feat, lag[..., None]], -1)                                       # [N, 2, F]
        z = (x - mu[:, None]) / tol[:, None]
        s = upper_score(z, c.upper_linear_mix, c.upper_span)
        nt = len(TRUNK_FEATS)
        arm = s[..., nt:]
        if c.upper_shape:
            pk = (((self._pct + 0.5 / self._leg_stride.clamp_min(1.0)).clamp(0, 1)) * 100).round().long()   # [N, 2]
            ar = torch.arange(len(pk), device=pk.device)[:, None]
            zs = (self._u_now[..., 6] - self._u_feat[..., SH_MEAN] - sh[ar, pk]) / shs[ar, pk]
            arm = torch.cat([arm, upper_score(zs, c.upper_linear_mix, c.upper_span)[..., None]], -1)
        return 0.5 * s[..., :nt].mean(-1) + 0.5 * arm.mean(-1), z

    def upper_standing_score(self):
        """Off a walking command: instantaneous thorax lean, shoulder flexion and abduction (both arms) against the 1.0 m/s means
        and tolerances (no ranges)."""
        c, U = self.config, self._U
        x = self._u_now
        idx = [FEATS.index(k) for k in ("thorax_lean_mean", "shoulder_flexion_mean", "shoulder_abduction_mean")]
        mu, sd = U["feat_mean"][0, idx], U["feat_sd"][0, idx]
        zt = (x[:, 0, :1] - mu[:1]) / sd[:1]
        za = (x[..., 6:8] - mu[1:]) / sd[1:]                                                     # [N, 2 arms, 2]
        s = torch.cat([upper_score(zt, c.upper_linear_mix, c.upper_span), upper_score(za, c.upper_linear_mix, c.upper_span).flatten(1)], -1)
        return s.mean(-1)

    def compute_scores(self):
        s = super().compute_scores()
        leg, z = self.upper_leg_scores()
        self._u_z = z
        valid = self._valid & self._u_ok
        s["upper"] = self.gate(leg, valid, self.upper_standing_score())
        return s

    def step(self):
        super().step()
        walk = self._tar_speed >= self.config.cadence_min_speed
        ok = walk & self._u_ok.all(-1) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        if hasattr(self, "_u_z"):
            lag = self._arm_lag.flip(-1)
            x = torch.cat([self._u_feat, lag[..., None]], -1)
            okd = ok.double()
            self._u_acc[0] += okd.sum()
            self._u_acc[1:1 + len(FEATS)] += (x.double() * okd[:, None, None]).sum(0)[0]
            self._u_acc[1 + len(FEATS):] += (x.double() * okd[:, None, None]).sum(0)[1]

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._u_acc.tolist()
        self._u_acc.zero_()
        n, F = a[0], len(FEATS)
        if n < 1:
            print(f"[v50_upper] epoch {epoch} no steady walking samples", flush=True)
            return
        out = {}
        for j, k in enumerate(FEATS):
            for side, off in (("L", 1), ("R", 1 + F)):
                v = a[off + j] / n
                out[f"upper_{k}_{side}"] = math.exp(v) if bool(self._u_is_log[j]) else v
        dev = self._tar_speed.device
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/{k}"] = torch.tensor(v, device=dev)
        show = ("thorax_lean_mean", "thorax_tilt_rom", "thorax_pelvis_rotation_rom", "head_pitch_rom", "shoulder_flexion_mean",
                "shoulder_abduction_mean", "arm_leg_lag")
        print(f"[v50_upper] epoch {epoch} (deg, ranges in deg; L/R stride) " + " ".join(
            f"{k} {out[f'upper_{k}_L']:.1f}/{out[f'upper_{k}_R']:.1f}" for k in show), flush=True)
