"""Workshop-reference whole-body pose tracking on the v5.4 VIC teacher (candidate, 2026-12-21, no version name;
human-plant-v2 output/261220/e13_workshop_motion_reference). New file: nothing else in ProtoMotions is changed.

Term ws_pose_track (steering score "ws_pose" -> ctx.steering.ht_ws_pose):
  The reference is a phase table of the converted joint angles of the workshop teacher (armsym1 on human_model_v3.6, converted
  to human_model_v5.4 by e13 scripts/rollout_to_v5_motion.py): mean and across-stride SD [band, leg, 101 pct, channel] of the raw
  v5.4 DOF angles (deg), per leg from THAT leg's landing (40 N, the HumanTargetSteering rule), kinematics at (j + 0.5) / T.
  It is a POLICY's motion on an older plant, NOT human data: a style / posture prior only.

  For leg l (0 = L, 1 = R), at its gait percent pct_l (HumanTargetSteering._pct, the same index the human_angles term uses for
  kinematics: pk = round(clamp(pct + 0.5 / stride, 0, 1) * 100)):
    mu_d, sd_d = table[band(v*), l, pk_l, d]        linear in the commanded speed v* over the table's measured band speeds, clamped
    tol_d = max(sd_d, floor) * k,  k = 1 + ratio_tolerance_gain |rho* - 1|, x out_of_range_tol when v* is more than 0.15 m/s
            outside the table's speed span (the 1.4 m/s band walked 1.18 m/s)
    z_d = (q_d - mu_d) / tol_d                       q = raw v5.4 DOF angle (deg) at the end of the control step
    s_l = mean_d [ (1 - m) K(z_d) + m clamp(1 - |z_d| / span, 0, 1) ]      (upper_score, m = 0.5, span 16)
  ht_ws_pose = gate(s, valid)  (HumanTargetSteering.gate: phase valid, start-up window, speed match, no-step rule; 1 off command)
  Each leg's table holds ALL scored DOFs at that leg's phase, so L / R are indexed consistently and the two legs' scores average.

  Scored DOFs = the recipe's ws_dofs (names). The recipe leaves out the DOFs that human_angles scores against WBDS (human data wins;
  e13 evaluation/wbds_disagreement_r1.csv: none agrees within 1 SD), the locked DOFs (range 1 deg) and the toes (old / v5 toe
  axes differ by 17 deg; conversion residual p95 11-14 deg).
"""
from dataclasses import dataclass, field
import hashlib

import numpy as np
import torch

from protomotions.envs.control.human_target_steering import HumanTargetSteering, HumanTargetSteeringConfig
from protomotions.envs.control.human_target_upper import upper_score
from protomotions.envs.control.human_target_vic import HumanTargetSymVicSteering, HumanTargetSymVicSteeringConfig
from protomotions.envs.control.human_target_vicgap import (HumanTargetUpperFrontalVicSteering,
                                                           HumanTargetUpperFrontalVicSteeringConfig)

WS_EDGE = 0.15                        # m/s outside the table speed span before out_of_range_tol applies


@dataclass
class HumanTargetWsPoseSteeringConfig(HumanTargetSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_wsref.HumanTargetWsPoseSteering"
    ws_table_file: str = ""
    ws_table_sha256: str = ""
    ws_dofs: tuple = field(default_factory=tuple)
    ws_tol_floor_deg: float = 3.0
    ws_linear_mix: float = 0.5
    ws_span: float = 16.0
    ws_out_of_range_tol: float = 1.5


class HumanTargetWsPoseSteering(HumanTargetSteering):
    def __init__(self, config, env):
        super().__init__(config, env)
        c = config
        raw = open(c.ws_table_file, "rb").read()
        if hashlib.sha256(raw).hexdigest() != c.ws_table_sha256:
            raise RuntimeError(f"ws pose table {c.ws_table_file}: SHA differs from the recipe's")
        d = np.load(c.ws_table_file)
        names = list(env.robot_config.kinematic_info.dof_names)
        ch = [str(x) for x in d["channels"]]
        if ch[:len(names)] != names:
            raise RuntimeError("ws pose table: channel order differs from the robot's DOF order")
        if not c.ws_dofs or len(set(c.ws_dofs)) != len(c.ws_dofs) or any(x not in names for x in c.ws_dofs):
            raise RuntimeError(f"ws pose table: bad ws_dofs {c.ws_dofs}")
        if tuple(str(x) for x in d["legs"]) != ("L", "R") or d["mean"].shape[1:3] != (2, 101):
            raise RuntimeError("ws pose table: layout must be [band, leg L/R, 101, channel]")
        dev = self._tar_speed.device
        idx = [names.index(x) for x in c.ws_dofs]
        self._ws_idx = torch.tensor(idx, device=dev)
        self._ws_speed = torch.tensor(np.asarray(d["speed"], np.float32), device=dev)                       # measured band speeds
        if not bool((self._ws_speed[1:] > self._ws_speed[:-1]).all()):
            raise RuntimeError("ws pose table: band speeds must increase")
        self._ws_mu = torch.tensor(np.asarray(d["mean"][..., idx], np.float32), device=dev)                 # [B, 2, 101, D]
        self._ws_tol = torch.tensor(np.maximum(np.asarray(d["sd"][..., idx], np.float32), c.ws_tol_floor_deg), device=dev)
        self._ws_acc = torch.zeros(2 + len(idx), device=dev, dtype=torch.float64)                          # n, score, z^2 per DOF

    def _ws_targets(self, pk):
        """pk [N, 2] long -> mu, tol [N, 2, D] (deg)."""
        c, sp = self.config, self._ws_speed
        v = self._tar_speed
        x = v.clamp(float(sp[0]), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = ((x - sp[i]) / (sp[i + 1] - sp[i]))[:, None, None]
        leg = torch.arange(2, device=pk.device)[None, :]
        I = i[:, None]
        mu = torch.lerp(self._ws_mu[I, leg, pk], self._ws_mu[I + 1, leg, pk], a)
        tol = torch.lerp(self._ws_tol[I, leg, pk], self._ws_tol[I + 1, leg, pk], a)
        out = (v < float(sp[0]) - WS_EDGE) | (v > float(sp[-1]) + WS_EDGE)
        k = (1 + c.ratio_tolerance_gain * (self.target_ratio() - 1).abs()) * torch.where(out, c.ws_out_of_range_tol, 1.0)
        return mu, tol * k[:, None, None]

    def ws_leg_scores(self):
        c = self.config
        stride = self._leg_stride.clamp_min(1.0)
        pk = ((self._pct + 0.5 / stride).clamp(0, 1) * 100).round().long()
        q = torch.rad2deg(self.env.simulator.get_robot_state().dof_pos[:, self._ws_idx])                     # [N, D]
        mu, tol = self._ws_targets(pk)
        z = (q[:, None] - mu) / tol
        return upper_score(z, c.ws_linear_mix, c.ws_span).mean(-1), z

    def compute_scores(self):
        s = super().compute_scores()
        leg, z = self.ws_leg_scores()
        self._ws_z = z
        s["ws_pose"] = self.gate(leg, self._valid)
        ok = (self._valid.all(-1) & self._walk).double()
        self._ws_acc[0] += ok.sum()
        self._ws_acc[1] += (leg.mean(-1).double() * ok).sum()
        self._ws_acc[2:] += ((z.double() ** 2).mean(1) * ok[:, None]).sum(0)
        return s

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._ws_acc.tolist()
        self._ws_acc.zero_()
        if a[0] < 1:
            print(f"[v50_wspose] epoch {epoch} no valid walking samples", flush=True)
            return
        rms = np.sqrt(np.array(a[2:]) / a[0])
        worst = np.argsort(-rms)[:6]
        dev = self._tar_speed.device
        self._log_cache["v50/ws_pose_score"] = torch.tensor(a[1] / a[0], device=dev)
        self._log_cache["v50/ws_pose_z_rms_mean"] = torch.tensor(float(rms.mean()), device=dev)
        print(f"[v50_wspose] epoch {epoch} score {a[1] / a[0]:.3f} |z| rms mean {rms.mean():.2f} worst "
              + " ".join(f"{self.config.ws_dofs[j]} {rms[j]:.2f}" for j in worst), flush=True)


# ---------------------------------------------------------------------------------------------------- VIC combinations
@dataclass
class HumanTargetWsPoseSymVicSteeringConfig(HumanTargetWsPoseSteeringConfig, HumanTargetSymVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_wsref.HumanTargetWsPoseSymVicSteering"


@dataclass
class HumanTargetWsPoseUpperFrontalVicSteeringConfig(HumanTargetWsPoseSteeringConfig, HumanTargetUpperFrontalVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_wsref.HumanTargetWsPoseUpperFrontalVicSteering"


class HumanTargetWsPoseSymVicSteering(HumanTargetWsPoseSteering, HumanTargetSymVicSteering):
    """A + B steering (HumanTargetSymVicSteering) + ws_pose."""


class HumanTargetWsPoseUpperFrontalVicSteering(HumanTargetWsPoseSteering, HumanTargetUpperFrontalVicSteering):
    """VUF steering (upper_targets + frontal_targets on A + B) + ws_pose."""
