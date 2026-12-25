# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Fore-aft force curve term (candidate, 2026-12-25, no version name; second round after human-plant-v2 output/261224/e03 + e04, recipes
gv2t_kneefix_amp40_m2_*fx4_r1). New file: no existing class is changed.

Why: no gv2t policy brakes and pushes like people. Run M2 (epoch 850, 1.0 m/s): fore-aft force 0.005 BW at 9 % of the stride (people -0.121),
0.059 at 50 % (0.140); propulsion peak about 4 SD low at 0.8, 1.0 and 1.4 m/s. The hip then drives the body over a straight knee (net hip moment
at 9 % -0.81 N m/kg, people -0.50). The one reward that reads this curve, ground_force (weight 0.4), averages exp-like kernels of five signals: at
4 SD the kernel is flat, so it gives no direction. pushoff_focus reads one propulsion peak per stride and nothing of braking.

  ht_force_curve = leg mean of s(z),   s(z) = (1 - m) K(z) + m clamp(1 - |z| / span, 0, 1)   (m 0.5, span 8)
  z = (fore-aft force of the leg now, + = forward, body weights - people's mean curve(pct)) / tolerance(pct)

over the whole stride (swing: target about 0), each leg; gate, speed interpolation, tolerance factors and gait percent (validator's axis, force
sample) as knee_curve. Targets: grf_mean[..., 0] / grf_tol[:, 0] of the table ground_force reads.

2026-12-26 option force_curve_stand_score (default off = unchanged). Every gated term pays 1 while the commanded speed is below cadence_min_speed,
whatever the body does, so nothing tells the policy to stop stepping: run C2 (seed 3203, epoch 850) steps in place about 2 times per second under the
stand command. With the option this one term pays, once the command has been zero for STAND_GRACE_S,
  0.5 clamp(lighter foot's vertical force / (STAND_LOAD body weights), 0, 1) + 0.5 [0.5 exp(-(v / STAND_V)^2) + 0.5 clamp(1 - v / STAND_V_SPAN, 0, 1)]
v = horizontal speed of the pelvis (m/s). Under a walking command nothing changes and the weight sum stays the same.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from protomotions.envs.control.human_target_knee import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteering,
                                                         HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteeringConfig)
from protomotions.envs.control.human_target_steering import LOW_SPEED_FLOOR, LOW_SPEED_TOL
from protomotions.envs.control.human_target_upper import upper_score

FORE_AFT = 0                                          # column of the forward force in grf_* and in _frc
FC_LOG = ("score", "absz", "braking", "push")
FC_WINDOWS = ((0.05, 0.20), (0.45, 0.58))             # gait fractions of the logged mean forces
STAND_GRACE_S, STAND_LOAD, STAND_V, STAND_V_SPAN = 1.0, 0.4, 0.1, 0.5     # design choices: s, body weights, m/s, m/s
STAND_LOG = ("score", "load_score", "speed", "foot_off")


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_force.HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering"
    force_curve_linear_mix: float = 0.5
    force_curve_span: float = 8.0
    force_curve_stand_score: bool = False


class HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering(HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteering):
    """knee curve steering + ht_force_curve."""

    def __init__(self, config, env):
        super().__init__(config, env)
        self._load_force_curve(np.load(config.targets_file), self._tar_speed.device)    # SHA checked by HumanTargetSteering

    def _load_force_curve(self, d, dev):
        t = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=dev)
        i = int(np.argmin(np.abs(d["speed"] - 1.0)))
        g = d["grf_mean"][i, :, FORE_AFT]
        if not (g[5:16].max() < 0 < g[45:56].min() and d["grf_tol"][:, FORE_AFT].min() > 0):
            raise RuntimeError("force curve targets: column 0 of grf_mean does not brake at 5-15 % and push at 45-55 % of the stride")
        self._fx_T = {"force": t(d["grf_mean"][..., FORE_AFT]), "tol": t(d["grf_tol"][:, FORE_AFT])}
        self._fx_acc = torch.zeros(1 + 2 * len(FC_LOG), device=dev, dtype=torch.float64)
        self._fx_last = None
        self._command_step = torch.full_like(self._tar_speed, -1e6)                       # episode step of the last non-zero command; -1e6 = none yet
        self._st_acc = torch.zeros(1 + len(STAND_LOG), device=dev, dtype=torch.float64)

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids):
            self._command_step[env_ids] = -1e6                                             # an episode that starts at rest under "stand" has no stop to finish

    def stand_score(self):
        """[N] score of quiet standing; 1 while the command is not zero yet or was not zero in the last STAND_GRACE_S."""
        now = self.env.progress_buf.float()
        self._command_step[:] = torch.where(self._tar_speed > 1e-3, now, self._command_step)
        on = (now - self._command_step) * self.env.dt > STAND_GRACE_S
        load = self._frc[..., 2].amin(-1)
        v = self.env.simulator.get_root_state().root_vel[:, :2].norm(dim=-1)
        a = (load / STAND_LOAD).clamp(0, 1)
        x = 0.5 * a + 0.25 * torch.exp(-(v / STAND_V) ** 2) + 0.25 * (1 - v / STAND_V_SPAN).clamp(0, 1)
        w = on.double()
        self._st_acc += torch.stack([w.sum(), (w * x).sum(), (w * a).sum(), (w * v).sum(), (w * (load < 0.05)).sum()])
        return torch.where(on, x, torch.ones_like(x))

    def force_curve_z(self):
        """z of each leg's fore-aft force, [N, 2]."""
        T, sp, v = self._fx_T, self._kc_T["speed"], self._tar_speed
        x = v.clamp(max(float(sp[0]), LOW_SPEED_FLOOR), float(sp[-1]))
        i = (torch.bucketize(x, sp, right=True) - 1).clamp(0, len(sp) - 2)
        a = (x - sp[i]) / (sp[i + 1] - sp[i])
        factor = self._kc_T["factor_kinetic"][torch.where(a < 0.5, i, i + 1)]
        factor = torch.where(v < LOW_SPEED_FLOOR - 0.05, LOW_SPEED_TOL, factor)
        wide = 1 + self.config.ratio_tolerance_gain * (self.target_ratio() - 1).abs()
        _, p = self.knee_curve_index()
        want = torch.lerp(T["force"][i[:, None], p], T["force"][i[:, None] + 1, p], a[:, None])
        return (self._frc[..., FORE_AFT] - want) / (T["tol"][p] * (factor * wide)[:, None])

    def compute_scores(self):
        s = super().compute_scores()
        c = self.config
        z = self.force_curve_z()
        x = upper_score(z, c.force_curve_linear_mix, c.force_curve_span)
        stand = self.stand_score() if getattr(c, "force_curve_stand_score", False) else None     # absent in old pickled configs
        s["force_curve"] = self.gate(x, self._valid, stand)
        f = self._frc[..., FORE_AFT].clone()
        self._fx_last = torch.stack([x, z.abs(), f, f], -1)
        return s

    def step(self):
        super().step()
        if self._fx_last is None:
            return
        walk = (self._tar_speed >= self.config.cadence_min_speed) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)
        ok = (walk[:, None] & self._valid).double()                                       # [N, 2] legs
        w = torch.stack([ok, ok] + [ok * ((self._pct >= lo) & (self._pct <= hi)) for lo, hi in FC_WINDOWS], -1)
        x = torch.nan_to_num(self._fx_last.double(), nan=0.0, posinf=0.0, neginf=0.0)
        self._fx_acc[0] += ok.sum()
        self._fx_acc[1:] += torch.cat([(x * w).sum((0, 1)), w.sum((0, 1))])

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        b = self._st_acc.tolist()
        self._st_acc.zero_()
        if b[0] >= 1:
            m = {k: x / b[0] for k, x in zip(STAND_LOG, b[1:])}
            for k, x in m.items():
                self._log_cache[f"v50/stand_{k}"] = torch.tensor(x, device=self._tar_speed.device)
            print(f"[v50_stand] epoch {epoch} score {m['score']:.3f} | lighter foot load score {m['load_score']:.3f} | pelvis speed {m['speed']:.3f} m/s | "
                  f"share of time with a foot below 0.05 BW {m['foot_off']:.2f}", flush=True)
        a = self._fx_acc.tolist()
        self._fx_acc.zero_()
        if a[0] < 1:
            print(f"[v50_forcecurve] epoch {epoch} no steady walking samples", flush=True)
            return
        F = len(FC_LOG)
        out = {k: a[1 + i] / a[1 + F + i] if a[1 + F + i] >= 1 else float("nan") for i, k in enumerate(FC_LOG)}
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/forcecurve_{k}"] = torch.tensor(v, device=self._tar_speed.device)
        print(f"[v50_forcecurve] epoch {epoch} (legs in a valid phase, not gated) score {out['score']:.3f} |z| {out['absz']:.2f} || fore-aft force "
              f"(BW, + forward): 5-20 % of the stride {out['braking']:.3f}, 45-58 % {out['push']:.3f}", flush=True)
