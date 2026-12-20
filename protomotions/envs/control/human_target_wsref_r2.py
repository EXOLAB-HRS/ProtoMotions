"""Workshop-reference pose imitation, r2 = "stronger pose imitation" (candidate, 2026-12-21, no version name; human-plant-v2
output/261220/e13_workshop_motion_reference, run ft-posesymvicAB-to-wsref-r2). New file: nothing else in ProtoMotions is changed.

Why (e13 r1 diagnosis): r1's ws_pose_track (weight 4.0, 39 DOFs averaged, per DOF 0.5 K(z) + 0.5 linear(span 16)) gives one DOF a
slope of only 4 * 0.0046 / 39-avg per unit z at |z| = 5; removing a 15 deg offset on one DOF earns ~0.06 of a ~6 task reward. After
349 epochs |z| rms mean 5.46 -> 5.26. The A + B parent's errors are mostly constant offsets on the arms (R_Wrist_z +13 z, shoulders
+-11..12 z; tol = the 3 deg floor almost everywhere).

Same table, same phase index, same tolerance (z) as r1 (HumanTargetWsPoseSteering.ws_leg_scores). Only the score changes: a
DeepMimic-style dense exponential per DOF GROUP, so the arms cannot hide the trunk (and vice versa):
    m_{g,l} = mean_{d in g} min(z_{d,l}^2, cap^2)            z with NaN / inf replaced by +-cap (cap 30)
    s_{g,l} = exp(-m_{g,l} / c_g)
    ht_ws_<g> = gate(s_g, valid)                              (same gate as r1: phase valid, start-up, speed match, no-step rule)
c_g is set from the parent's (A + B) mean z^2 of that group (0.6 x, rounded) so the parent sits at ~exp(-1.7) on the steep part.
r1's ht_ws_pose (and its log) is still computed so the two runs share the z_rms log; the r2 recipe does not reward it.
"""
from dataclasses import dataclass, field

import numpy as np
import torch

from protomotions.envs.control.human_target_vic import HumanTargetSymVicSteering, HumanTargetSymVicSteeringConfig
from protomotions.envs.control.human_target_wsref import HumanTargetWsPoseSteering, HumanTargetWsPoseSteeringConfig

WS_Z_CAP = 30.0


def group_exp_score(z: torch.Tensor, cols: torch.Tensor, c: float, cap: float = WS_Z_CAP) -> torch.Tensor:
    """z [..., D] -> exp(-mean_{cols} min(z^2, cap^2) / c) [...]; NaN-safe (NaN / inf -> cap)."""
    zz = torch.nan_to_num(z[..., cols], nan=cap, posinf=cap, neginf=-cap).clamp(-cap, cap)
    return torch.exp(-(zz ** 2).mean(-1) / c)


@dataclass
class HumanTargetWsPoseGroupSteeringConfig(HumanTargetWsPoseSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_wsref_r2.HumanTargetWsPoseGroupSteering"
    ws_groups: tuple = field(default_factory=tuple)        # ((name, (dof, ...), c), ...); union must equal ws_dofs, disjoint
    ws_z_cap: float = WS_Z_CAP


class HumanTargetWsPoseGroupSteering(HumanTargetWsPoseSteering):
    def __init__(self, config, env):
        super().__init__(config, env)
        c, dofs = config, list(config.ws_dofs)
        seen = []
        for g in c.ws_groups:
            if len(g) != 3 or not g[1] or float(g[2]) <= 0 or any(x not in dofs for x in g[1]):
                raise RuntimeError(f"ws groups: bad group {g}")
            seen += list(g[1])
        if sorted(seen) != sorted(dofs) or len(set(seen)) != len(seen):
            raise RuntimeError("ws groups: groups must partition ws_dofs")
        dev = self._tar_speed.device
        self._wsg_names = [str(g[0]) for g in c.ws_groups]
        self._wsg_cols = [torch.tensor([dofs.index(x) for x in g[1]], device=dev) for g in c.ws_groups]
        self._wsg_c = [float(g[2]) for g in c.ws_groups]
        self._wsg_acc = torch.zeros(1 + len(self._wsg_names), device=dev, dtype=torch.float64)
        self._wsg_epochs = 0

    def ws_group_scores(self, z):
        """z [N, 2, D] -> {name: [N, 2] leg scores}."""
        return {n: group_exp_score(z, k, cg, self.config.ws_z_cap) for n, k, cg in zip(self._wsg_names, self._wsg_cols, self._wsg_c)}

    def compute_scores(self):
        s = super().compute_scores()                     # r1 terms + ht_ws_pose (not rewarded by r2) + self._ws_z
        ok = (self._valid.all(-1) & self._walk).double()
        self._wsg_acc[0] += ok.sum()
        for i, (n, leg) in enumerate(self.ws_group_scores(self._ws_z).items()):
            s[f"ws_{n}"] = self.gate(leg, self._valid)
            self._wsg_acc[1 + i] += (leg.mean(-1).double() * ok).sum()
        return s

    def epoch_log(self, epoch: int):
        acc = self._ws_acc.clone()                       # the parent zeroes it
        super().epoch_log(epoch)
        a = self._wsg_acc.tolist()
        self._wsg_acc.zero_()
        if a[0] < 1:
            return
        dev = self._tar_speed.device
        rms = np.sqrt(acc[2:].cpu().numpy() / max(float(acc[0]), 1.0))
        parts = []
        for i, (n, k) in enumerate(zip(self._wsg_names, self._wsg_cols)):
            zr = float(np.sqrt((rms[k.cpu().numpy()] ** 2).mean()))
            self._log_cache[f"v50/ws_{n}_score"] = torch.tensor(a[1 + i] / a[0], device=dev)
            self._log_cache[f"v50/ws_{n}_z_rms"] = torch.tensor(zr, device=dev)
            parts.append(f"{n} {a[1 + i] / a[0]:.3f} (z rms {zr:.2f})")
        print(f"[v50_wsgroup] epoch {epoch} " + " | ".join(parts), flush=True)
        self._wsg_epochs += 1
        if self._wsg_epochs % 25 == 1:                    # full per-DOF z rms every 25 epochs (r1 printed the worst 6 only)
            print(f"[v50_wsdof] epoch {epoch} " + " ".join(f"{d} {r:.2f}" for d, r in zip(self.config.ws_dofs, rms)), flush=True)


@dataclass
class HumanTargetWsPoseGroupSymVicSteeringConfig(HumanTargetWsPoseGroupSteeringConfig, HumanTargetSymVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_wsref_r2.HumanTargetWsPoseGroupSymVicSteering"


class HumanTargetWsPoseGroupSymVicSteering(HumanTargetWsPoseGroupSteering, HumanTargetSymVicSteering):
    """A + B steering (HumanTargetSymVicSteering) + ws pose groups (r2)."""
