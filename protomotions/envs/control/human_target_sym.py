"""Left-right gait symmetry on the v5.0 human-target steering (v50 ft candidate, 2026-12-10, no version name).

Why: the v5.0 scratch recipe has no symmetry term (v4.x had gait_symmetry 0.3) and seed 3102 walks with a 13.7 deg left-right hip
difference at training time (s3101 2.8 deg). This class adds the v4.x term unchanged in form: the table, the human dead zone
and the stance-time factor are VicSymSteering's methods (gait_symmetry.py), called on HumanTargetSteering's gait percent
(force-based landings) and stance flags. ctx.steering.gait_symmetry in [0, 1], 1 = symmetric or not judged.
"""
from dataclasses import dataclass, field

import torch

from protomotions.envs.control.gait_symmetry import SYM_TOL_DEG, VicSymSteering
from protomotions.envs.control.human_target_steering import HumanTargetSteering, HumanTargetSteeringConfig

# v4.2 joint set (6 leg + 3 arm DOFs, recipe ..._abd_sym_r1) with the v5.0 elbow: flexion is Elbow_y here (Elbow_z is fixed at
# +-0.5 deg). Mirror signs from the v5.0 MJCF axes: x / z hinges and Subtalar_x mirrored, y hinges (Hip, Knee, Ankle, Shoulder,
# Elbow) same sign.
V50_SYM_JOINTS = (("Hip_y", 1.0, 5.0), ("Hip_x", -1.0, 4.0), ("Hip_z", -1.0, 5.0), ("Knee_y", 1.0, 5.0), ("Ankle_y", 1.0, 5.0),
                  ("Subtalar_x", -1.0, 5.0), ("Shoulder_y", 1.0, 6.0), ("Shoulder_z", -1.0, 6.0), ("Elbow_y", 1.0, 6.0))
V50_SYM_TOL = {"Hip_x": 4.0, "Hip_z": 5.0, "Subtalar_x": 5.0, "Elbow_y": SYM_TOL_DEG["Elbow_z"]}   # v4.2 extras + elbow


@dataclass
class HumanTargetSymSteeringConfig(HumanTargetSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_sym.HumanTargetSymSteering"
    sym_joints: tuple = V50_SYM_JOINTS
    sym_bins: int = 50
    sym_ema: float = 0.1
    sym_deadzone: bool = True
    sym_tol_deg: dict = field(default_factory=lambda: dict(V50_SYM_TOL))
    sym_stance_tol_pct: float = 3.73
    sym_stance_sigma_pct: float = 2.0
    sym_stance_ema: float = 0.3


class HumanTargetSymSteering(HumanTargetSteering):
    _update_symmetry = VicSymSteering._update_symmetry
    _stance_symmetry = VicSymSteering._stance_symmetry

    def __init__(self, config, env):
        super().__init__(config, env)
        c = config
        names = list(env.robot_config.kinematic_info.dof_names)
        n, dev = len(self._tar_speed), self._tar_speed.device
        self._sym_idx = torch.tensor([[names.index(f"{s}_{j}") for j, _, _ in c.sym_joints] for s in "LR"], device=dev)
        self._sym_sign = torch.tensor([[1.0] * len(c.sym_joints), [sg for _, sg, _ in c.sym_joints]], device=dev)
        self._sym_sigma = torch.tensor([sd for _, _, sd in c.sym_joints], device=dev)
        self._sym_table = torch.zeros(2, n, c.sym_bins, len(c.sym_joints), device=dev)
        self._sym_seen = torch.zeros(2, n, c.sym_bins, dtype=torch.bool, device=dev)
        self._sym = torch.ones(n, device=dev)
        tol = dict(SYM_TOL_DEG, **c.sym_tol_deg)
        self._sym_tol = torch.tensor([tol[j] for j, _, _ in c.sym_joints], device=dev) if c.sym_deadzone else None
        self._st_cnt = torch.zeros(n, 2, 2, device=dev)
        self._st_frac = torch.zeros(n, 2, device=dev)
        self._st_seen = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._st_prev = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._st_cycle = torch.zeros(n, 2, dtype=torch.bool, device=dev)

    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) and hasattr(self, "_sym_table"):
            self._sym_table[:, env_ids] = 0.0
            self._sym_seen[:, env_ids] = False
            self._sym[env_ids] = 1.0
            self._st_cnt[env_ids] = 0.0
            self._st_frac[env_ids] = 0.0
            self._st_seen[env_ids] = False
            self._st_prev[env_ids] = False
            self._st_cycle[env_ids] = False

    def populate_context(self, ctx):
        super().populate_context(ctx)
        self._update_symmetry(ctx.steering.gait_pct, ctx.steering.gait_pct_valid)
        ctx.steering.gait_symmetry = self._sym
