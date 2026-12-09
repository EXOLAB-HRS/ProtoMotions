# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v5.0 fine-tune for seed 3102 (candidate, 2026-12-10): ONE change, a left-right symmetry reward (ablation: symmetry).
Run vic4-tc-walk33-v50-from-s3102last-sym03-r1-s3102, from vic4-tc-walk33-v50-scratch-r1-s3102 last.ckpt, ~60M transitions.

Parent at training time (epoch ~2370): hip left-right difference 12.6-13.7 deg (s3101 2.8 deg); the scratch recipe has no symmetry term.
No mirror-symmetry loss (Yu et al. 2018) exists in this code base, so the existing v4.x reward is used unchanged in form and weight:
  gait_symmetry 0.3 = mean over legs of exp(-1/2 mean_j e_j^2), e_j = relu(|s_j q_side,j - T_other,j(pct)| - tol_j) / sigma_j,
  times exp(-1/2 (relu(|st_L - st_R| - 3.73) / 2)^2) (stance %); T_other = running table of the other leg over its gait percent,
  tol_j = human p95 of the per-subject mean |L - R| (WBDS Fukuchi 2018, Van Criekinge 2023; gait_symmetry.SYM_TOL_DEG).
  Joints: v4.2's 6 leg + 3 arm DOFs with the v5.0 elbow Elbow_y (human_target_sym.V50_SYM_JOINTS). Everything else = scratch r1.
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_ft_common import finetune_curriculum
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_scratch_r1 import *  # noqa: F401,F403
from protomotions.envs.control.gait_symmetry import GAIT_SYMMETRY, gait_symmetry_reward
from protomotions.envs.control.human_target_sym import HumanTargetSymSteeringConfig
from protomotions.envs.mdp_component import MdpComponent

SYM_WEIGHT = 0.3                                            # v4.x value (abd_sym r1, v4.2 scratch staged)


def env_config(robot_cfg, args):
    cfg = _v50.env_config(robot_cfg, args)
    old = cfg.control_components["steering"]
    kept = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.name != "_target_"}
    cfg.control_components["steering"] = HumanTargetSymSteeringConfig(**kept)
    cfg.reward_components["gait_symmetry"] = MdpComponent(
        compute_func=gait_symmetry_reward, dynamic_vars={"value": GAIT_SYMMETRY}, static_params={"weight": SYM_WEIGHT})
    cfg.reward_curriculum = finetune_curriculum(cfg.reward_curriculum)
    return cfg
