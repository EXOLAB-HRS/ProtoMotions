# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""human_model_v5.4 (joint_plant_v5.4) posture + symmetry continuation (2026-12-20, run A; human-plant-v2
output/261220/e01_teacher_v54_posture_vic). Parent: the v5.4 teacher (ft-v52r3-to-v54-nolag-teacher-r1-s3202, last.ckpt).
= mlp_human_model_v5_tc_walk33_v54_ft_r1 with TWO changes (user request 12-20: posture correction incl. left-right asymmetry):

1. posture_means weight 0.8 -> 1.6 (0.4 per signal instead of 0.2). Why: with 0.8 the parent still walks with pelvis tilt 18 deg
   (WBDS 8 +- 4) and hip peak flexion 51 deg at 1.0 m/s (33 +- 6) in gait_val_v1 (human-plant-v2 output/261219/e01_gait_val_v1).
   Doubling is a design choice (no literature value exists for a reward weight); the form is the v5.1 r2 term unchanged.
2. gait_symmetry 0.3 (form and weight of the v4.x / v5.0 sym03 recipe, mlp_human_model_v5_tc_walk33_v50_ft_sym03_r1: tolerances
   = human p95 of per-subject |L - R|, WBDS Fukuchi 2018 and Van Criekinge 2023). Why: parent stance-fraction L-R difference
   -12 % (human 0 +- 1.6) and 46 L4 rows outside the human 95 % band.
Everything else (rewards, AMP, commands, curriculum at stage 2 from epoch 0) is v54_ft_r1.
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_r1 as _ft
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_r1 import *  # noqa: F401,F403
from protomotions.envs.control.gait_symmetry import GAIT_SYMMETRY, gait_symmetry_reward
from protomotions.envs.control.human_target_sym import HumanTargetSymSteeringConfig
from protomotions.envs.mdp_component import MdpComponent

POSTURE_WEIGHT = 1.6
SYM_WEIGHT = 0.3                                            # v4.x value (abd_sym r1, v4.2 scratch staged, v5.0 sym03)


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _ft.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = _ft.env_config(robot_cfg, args)
    old = cfg.control_components["steering"]
    kept = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.name != "_target_"}
    cfg.control_components["steering"] = HumanTargetSymSteeringConfig(**kept)
    cfg.reward_components["posture_means"].static_params["weight"] = POSTURE_WEIGHT
    cfg.reward_components["gait_symmetry"] = MdpComponent(
        compute_func=gait_symmetry_reward, dynamic_vars={"value": GAIT_SYMMETRY}, static_params={"weight": SYM_WEIGHT})
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    return _ft.agent_config(robot_cfg, env_cfg, args)
