# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""VU (2026-12-20, run ft-posesymvicAB-to-upper-r1; human-plant-v2 output/261220/e10_teacher_v54_gap_runs). Parent: run A + B
(mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1) last.ckpt. = A + B with ONE change: upper_targets 1.6, the e09 term
(mlp_human_model_v5_tc_walk33_v54_ft_upper_r1, protomotions/envs/control/human_target_upper.py) unchanged in form, weight,
span 16, target file (HC_UPPER_TARGETS) and protection. Steering HumanTargetUpperVicSteering (human_target_vicgap.py).
VIC continues at the parent's end state (VIC_CONT: alpha 1, beta 0, schedule off). Everything else = A + B.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1 as _ab
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_upper_r1 as _u
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 as _b
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_upper_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import VIC_CONT, VIC_REWARDS, S_LOGSTD, add_vic_cont  # noqa: F401
from protomotions.envs.control.human_target_vicgap import HumanTargetUpperVicSteeringConfig

VIC = VIC_CONT                                                    # the launcher checks the steering against the recipe's VIC


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _ab.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    return add_vic_cont(_u.env_config(robot_cfg, args), HumanTargetUpperVicSteeringConfig)


def agent_config(robot_cfg, env_cfg, args):
    return _b.vic_actor(_u.agent_config(robot_cfg, env_cfg, args), robot_cfg)
