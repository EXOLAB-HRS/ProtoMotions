# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""human_model_v5.4 (joint_plant_v5.4) run A + B (2026-12-20; human-plant-v2 output/261220/e01_teacher_v54_posture_vic): the
posture / symmetry recipe of run A (mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1: posture_means 1.6, gait_symmetry 0.3) with the
variable impedance of run B (mlp_human_model_v5_tc_walk33_v54_ft_vic_r1: VIC law, schedule, VIC rewards, 79 actor outputs), nothing
else. The steering is HumanTargetSymVicSteering (symmetry + human targets + VIC). Same parent and launcher fork as run B.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 as _a
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 as _b
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 import VIC, VIC_REWARDS, S_LOGSTD  # noqa: F401
from protomotions.envs.control.human_target_vic import HumanTargetSymVicSteeringConfig


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _a.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    return _b.add_vic(_a.env_config(robot_cfg, args), HumanTargetSymVicSteeringConfig)


def agent_config(robot_cfg, env_cfg, args):
    return _b.vic_actor(_a.agent_config(robot_cfg, env_cfg, args), robot_cfg)
