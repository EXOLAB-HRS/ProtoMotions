# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""VUF (2026-12-20, run ft-posesymvicAB-to-upperfrontal-r1, second round; human-plant-v2 output/261220/e10_teacher_v54_gap_runs).
Parent: run A + B last.ckpt. = VU + VF: upper_targets 1.6 (e09 term) and frontal_targets 1.6 (human_target_vicgap.py), both
protected, steering HumanTargetUpperFrontalVicSteering. pelvis rotation is in both terms (upper: thorax-pelvis and pelvis
rotation ranges, VC design people, ln-range z; frontal: pelvis rotation range, e10 design people of all three data sets, linear z):
the two targets differ (VC 1.0 m/s vs pooled design people) by the values in the e10 README. VIC continues at the end state.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1 as _ab
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_upper_r1 as _u
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 as _b
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_upper_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import (VIC_CONT, VIC_REWARDS, S_LOGSTD,  # noqa: F401
                                                                                         add_frontal_reward, add_vic_cont,
                                                                                         frontal_fields)
from protomotions.envs.control.human_target_vicgap import HumanTargetUpperFrontalVicSteeringConfig

VIC = VIC_CONT


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _ab.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = add_frontal_reward(_u.env_config(robot_cfg, args))
    return add_vic_cont(cfg, HumanTargetUpperFrontalVicSteeringConfig, frontal_fields())


def agent_config(robot_cfg, env_cfg, args):
    return _b.vic_actor(_u.agent_config(robot_cfg, env_cfg, args), robot_cfg)
