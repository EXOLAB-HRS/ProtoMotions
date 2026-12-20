# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""VF (2026-12-20, run ft-posesymvicAB-to-frontal-r1; human-plant-v2 output/261220/e10_teacher_v54_gap_runs). Parent: run A + B
(mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1) last.ckpt. = A + B with ONE change, "per-stride frontal / transverse and
landing-peak human targets": frontal_targets 1.6 (protomotions/envs/control/human_target_vicgap.py, HumanTargetFrontalSteering):
pelvis obliquity and rotation ranges, hip adduction range and mean, hip internal rotation mean, vertical GRF first peak, each per
stride with the validator's definitions (10 Hz periodic low-pass), against the e10 design people (18-64 y, overground, 0.8 / 1.0 /
1.4 m/s; e10 data/frontal_targets_design_r1.npz, HC_FRONTAL_TARGETS), score 0.5 kernel + 0.5 linear (span 16 SD), protected.
Not in it: speed tracking (diagnosis: at the A + B error 0.03-0.06 m/s its Gaussian half still has slope 3-4 per m/s; not flat),
stance / swing symmetry (A + B -3 % stance L - R, within people). VIC continues at the parent's end state. Everything else = A + B.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 as _a
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1 as _ab
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 as _b
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import (VIC_CONT, VIC_REWARDS, S_LOGSTD,  # noqa: F401
                                                                                         add_frontal_reward, add_vic_cont,
                                                                                         frontal_fields)
from protomotions.envs.control.human_target_vicgap import HumanTargetFrontalVicSteeringConfig

VIC = VIC_CONT


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _ab.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = add_frontal_reward(_a.env_config(robot_cfg, args))
    return add_vic_cont(cfg, HumanTargetFrontalVicSteeringConfig, frontal_fields())


def agent_config(robot_cfg, env_cfg, args):
    return _b.vic_actor(_a.agent_config(robot_cfg, env_cfg, args), robot_cfg)
