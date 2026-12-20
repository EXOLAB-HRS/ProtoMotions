# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""WSUF (2026-12-21, run ft-posesymvicAB-to-wsref-upfr-r1; human-plant-v2 output/261220/e13_workshop_motion_reference). Candidate.
= WS (mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1: workshop AMP pack, whole-body discriminator, ws_pose_track 4.0) + the
human-data gap terms of VUF (mlp_human_model_v5_tc_walk33_v54_ft_vicab_upperfrontal_r1): upper_targets 1.6 (VC people, e09) and
frontal_targets 1.6 (e10 design people), both protected. Steering HumanTargetWsPoseUpperFrontalVicSteering.
Where both a human target and the workshop table speak (pelvis / thorax rotation ranges of upper_targets, hip adduction / rotation of
frontal_targets vs Hip_z in ws_pose_track), the human terms are kept at their VUF weights; ws_pose_track still excludes the WBDS DOFs.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_upper_r1 as _u
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1 as _ws
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_upper_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1 import (VIC, WS_WEIGHT, WS_DOFS,  # noqa: F401
                                                                                             VIC_REWARDS, S_LOGSTD)
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import add_frontal_reward, add_vic_cont, frontal_fields
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 as _b
from protomotions.envs.control.human_target_wsref import HumanTargetWsPoseUpperFrontalVicSteeringConfig


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    _ws.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = add_frontal_reward(_u.env_config(robot_cfg, args))
    return _ws.add_ws_reward(add_vic_cont(cfg, HumanTargetWsPoseUpperFrontalVicSteeringConfig, {**frontal_fields(), **_ws.ws_fields()}))


def agent_config(robot_cfg, env_cfg, args):
    return _b.vic_actor(_u.agent_config(robot_cfg, env_cfg, args), robot_cfg)
