# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 HD r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 (run C2, same rewards) with exactly ONE change: on reset the commanded direction starts at the heading of
the spawned body (ContinuousSteeringConfig.reset_heading_from_spawn) instead of the world x axis.
Why: the pack faces -x in 74 % of the sampled start frames (sampling weights), so most 10 s training episodes began with a command to turn by about
180 deg at once; commands inside an episode turn at 0.5 rad/s at most, and the gait validation always starts facing the commanded direction.
Inference configs keep the option off: the rollout scripts set the commanded heading themselves.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 import *  # noqa: F401,F403


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    cfg.control_components["steering"].reset_heading_from_spawn = True
    return cfg


def apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args):
    _p.apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args)
    if env_cfg is not None:
        env_cfg.control_components["steering"].reset_heading_from_spawn = False
