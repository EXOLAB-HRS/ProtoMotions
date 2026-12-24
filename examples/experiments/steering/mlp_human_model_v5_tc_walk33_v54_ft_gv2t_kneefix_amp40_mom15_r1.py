# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 MOM15 r1 (2026-12-24). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 with exactly
ONE change: reward weight human_moments 0.5 -> 1.5 (stride curves of the joint moments vs people; same score, targets and protection).
Why: every gait_val_v2 run so far fails L3 (ankle and knee power families). human_moments is 1.6 % of the reward received at the end of kneefix_amp40
s3202 (0.23 of 14.3) and its raw score hardly moves in training (first -> last 5 % of the run: 0.43 -> 0.46; kneefix_amp20 s3203 0.43 -> 0.44).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 as _a40
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 import *  # noqa: F401,F403

HUMAN_MOMENTS_W = 1.5


def env_config(robot_cfg, args):
    cfg = _a40.env_config(robot_cfg, args)
    cfg.reward_components["human_moments"].static_params["weight"] = HUMAN_MOMENTS_W
    return cfg
