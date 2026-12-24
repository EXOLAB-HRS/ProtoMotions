# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 KL3 MOM15 r1 (2026-12-24). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_kl3_r1 with
exactly ONE change: reward weight human_moments 0.5 -> 1.5 (stride curves of the joint moments vs people; same score, targets and protection).
Why: every gait_val_v2 run so far fails L3 (ankle and knee power families) and human_moments is only 1.6 % of the reward received (kneefix_amp40
s3202). Built on kl3 (knee_landing_focus 3.0) instead of amp40 because the other server reports that kl3 s3204 passes L1 L2 L4 L6 at e700, e850 and
last (12-24, reported by the user, rows not seen here yet). Control = kl3 with the same seed.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_kl3_r1 as _kl3
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_kl3_r1 import *  # noqa: F401,F403

HUMAN_MOMENTS_W = 1.5


def env_config(robot_cfg, args):
    cfg = _kl3.env_config(robot_cfg, args)
    cfg.reward_components["human_moments"].static_params["weight"] = HUMAN_MOMENTS_W
    return cfg
