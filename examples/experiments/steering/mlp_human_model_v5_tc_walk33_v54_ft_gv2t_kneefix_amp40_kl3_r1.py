# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 KL3 r1 (2026-12-23). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 with exactly
ONE change: reward weight knee_landing_focus 1.0 -> 3.0 (knee_loading_peak, knee_at_landing; same score, targets and protection).
Why: with the knee stiffness restored the stance knee still averages -1.4 to -2.2 deg and knee_loading_peak -2.3 to +0.4 deg (people 13) after
~220 epochs of kneefix; the policy can now act on the knee, but one SD of these features is worth only 0.031 reward (0.094 at 3.0).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 as _a40
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 import *  # noqa: F401,F403

KNEE_LANDING_FOCUS_W = 3.0


def env_config(robot_cfg, args):
    cfg = _a40.env_config(robot_cfg, args)
    cfg.reward_components["knee_landing_focus"].static_params["weight"] = KNEE_LANDING_FOCUS_W
    return cfg
