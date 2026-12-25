# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TC2 r1 (2026-12-25). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 (run C2) with exactly ONE addition: reward term thorax_curve,
weight 2.0 (D1 used 4.0; same term, mix, span and protection as th18_tc4_r1).
Why: 4.0 brought the thorax family to 0.65-0.84 (gate 1.71), further than needed, while knee power, ankle power and hip quasi-stiffness got worse than in C2.
Weight: design choice, half of D1's.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_r1 import THORAX_CURVE_MIX, THORAX_CURVE_SPAN, add_thorax_curve  # noqa: F401

THORAX_CURVE_W = 2.0


def env_config(robot_cfg, args):
    return add_thorax_curve(_p.env_config(robot_cfg, args), THORAX_CURVE_W)
