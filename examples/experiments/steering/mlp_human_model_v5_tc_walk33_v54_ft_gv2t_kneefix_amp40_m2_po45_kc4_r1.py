# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 PO45 KC4 r1 (2026-12-25). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_r1
(run P1: M2 + pushoff_focus 4.5) with exactly ONE addition: reward term knee_curve, weight 4.0, as in the m2_kc4 recipe (run K4).
The two single changes of the first round together; controls = P1 and K4 with the same seed.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_r1 import KNEE_CURVE_MIX, KNEE_CURVE_SPAN, KNEE_CURVE_W, add_knee_curve  # noqa: F401


def env_config(robot_cfg, args):
    return add_knee_curve(_p.env_config(robot_cfg, args), KNEE_CURVE_W)
