# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 PO45 KC4 FX4 r1 (2026-12-25). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_kc4_r1
with exactly ONE addition: reward term force_curve, weight 4.0, as in the m2_kc4_fx4 recipe. Control = m2_po45_kc4 with the same seed.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_kc4_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_kc4_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_r1 import FORCE_CURVE_MIX, FORCE_CURVE_SPAN, FORCE_CURVE_W, add_force_curve  # noqa: F401


def env_config(robot_cfg, args):
    return add_force_curve(_p.env_config(robot_cfg, args), FORCE_CURVE_W)
