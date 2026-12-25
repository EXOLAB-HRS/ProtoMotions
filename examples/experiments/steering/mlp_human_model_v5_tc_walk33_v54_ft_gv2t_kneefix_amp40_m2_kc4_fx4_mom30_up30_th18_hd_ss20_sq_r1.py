# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 HD SS20 SQ r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_r1 with exactly ONE change: while the command is to stand, the term
force_curve (weight 4.0, unchanged) scores quiet standing instead of paying a constant 1 (human_target_force.py, force_curve_stand_score).
Why: all gated terms pay 1 under a stand command, and the policies then step in place about 2 times per second, at the start and after a stop
(run C2 seed 3203 epoch 850 and run E2 last, 64 of 64 rollouts each). No walking reward and no weight changes.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_r1 import *  # noqa: F401,F403


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    cfg.control_components["steering"].force_curve_stand_score = True
    return cfg
