# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TC4 AC4 r1 (2026-12-25). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_r1 (run D1) with exactly ONE addition: reward term ankle_curve,
weight 4.0 (protomotions/envs/control/human_target_ankle.py: ankle angle and net ankle moment against people's mean curves, now, absolute,
0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1)); protected, never staged.
Why: at 1.0 m/s the ankle moment is people's but the ankle angle is late (60 % of the stride: +5.9 deg, people -2.7), so the ankle power peak is
1.43 W/kg (2.47 +- 0.57). Weight: design choice, that of knee_curve, force_curve and thorax_curve.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_ac4_r1 import (  # noqa: F401
    ANKLE_CURVE_MIX, ANKLE_CURVE_SPAN, ANKLE_CURVE_W, add_ankle_curve)
from protomotions.envs.control.human_target_ankle import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxAnkleVicSteeringConfig


def env_config(robot_cfg, args):
    return add_ankle_curve(_p.env_config(robot_cfg, args), ANKLE_CURVE_W, HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxAnkleVicSteeringConfig)
