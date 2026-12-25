# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 AC4 r1 (2026-12-25). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 (run C2) with exactly ONE addition: reward term ankle_curve,
weight 4.0 (protomotions/envs/control/human_target_ankle.py: ankle angle and net ankle moment against people's mean curves, now, absolute,
0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1)); protected, never staged.
Why: at 1.0 m/s the ankle moment is people's but the ankle angle is late (60 % of the stride: +5.9 deg, people -2.7), so the ankle power peak is
1.43 W/kg (2.47 +- 0.57). Weight: design choice, that of knee_curve, force_curve and thorax_curve.
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import steering_fields
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_ankle import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceAnkleVicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

ANKLE_CURVE_W, ANKLE_CURVE_MIX, ANKLE_CURVE_SPAN = 4.0, 0.5, 8.0


def add_ankle_curve(cfg, weight, steering=None):
    """cfg must already use the knee + force curve steering (its fields are kept); steering: config class with the ankle term."""
    assert {"knee_curve", "force_curve"} <= set(cfg.reward_components) and "ankle_curve" not in cfg.reward_components
    steering = steering or HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceAnkleVicSteeringConfig
    cfg.control_components["steering"] = steering(**steering_fields(cfg), ankle_curve_linear_mix=ANKLE_CURVE_MIX, ankle_curve_span=ANKLE_CURVE_SPAN)
    cfg.reward_components["ankle_curve"] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_ankle_curve")},
                                                        static_params={"weight": weight})
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + ("ankle_curve",))
    return cfg


def env_config(robot_cfg, args):
    return add_ankle_curve(_p.env_config(robot_cfg, args), ANKLE_CURVE_W)
