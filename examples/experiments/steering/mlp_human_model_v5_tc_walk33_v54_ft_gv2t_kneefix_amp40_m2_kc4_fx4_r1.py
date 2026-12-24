# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 r1 (2026-12-25). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_r1 (run K4)
with exactly ONE addition: reward term force_curve, weight 4.0 (protomotions/envs/control/human_target_force.py: each leg's fore-aft ground force
against people's mean curve, now, 0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1)); protected, never staged.
Why: every run brakes and pushes too little (propulsion peak about 4 SD low at every speed) and carries the body over a straight knee with the hip;
the only term that reads the curve is flat at 4 SD (human_target_force.py). Weight: design choice, the weight of knee_curve.
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import steering_fields
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_force import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

FORCE_CURVE_W, FORCE_CURVE_MIX, FORCE_CURVE_SPAN = 4.0, 0.5, 8.0


def add_force_curve(cfg, weight):
    """cfg must already use the knee curve steering (its fields are kept)."""
    assert "knee_curve" in cfg.reward_components and "force_curve" not in cfg.reward_components
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig(
        **steering_fields(cfg), force_curve_linear_mix=FORCE_CURVE_MIX, force_curve_span=FORCE_CURVE_SPAN)
    cfg.reward_components["force_curve"] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_force_curve")},
                                                        static_params={"weight": weight})
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + ("force_curve",))
    return cfg


def env_config(robot_cfg, args):
    return add_force_curve(_p.env_config(robot_cfg, args), FORCE_CURVE_W)
