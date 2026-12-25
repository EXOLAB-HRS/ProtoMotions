# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TC4 r1 (2026-12-25). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 (run C2) with exactly ONE addition: reward term thorax_curve,
weight 4.0 (protomotions/envs/control/human_target_thorax.py: thorax against pelvis rotation and thorax tilt against people's mean curves, now,
0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1)); protected, never staged.
Why: C2 passes gait_val_v2 L1-L5 at epoch 850; the thorax family is what is left (2.4-3.2, gate 1.71). Weight: design choice, that of knee_curve and force_curve.
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import steering_fields
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.control.human_target_thorax import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig
from protomotions.envs.mdp_component import MdpComponent

THORAX_CURVE_W, THORAX_CURVE_MIX, THORAX_CURVE_SPAN = 4.0, 0.5, 8.0


def add_thorax_curve(cfg, weight):
    """cfg must already use the knee + force curve steering (its fields are kept)."""
    assert {"knee_curve", "force_curve"} <= set(cfg.reward_components) and "thorax_curve" not in cfg.reward_components
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig(
        **steering_fields(cfg), thorax_curve_linear_mix=THORAX_CURVE_MIX, thorax_curve_span=THORAX_CURVE_SPAN)
    cfg.reward_components["thorax_curve"] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_thorax_curve")},
                                                         static_params={"weight": weight})
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + ("thorax_curve",))
    return cfg


def env_config(robot_cfg, args):
    return add_thorax_curve(_p.env_config(robot_cfg, args), THORAX_CURVE_W)
