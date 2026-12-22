# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS3 r1 (2026-12-22, human-plant-v2 output/261223/e01_teacher_v54_gv2t_focus3). Candidate, no version name. Fine-tune from
epoch_850 of the gv2t_focus2_chainamp_noarm_r1 run (SHA-256 1940278d...).
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_noarm_gp20_r1 (every term, weight and setting) with:
  1. four protected terms (protomotions/envs/control/human_target_focus3.py, 0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1)):
       pushoff_focus   1.5  propulsion peak, ankle A2, knee K4, stance %                              (z of ht_sagittal)
       upper3_focus    1.5  thorax rotation range in the lab, elbow flexion mean, arm - contralateral hip lag
       impedance_focus 1.0  hip / knee quasi-stiffness, swing knee peak
       frontal_shape   1.0  shoulder abduction and thorax obliquity against the human curve now, shoulder abduction range
     Weights: design choice. Targets: HC_FOCUS3_TARGETS (people exposed in the validator's default declaration only).
  2. discriminator, disc critic and all normalisers KEPT from the parent (FRESH_DISCRIMINATOR False; same 97 inputs, same AMASS pack).
Why: these gait_val_v2 rows are out in the parent and no reward reads them (or only with 1 / 10 of a term's weight).
Advantage stream balance off (gv2t_focus3_ampbal_r1 = this recipe with it on).
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_noarm_gp20_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_noarm_gp20_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import need, steering_fields
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_focus3 import FOCUS3, HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

FOCUS3_WEIGHTS = {"pushoff_focus": 1.5, "upper3_focus": 1.5, "impedance_focus": 1.0, "frontal_shape": 1.0}
FOCUS3_SPAN, FOCUS3_MIX = 8.0, 0.5
FRESH_DISCRIMINATOR = False


def add_focus3(cfg):
    assert set(FOCUS3_WEIGHTS) == set(FOCUS3), FOCUS3_WEIGHTS
    kept = steering_fields(cfg)
    kept.update(focus3_targets_file=need("HC_FOCUS3_TARGETS"), focus3_targets_sha256=need("HC_FOCUS3_TARGETS_SHA"),
                focus3_linear_mix=FOCUS3_MIX, focus3_span=FOCUS3_SPAN)
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig(**kept)
    for k, w in FOCUS3_WEIGHTS.items():
        assert k not in cfg.reward_components, k
        cfg.reward_components[k] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_" + k)},
                                                static_params={"weight": w})
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum,
                                                protected_terms=tuple(cfg.reward_curriculum.protected_terms) + tuple(FOCUS3_WEIGHTS))
    return cfg


def env_config(robot_cfg, args):
    return add_focus3(_p.env_config(robot_cfg, args))
