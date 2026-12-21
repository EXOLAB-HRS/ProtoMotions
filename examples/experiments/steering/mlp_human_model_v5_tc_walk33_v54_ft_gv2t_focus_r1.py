# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS r1 (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 (every gv2t term, weight and setting unchanged) + three focus terms, all protected:
    knee_landing_focus 1.0  (knee_loading_peak, knee_at_landing of ht_sagittal)
    head_focus         1.0  (head_pitch_rom, head_roll_rom of ht_upper)
    thorax_focus       0.6  (thorax_tilt_rom, thorax_lean_mean of ht_upper)
  score per feature 0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1) on the parent term's z (protomotions/envs/control/human_target_focus.py).
Why: after ~640 epochs of gv2t (jobs 10432 / 10433) head pitch range ~26 deg (people ~5), thorax tilt range 10-12 (~3), knee
loading peak ~-2 (13-19) and knee at landing ~-3 (~4-7) hardly moved; one SD inside the parent terms is worth w / F x 0.5 / 16
(~0.007 for sagittal); in a focus term it is w / 2 x 0.5 / 8 (0.031 knee / head, 0.019 thorax). Weights: design choice.
Steering class HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering (= the gv2t class + HumanTargetFocusSteering).
Task 0.6 / AMP 0.4 unchanged (the task weight sum grows 14.33 -> 16.93). AMP pack = the launcher's V50_MOTION (ws_pack here;
..._gv2t_focus_amass_r1 = AMASS). ARM_SHIFT_SCHEDULE None = the ws344 adapter arm shift unchanged (gv2t_focus_noshift_r1 ramps it).
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 as _g
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import steering_fields
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_focus import FOCUS, HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

FOCUS_WEIGHTS = {"knee_landing_focus": 1.0, "head_focus": 1.0, "thorax_focus": 0.6}
FOCUS_SPAN, FOCUS_MIX = 8.0, 0.5
ARM_SHIFT_SCHEDULE = None                                         # env steps of the arm-shift ramp 1 -> 0 (None = unchanged)
MOTION_TAG = "ws_pack_v54"


def add_focus(cfg, arm_shift_schedule=None):
    assert set(FOCUS_WEIGHTS) == set(FOCUS), FOCUS_WEIGHTS
    kept = steering_fields(cfg)
    kept.update(focus_span=FOCUS_SPAN, focus_linear_mix=FOCUS_MIX)
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig(**kept)
    for k, w in FOCUS_WEIGHTS.items():
        assert k not in cfg.reward_components, k
        cfg.reward_components[k] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_" + k)},
                                                static_params={"weight": w})
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum,
                                                protected_terms=tuple(cfg.reward_curriculum.protected_terms) + tuple(FOCUS_WEIGHTS))
    if arm_shift_schedule is not None:
        cfg.action_config = {**cfg.action_config, "ws_arm_shift_scale_schedule": int(arm_shift_schedule)}
    return cfg


def env_config(robot_cfg, args):
    return add_focus(_g.env_config(robot_cfg, args), ARM_SHIFT_SCHEDULE)
