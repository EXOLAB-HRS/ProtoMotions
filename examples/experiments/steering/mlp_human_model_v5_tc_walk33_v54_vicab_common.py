# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Shared parts of the continuations of run A + B (2026-12-20, human-plant-v2 output/261220/e10_teacher_v54_gap_runs).
Parent: ft-v54teacher-to-posesym-vic-r1-s3202 last.ckpt (epoch 1525, SHA 6ac3232e..., 79 actor outputs; env state
vic_schedule alpha 1, beta 0, steps 51200). Not a recipe (no env_config).

VIC_CONT = the A + B VIC dict (mlp_human_model_v5_tc_walk33_v54_ft_vic_r1.VIC) with the schedule ENDED: alpha_init 1, beta_init 0,
schedule False, so the continuation starts and stays at the parent's final law (no re-ramp from fixed PD) whether or not the
env checkpoint's vic_schedule is restored (it holds the same values). Evaluation stays HC_VIC_FIXED=1,0.
FRONTAL = the frontal_targets settings (protomotions/envs/control/human_target_vicgap.py): weight 1.6 (= posture_means and
upper_targets; design choice, no literature value), mix 0.5, span 16, target file pinned by HC_FRONTAL_TARGETS(_SHA).
"""
import dataclasses
import os

from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 import VIC, VIC_REWARDS, S_LOGSTD  # noqa: F401
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

VIC_CONT = dict(VIC, alpha_init=1.0, beta_init=0.0, schedule=False)
FRONTAL_WEIGHT = 1.6
FRONTAL_SPAN = 16.0


def need(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"v54 A+B continuation recipe: {name} is not set")
    return value


def steering_fields(cfg):
    old = cfg.control_components["steering"]
    return {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.name != "_target_"}


def frontal_fields():
    return dict(frontal_targets_file=need("HC_FRONTAL_TARGETS"), frontal_targets_sha256=need("HC_FRONTAL_TARGETS_SHA"),
                frontal_linear_mix=0.5, frontal_span=FRONTAL_SPAN, frontal_lowpass_hz=10.0)


def add_frontal_reward(cfg):
    cfg.reward_components["frontal_targets"] = MdpComponent(
        compute_func=value_reward, dynamic_vars={"value": steering_path("ht_frontal")}, static_params={"weight": FRONTAL_WEIGHT})
    cfg.reward_curriculum = dataclasses.replace(
        cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + ("frontal_targets",))
    return cfg


def add_vic_cont(cfg, config_class, extra=None):
    """Steering -> its VIC class with every teacher field kept, VIC_CONT and extra fields; the two VIC rewards (A + B weights)."""
    kept = steering_fields(cfg)
    kept.update(VIC_CONT)
    kept.update(extra or {})
    cfg.control_components["steering"] = config_class(**kept)
    for name, (func, path, weight) in VIC_REWARDS.items():
        assert name not in cfg.reward_components, name
        cfg.reward_components[name] = MdpComponent(compute_func=func, dynamic_vars={"value": path}, static_params={"weight": weight})
    return cfg
