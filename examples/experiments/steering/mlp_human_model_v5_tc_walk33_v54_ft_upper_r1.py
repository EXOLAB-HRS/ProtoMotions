# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""human_model_v5.4 (joint_plant_v5.4) upper-body human targets (2026-12-20, run ft-posesymA-to-upper-r1; human-plant-v2
output/261220/e09_teacher_v54_upper_body). Parent: run A ft-v54teacher-to-posesym-r1-s3202 last.ckpt (epoch 1525,
SHA 19417b14...). = mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 with ONE change, "upper-body human targets":

1. upper_targets 1.6 (new, protomotions/envs/control/human_target_upper.py): per-stride thorax lean (lab), thorax tilt /
   obliquity ranges, thorax-pelvis and pelvis axial rotation ranges, head pitch and roll ranges (NOT the head
   pitch mean: its human zero is the head-band marker frame, an offset of unknown size), and per arm
   (ipsi to the stride) shoulder flexion and abduction means relative to the CHEST, elbow range, arm-leg lag and the
   instantaneous shoulder flexion shape, each against the VC design people (18-64 y, 1.0 / 1.4 m/s bands; e09
   data/upper_targets_vc_design_r2.npz; the validator's held-out VC people are not used). Score form = posture_means
   (0.5 kernel + 0.5 linear) with the linear span 16 SD instead of 4 so the parent's values (|z| up to 12.4) keep a slope.
   Weight 1.6 = posture_means (design choice: the same weight as the lower-body stride-mean term; no literature value).
   Protected (on in every stage) like the other arm / head terms.
gait_symmetry is NOT changed (review 12-20: adding Shoulder_x there would be a second change and would scale the whole
   symmetry term by ~0.68 until the arms even out; the per-side shoulder abduction mean in upper_targets already penalises
   each arm absolutely). SHOULDER_X_SYM / SHOULDER_X_TOL below are kept as unused constants for a later single-change run.
Not changed: every other reward and weight (lower-body task terms, posture_means 1.6, vic_upper_prior, trunk_posture,
elbow_flexion, head terms), AMP (discriminator bodies stay without Torso / Spine / Chest / Thorax / Shoulder: the AMASS pack
twists the thorax against the pelvis about twice as much as people, human-controller output/261210/e06_amass_upper_body),
commands, critic inputs (the stride-held upper features are not added to ht_critic: the parent's critic input size is kept).
Reward weights are not renormalised (as in the posesym recipe, which added 0.8 + 0.3).

Environment: HC_UPPER_TARGETS, HC_UPPER_TARGETS_SHA (launcher pins the file) + the v50 variables.
"""
import dataclasses
import os

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 as _ps
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 import *  # noqa: F401,F403
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.control.human_target_upper import HumanTargetUpperSteeringConfig
from protomotions.envs.mdp_component import MdpComponent

UPPER_WEIGHT = 1.6
UPPER_SPAN = 16.0
SHOULDER_X_SYM = ("Shoulder_x", -1.0, 18.0)
SHOULDER_X_TOL = 7.7


def _need(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"v54 upper recipe: {name} is not set")
    return value


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _ps.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = _ps.env_config(robot_cfg, args)
    old = cfg.control_components["steering"]
    kept = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.name != "_target_"}
    cfg.control_components["steering"] = HumanTargetUpperSteeringConfig(
        **kept, upper_targets_file=_need("HC_UPPER_TARGETS"), upper_targets_sha256=_need("HC_UPPER_TARGETS_SHA"),
        upper_linear_mix=0.5, upper_span=UPPER_SPAN, upper_shape=True)
    cfg.reward_components["upper_targets"] = MdpComponent(
        compute_func=value_reward, dynamic_vars={"value": steering_path("ht_upper")}, static_params={"weight": UPPER_WEIGHT})
    cfg.reward_curriculum = dataclasses.replace(
        cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + ("upper_targets",))
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    return _ps.agent_config(robot_cfg, env_cfg, args)
