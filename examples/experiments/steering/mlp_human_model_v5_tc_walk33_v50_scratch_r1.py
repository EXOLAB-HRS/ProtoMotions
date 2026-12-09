# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""First walking teacher on human_model_v5.0 (candidate, 2026-12-09): fixed PD, from scratch, no VIC outputs (VIC comes later).
Run name vic4-tc-walk33-v50-scratch-r1-s<seed>; launcher and record: human-controller output/261209/e12_teacher_v50_prep.

Built on the fixed-PD chain (teacher_se_v1 s3 / s5amp: observations, network, PPO settings); none of its human priors are kept.
Commands are the v4.2 run's (COMMANDS below, compared with its record by the launcher). Rewards: REWARDS below, gates and kernels in
protomotions/envs/control/human_target_steering.py. Arm and head terms are on in both stages (project rule 2026-11-09); the arm
term keeps the name vic_upper_prior but now scores the e10 arm amplitude band and arm timing, not the old Lencioni arm table.

Review r1 (2026-12-09): human_angles and step_width are in stage 1 (the gate already zeroes standing and marching, and stage 1
otherwise had no leg-shape signal); commands start at 0.3 m/s (v4.2: 0.2) so every walking command is gated.
Stage 1 -> 2 when, after epoch 200, steady walking samples have speed ratio > 0.7 and stepping > 0.8 for 20 epochs; the human
target terms then ramp in over 300 epochs. No forced switch: still stage 1 at epoch 3000 = the run stops and counts as failed.

Environment: HC_V50_TARGETS, HC_V50_TARGETS_SHA, HC_V50_LABELS, HC_V50_AMP_CELLS (files pinned by the launcher).
"""
import dataclasses
import os
from pathlib import Path

import examples.experiments.steering.mlp_human_model_v3_c_a7_cadence as _c_a7
import examples.experiments.steering.mlp_human_model_v3_teacher_cadence_v1_r3 as _r3
from examples.experiments.steering import mlp_human_model_v3_teacher_se_v1_s5amp as _base
from examples.experiments.steering.mlp_human_model_v3_teacher_se_v1_s5amp import *  # noqa: F401,F403
from protomotions.envs.context_views import EnvContext
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_steering import HumanTargetSteeringConfig, column_obs, value_reward
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.obs.cadence_label_check import check_cadence_labels
from protomotions.envs.reward_curriculum import ARM_HEAD_TERMS, RewardCurriculumConfig
from protomotions.envs.rewards.locomotion_quality import head_angular_stability

ROBOT = "human_model_v5_0"
FOOT_SENSORS = ["L_Ankle", "L_Toe", "R_Ankle", "R_Toe"]
# Not in the discriminator observation: the pack twists the trunk about twice as much as people do (e11 README section 5).
DISC_DROP = ("Torso", "Spine", "Chest", "Neck", "L_Thorax", "R_Thorax", "L_Shoulder", "R_Shoulder")
RATIO_RANGE, MIN_SPEED, CADENCE_LAW = (0.8, 1.35), 0.3, (0.810, 0.791)
COMMANDS = dict(
    tar_speed_min=0.3, tar_speed_max=1.6, heading_change_steps_min=90, heading_change_steps_max=181, random_heading_probability=0.0,
    standard_heading_change=0.5, standard_speed_change=0.5, stop_probability=0.3, enable_rand_facing=False, fixed_fraction=0.3,
    turn_fraction=0.1, acceleration_min=0.4, acceleration_max=0.8, speed_anchor_targets=(0.4, 1.0, 1.4, 1.6),
    speed_anchor_probability=0.5, acceleration_anchor_targets=(0.4, 0.8), acceleration_anchor_probability=0.7,
    transition_pair_probability=0.0, yaw_rate=0.5, turn_angle_max=1.5707963267948966, full_heading_for_turn=False,
    independent_facing_fraction=0.0, facing_offset_max=None, transition_hold_seconds=1.0, transition_settle_band=0.1,
    transition_settle_max_seconds=2.0, preview_seconds=1.0, acceleration_preview_seconds=0.5,
    nonstop_deceleration_preview_seconds=0.25, reset_speed_from_spawn=True, cadence_ratio_min=RATIO_RANGE[0],
    cadence_ratio_max=RATIO_RANGE[1], cadence_natural_fraction=0.3, cadence_f0_slope=CADENCE_LAW[0],
    cadence_f0_intercept=CADENCE_LAW[1], cadence_min_speed=MIN_SPEED, cadence_intervals=4, phase_swing_window=(0.15, 0.85))

# name: (steering field, weight, stage, reason for the weight)
REWARDS = {
    "speed_tracking": ("ht_speed_tracking", 1.0, 1, "main task; largest single term, linear part pulls a standing policy forward"),
    "cadence_tracking": ("ht_cadence", 0.4, 1, "commanded cadence ratio; v4.2 had 0.6 ungated by speed, now below speed"),
    "cadence_phase_contact": ("ht_clock", 0.1, 1, "gait clock, v4.2 weight"),
    "vic_upper_prior": ("ht_arm", 0.3, 1, "arm amplitude band and timing, v4.2 arm weight (arm rule)"),
    "trunk_posture": ("ht_trunk", 0.3, 1, "same as arms; on from stage 1 because AMP no longer sees the trunk"),
    "human_angles": ("ht_angles", 0.5, 1, "joint and pelvis angles"),
    "human_moments": ("ht_moments", 0.5, 2, "joint moments, equal to the angles"),
    "ground_force": ("ht_ground", 0.4, 2, "GRF and CoP; a little less because moments already depend on them"),
    "knee_landing": ("ht_knee_landing", 0.2, 2, "one number per stride"),
    "step_width": ("ht_step_width", 0.3, 1, "one number per step, raised because the last policy was at twice the human width"),
}
HEADING_WEIGHT, HEAD_WEIGHT = 0.3, 0.15               # both as v4.2 (heading: direction, facing, sideways drift)


def _need(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"v50 recipe: {name} is not set")
    return value


def _labels():
    path = Path(_need("HC_V50_LABELS"))
    _c_a7.LABEL_FILE = _r3.R3_LABEL_FILE = path       # read by the parent recipes at call time, with their pack SHA check
    _r3.RATIO_RANGE = RATIO_RANGE
    return str(path)


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    if robot_cfg.human_model_profile != ROBOT:
        raise RuntimeError(f"v50 recipe needs --robot-name {ROBOT}, got {robot_cfg.human_model_profile}")
    _base.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)
    robot_cfg.contact_bodies = list(FOOT_SENSORS)
    names = list(robot_cfg.kinematic_info.body_names)
    _base.BODY_SETS["v50"] = [i for i, n in enumerate(names) if n not in DISC_DROP]
    if len(_base.BODY_SETS["v50"]) != len(names) - len(DISC_DROP):
        raise RuntimeError("v50 recipe: discriminator body names")
    _base.DISC_BODIES, _base.DISC_HISTORY = "v50", 2


def env_config(robot_cfg, args):
    labels = _labels()
    cfg = _base.env_config(robot_cfg, args)
    kept = {f.name: getattr(cfg.control_components["steering"], f.name) for f in dataclasses.fields(cfg.control_components["steering"])}
    for k in ("_target_", "max_stride_s", "max_pct"):
        kept.pop(k, None)
    kept.update(COMMANDS)
    cfg.control_components["steering"] = HumanTargetSteeringConfig(
        **kept, targets_file=_need("HC_V50_TARGETS"), targets_sha256=_need("HC_V50_TARGETS_SHA"), amp_weight_file=_need("HC_V50_AMP_CELLS"))
    check_cadence_labels(labels, args.motion_file, *CADENCE_LAW, RATIO_RANGE, MIN_SPEED, require_data=True)

    old = cfg.reward_components
    heading, roll = old["heading_rew"], old["head_roll_stability"]
    heading.static_params.update(weight=HEADING_WEIGHT, vel_err_scale=20.0, allow_standing=True, tangent_err_w=1.0)
    roll.static_params["weight"] = HEAD_WEIGHT
    head = list(robot_cfg.kinematic_info.body_names).index("Head")
    cfg.reward_components = {
        "heading_rew": heading, "head_roll_stability": roll,
        "head_angular_stability": MdpComponent(
            compute_func=head_angular_stability, dynamic_vars={"body_ang_vel": EnvContext.current.rigid_body_ang_vel},
            static_params={"body_index": head, "speed_scale": 0.5, "weight": HEAD_WEIGHT}),
        **{name: MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path(field)}, static_params={"weight": w})
           for name, (field, w, _, _) in REWARDS.items()}}
    for key in ("ht_critic", "amp_region"):
        cfg.observation_components[key] = MdpComponent(compute_func=column_obs, dynamic_vars={"value": steering_path(key)})
    cfg.reset_progress_before_controls = True         # command timer fix (default for this body, stated here)
    cfg.reward_curriculum = RewardCurriculumConfig(
        stage2_terms=tuple(n for n, r in REWARDS.items() if r[2] == 2), mode="criterion", min_epoch=200, max_epoch=3000,
        fail_at_max_epoch=True, speed_ratio_min=0.7, stepping_min=0.8, patience=20, ramp_epochs=300, protected_terms=ARM_HEAD_TERMS)
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    labels = _labels()
    cfg = _base.agent_config(robot_cfg, env_cfg, args)
    cfg.reference_obs_components["cadence_cond"].static_params["label_file"] = labels
    m, p = cfg.model, cfg.amp_parameters
    m.critic.in_keys = list(m.critic.in_keys) + ["ht_critic"]
    for module in (m.disc_critic, m.disc_critic.models[0]):      # the style reward now depends on the command
        module.in_keys = list(module.in_keys) + ["steering", "amp_region"]
    m.in_keys = list(m.in_keys) + ["ht_critic", "amp_region"]
    p.region_weight_key = "amp_region"
    p.discriminator_reward_threshold = -1.0                      # discriminator termination off
    p.discriminator_max_cumulative_bad_transitions = 2 ** 30
    if not (p.discriminator_replay_fix and cfg.desync_initial_timeouts):
        raise RuntimeError("v50 recipe: replay fix and desynchronised timeouts must stay on")
    return cfg
