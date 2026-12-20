# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""human_model_v5.4 (joint_plant_v5.4) walking teacher + variable impedance, warm start (2026-12-20, run B; human-plant-v2
output/261220/e01_teacher_v54_posture_vic, launcher scripts/vic/teacher_v54p_vic.py). Candidate, no version name.
Parent: the fixed-PD v5.4 teacher ft-v52r3-to-v54-nolag-teacher-r1-s3202 last.ckpt (59 outputs); the launcher appends 20 actor
outputs with zero weights and biases (s = b = 0) and keeps critic and discriminator.

= mlp_human_model_v5_tc_walk33_v54_ft_r1 (every reward, command, AMP and curriculum setting) with ONE change: the steering is
HumanTargetVicSteering (protomotions/envs/control/human_target_vic.py), i.e. the vic_tc_v4 law on the 10 leg joints
(Hip_y, Knee_y, Ankle_y, Hip_x, Subtalar_x per side). Contract: human-controller docs_ghlee/send/261216_hris_controller_context.md
section 2.2 (59 joint targets + 20 impedance channels; ln k = ln k_c(phi) + H(phi) s, tau_ff = LP(0.33 tau_max b); fixed-PD teacher
first, VIC learned from that frozen start).

VIC settings (VIC below), each from an existing run or the contract:
- law / phase blend / passive part / late-stance ankle / floor / prior scale / SEE series k / activation filter / frontal human
  ranges: the v4.2 VIC teacher vic4-tc-walk33-v42-scratch-staged-r1 (human-controller output/261208/e09_teacher_v42_server,
  check_...-s3011.json steering), the latest VIC teacher that trained. Its v4_band_margin 1.0 is the contract's H = human range.
- tau_res_scale 0.33: the contract (v4.2 run used 1.0, the ff100 candidate of 2026-11-05).
- tau_ff_lowpass_s 0.015: v4.2 run (lp15 recipe: 15 ms inside muscle activation time, Zajac 1989, Thelen 2003).
- Warm start from fixed PD: the A2 schedule of mlp_human_model_v3_vic4_tc_walka1_from_walkr2_r1 (alpha 0 -> 1 over 9000 control
  steps, then beta 1 -> 0 over 9000, paused while the fall rate rises), with the gain-gap prior applied per physics substep
  (v4_prior_substep, mlp_human_model_v3_vic4_tc_s5_from_s5_noeff_sub_r1: the held control-step prior is not the fixed PD).
  At alpha = 0 the gains are the teacher's PD table for any s, b = 0 adds no torque: the first policy is the teacher. s = b = 0
  at alpha = 1 means k_tot = k_c(phi) (human centre), which the teacher is far from (knee swing ~80x, knee stance ~4x, hip swing
  ~4x stiffer; damping 2-200x higher), so the schedule, not an output bias, carries the change (|s| < 1 cannot reach the
  teacher's gains: H = h).
- v4_tau_norm empty: tau_max = this body's PD-table effort limits.
Rewards added (v4.2 run weights): vic_imp_prior 0.1 (= vic4_tc_s5_r1 IMP_WEIGHT; dead zone outside the human range),
vic_cocontraction 0.03 (= vic_tc_s5_r15). No VIC effort cost (removed in vic4_tc_s5_from_s5_noeff_r1: the walker learned without a
torque cost; v4.2 run had none) and no band cost (replaced by vic_imp_prior in vic4_tc_s5_r1). Neither term is staged.
Actor: 79 outputs; outputs 59-68 (s) fixed log std -1.2 (launcher U_LOGSTD of the fixed-PD -> VIC runs), 69-78 (b) the parent's.
Evaluation: HC_VIC_FIXED="1,0" (end law); the schedule state is saved in the env checkpoint (vic_schedule).
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_r1 as _ft
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_r1 import *  # noqa: F401,F403
from protomotions.envs.control.human_target_vic import HumanTargetVicSteeringConfig
from protomotions.envs.control.vic_steering import VIC_COCONTRACTION, VIC_IMP_PRIOR, VicSteeringConfig, vic_cost, vic_gain
from protomotions.envs.mdp_component import MdpComponent

VIC = dict(
    vic_law="v4", vic_joints=VicSteeringConfig.vic_joints,
    # v4.2 VIC teacher (check_vic4-tc-walk33-v42-scratch-staged-r1-s3011.json)
    v4_band_margin=1.0, v4_load_lo=0.05, v4_load_hi=0.20, v4_load_tau_s=0.03, v4_late_anchor=True, v4_late_p=(0.5, 0.65),
    v4_stance_T0_s=0.65, v4_k_floor_frac=0.02, v4_imp_scale=0.5, v4_passive=True, v4_imp_see_series=True, v4_metab_ce=True,
    v4_imp_skip_swing_knee=False, delta_tau_up_s=0.05, delta_tau_down_s=0.15, frontal_human_ref=True, fresh_stance=True,
    delta_band=True, delta_band_margin=1.0, coact_unit_cost=True, damp_delta_gain=0.5, tau_ff_lowpass_s=0.015,
    # contract section 2.2
    tau_res_scale=0.33,
    # warm start from the fixed-PD teacher (walka1 A2 schedule, substep prior)
    alpha_init=0.0, beta_init=1.0, schedule=True, alpha_steps=9000, beta_steps=9000, beta_decay=True, v4_prior_substep=True,
)
VIC_REWARDS = {"vic_imp_prior": (vic_gain, VIC_IMP_PRIOR, 0.1), "vic_cocontraction": (vic_cost, VIC_COCONTRACTION, 0.03)}
S_LOGSTD = -1.2


def add_vic(cfg, config_class=HumanTargetVicSteeringConfig):
    """Replace the steering by its VIC version (all teacher fields kept) and add the two VIC rewards."""
    old = cfg.control_components["steering"]
    kept = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.name != "_target_"}
    kept.update(VIC)
    cfg.control_components["steering"] = config_class(**kept)
    for name, (func, path, weight) in VIC_REWARDS.items():
        assert name not in cfg.reward_components, name
        cfg.reward_components[name] = MdpComponent(compute_func=func, dynamic_vars={"value": path}, static_params={"weight": weight})
    return cfg


def vic_actor(cfg, robot_cfg):
    """79 actor outputs: 59 PD targets + 10 stiffness levels s (log std S_LOGSTD) + 10 feed-forward levels b."""
    n0 = robot_cfg.number_of_actions
    n = n0 + 2 * len(VIC["vic_joints"])
    cfg.model.actor.num_out = n
    cfg.model.actor.mu_model.num_out = n
    J = len(VIC["vic_joints"])
    cfg.model.actor.logstd_slices = list(cfg.model.actor.logstd_slices or []) + [[n0, n0 + J, S_LOGSTD]]
    return cfg


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _ft.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    return add_vic(_ft.env_config(robot_cfg, args))


def agent_config(robot_cfg, env_cfg, args):
    return vic_actor(_ft.agent_config(robot_cfg, env_cfg, args), robot_cfg)
