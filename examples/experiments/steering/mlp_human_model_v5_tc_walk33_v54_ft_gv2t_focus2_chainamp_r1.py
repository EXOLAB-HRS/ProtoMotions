# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS2 CHAIN-AMP r1 (2026-12-22). Candidate, no version name. Fine-tune from the gv2t_focus_r1 run's last.ckpt.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 (every term, weight and setting; ws344 adapter arm shift unchanged,
ARM_SHIFT_SCHEDULE None; no F2 / F5) with:
  1. upper2_focus 1.0 (protected), as gv2t_focus2_noamp_r1 (thorax_pelvis_rotation_rom, shoulder_abduction_mean of ht_upper).
  2. AMP pack = AMASS (amass_pack_v50_r3_nosoft), as gv2t_focus_amass_r1; discriminator started fresh.
  3. Discriminator as gv2t_all_lsgan_r1: LSGAN loss, grad penalty 5, lr 2.5e-5, logit weight decay 0.05.
  4. Discriminator observation = the compact local observation (amp_local.py, as gv2t_all_lsganlocalnv_r1, no joint velocities) with
     the chain option: the 27 DOFs of Torso, Spine, Chest, Neck, Head, L/R_Thorax, L/R_Shoulder are left out and the rotations
     Pelvis->Chest, Chest->Head, Chest->L_Shoulder, Chest->R_Shoulder (tan-norm 6 each) are added. Per frame 1 + 6 + 3 + 3 + 32 + 24 +
     15 = 84, two frames 168, + cadence condition 1 = 169 discriminator inputs.
Why: the AMASS pack splits each redundant chain evenly (Torso = Spine = Chest, Neck = Head, clavicle ~fixed, SD 1-2 deg) while the
policy splits it freely (Neck_x +17.9, Head_x -15.9 deg, same net head pitch); per-DOF joint positions of these chains gave the
discriminator a trivial cue (shifts of ~8 pack SDs) and it saturated (accuracy 0.99) even with LSGAN and no joint velocities. The
net chain rotation is the same quantity in the pack and the policy. Task 0.6 / AMP 0.4.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_lsgan_r1 as _ls
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1 as _all
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_noamp_r1 as _f2
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 as _f
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 import *  # noqa: F401,F403
from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.obs.amp_local import (HUMAN_MODEL_V5_CHAIN_BODY_PAIRS, HUMAN_MODEL_V5_CHAIN_DROP_BODIES,
                                             HUMAN_MODEL_V5_KEY_BODIES, chain_option_ids, compute_amp_local_obs_from_motion_lib,
                                             compute_amp_local_obs_from_state, key_body_ids_from_names)

MOTION_TAG = "amass_pack_v50_r3_nosoft"
FRESH_DISCRIMINATOR = True
ARM_SHIFT_SCHEDULE = None
FOCUS2_WEIGHTS = _f2.FOCUS2_WEIGHTS
DISC_LOSS = _ls.DISC_LOSS                                    # "lsgan"
AMPFIX = dict(_ls.AMPFIX)                                    # grad penalty 5, lr 2.5e-5, logit wd 0.05
OLD_DISC_KEY = "disc_coords_obs"
DISC_KEY = "disc_local_obs"
DISC_KEY_BODIES = HUMAN_MODEL_V5_KEY_BODIES
DISC_FRAMES = 2
DISC_LOCAL_INCLUDE_DOF_VEL = False
DISC_CHAIN_PAIRS = HUMAN_MODEL_V5_CHAIN_BODY_PAIRS
DISC_CHAIN_DROP_BODIES = HUMAN_MODEL_V5_CHAIN_DROP_BODIES


def disc_static(robot_cfg):
    ki = robot_cfg.kinematic_info
    pairs, drop = chain_option_ids(list(ki.body_names), list(ki.dof_names), DISC_CHAIN_PAIRS, DISC_CHAIN_DROP_BODIES)
    return {"key_body_ids": key_body_ids_from_names(list(ki.body_names), DISC_KEY_BODIES), "num_frames": DISC_FRAMES,
            "include_dof_vel": DISC_LOCAL_INCLUDE_DOF_VEL, "chain_body_pairs": [list(p) for p in pairs], "drop_dof_ids": drop}


def env_config(robot_cfg, args):
    cfg = _f2.add_focus2(_f.env_config(robot_cfg, args))
    cur, hist = EnvContext.current, EnvContext.historical
    cfg.observation_components.pop(OLD_DISC_KEY)
    cfg.observation_components[DISC_KEY] = MdpComponent(
        compute_func=compute_amp_local_obs_from_state,
        dynamic_vars={"rigid_body_pos": cur.rigid_body_pos, "rigid_body_rot": cur.rigid_body_rot,
                      "rigid_body_vel": cur.rigid_body_vel, "rigid_body_ang_vel": cur.rigid_body_ang_vel,
                      "dof_pos": cur.dof_pos, "dof_vel": cur.dof_vel, "ground_heights": EnvContext.ground_heights,
                      "historical_rigid_body_pos": hist.rigid_body_pos, "historical_rigid_body_rot": hist.rigid_body_rot,
                      "historical_rigid_body_vel": hist.rigid_body_vel, "historical_rigid_body_ang_vel": hist.rigid_body_ang_vel,
                      "historical_dof_pos": hist.dof_pos, "historical_dof_vel": hist.dof_vel,
                      "historical_ground_heights": hist.ground_heights},
        static_params={**disc_static(robot_cfg), "w_last": True})
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    cfg = _all.apply_ampfix(_f.agent_config(robot_cfg, env_cfg, args), AMPFIX)
    cfg.amp_parameters.discriminator_loss = DISC_LOSS
    m = cfg.model
    swap = lambda keys: [DISC_KEY if k == OLD_DISC_KEY else k for k in keys]
    for module in (m.discriminator, *m.discriminator.models):
        module.in_keys = swap(module.in_keys)
    if OLD_DISC_KEY in m.disc_critic.in_keys:
        raise RuntimeError("gv2t_focus2_chainamp: the disc critic reads disc_coords_obs")
    m.in_keys = swap(m.in_keys)
    cfg.reference_obs_components.pop(OLD_DISC_KEY)
    cfg.reference_obs_components[DISC_KEY] = MdpComponent(compute_func=compute_amp_local_obs_from_motion_lib, dynamic_vars={},
                                                           static_params=disc_static(robot_cfg))
    return cfg
