# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS2 CHAIN-AMP NOARM r1 (2026-12-22). Candidate, no version name. Fine-tune from the gv2t_focus_r1 run's last.ckpt.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_r1 (AMASS, fresh LSGAN discriminator grad penalty 5 / lr 2.5e-5 / logit
wd 0.05, no joint velocities, task 0.6 / AMP 0.4, upper2_focus 1.0; every other term and setting) with a discriminator that sees no arm:
  - chain rotations Pelvis->Chest, Chest->Head only (no Chest->L/R_Shoulder);
  - DOFs left out: the 27 of chainamp (Torso, Spine, Chest, Neck, Head, L/R_Thorax, L/R_Shoulder) + the 18 arm DOFs of L/R_Elbow,
    L/R_Wrist, L/R_Hand = 45 out of 59; the 14 leg DOFs kept;
  - key bodies Head, L_Ankle, R_Ankle (no hands).
Per frame 1 + 6 + 3 + 3 + 14 + 12 + 9 = 48, two frames 96, + cadence condition 1 = 97 discriminator inputs.
Why: chainamp still saturated in the GPU smoke (disc accuracy 0.997, AMP reward 0.11): the arms truly differ from AMASS (shoulder
chain 6-7 pack SDs; the hands carry the same cue). The arms are shaped by task terms (upper2_focus, vic_upper_prior) instead.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_r1 as _c
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_r1 import *  # noqa: F401,F403
from protomotions.envs.obs.amp_local import (HUMAN_MODEL_V5_CHAIN_NOARM_BODY_PAIRS, HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES,
                                             HUMAN_MODEL_V5_KEY_BODIES_NOARM, chain_option_ids, key_body_ids_from_names)

DISC_KEY_BODIES = HUMAN_MODEL_V5_KEY_BODIES_NOARM
DISC_CHAIN_PAIRS = HUMAN_MODEL_V5_CHAIN_NOARM_BODY_PAIRS
DISC_CHAIN_DROP_BODIES = HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES


def disc_static(robot_cfg):
    ki = robot_cfg.kinematic_info
    pairs, drop = chain_option_ids(list(ki.body_names), list(ki.dof_names), DISC_CHAIN_PAIRS, DISC_CHAIN_DROP_BODIES)
    return {"key_body_ids": key_body_ids_from_names(list(ki.body_names), DISC_KEY_BODIES), "num_frames": DISC_FRAMES,
            "include_dof_vel": DISC_LOCAL_INCLUDE_DOF_VEL, "chain_body_pairs": [list(p) for p in pairs], "drop_dof_ids": drop}


def env_config(robot_cfg, args):
    cfg = _c.env_config(robot_cfg, args)
    cfg.observation_components[DISC_KEY].static_params = {**disc_static(robot_cfg), "w_last": True}
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    cfg = _c.agent_config(robot_cfg, env_cfg, args)
    cfg.reference_obs_components[DISC_KEY].static_params = disc_static(robot_cfg)
    return cfg
