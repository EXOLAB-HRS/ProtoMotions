# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP20 r1 (2026-12-22, human-plant-v2 output/261223/e02_teacher_v54_gv2t_kneefix). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_r1 with the AMP side changed:
  1. advantage_stream_balance True, task_reward_w 0.8, discriminator_reward_w 0.2 (AMP = 20 % of the advantage by robust scale);
  2. advantage_mask_key "amp_walk_mask": no AMP advantage while the commanded speed is below cadence_min_speed (standing);
  3. discriminator without the head: chain Pelvis->Chest only, key bodies L/R_Ankle, same 45 DOFs left out, input 2 x 39 + 1 = 79,
     started FRESH (the disc critic and the normalisers of the parent are kept).
Why: with a balanced AMP share of 40 % the knee swing peak rose 42 -> 50-54 deg, but the head pitch range went 5-7 -> 12-19 deg and
policies fell while standing before the walk command (3-19 of 576 envs, parent 0).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_r1 as _k
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_r1 import *  # noqa: F401,F403
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_steering import column_obs
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.obs.amp_local import (HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES, HUMAN_MODEL_V5_CHAIN_NOARM_NOHEAD_BODY_PAIRS,
                                             HUMAN_MODEL_V5_KEY_BODIES_NOARM_NOHEAD, chain_option_ids, key_body_ids_from_names)

FRESH_DISCRIMINATOR = True
TASK_W, AMP_W = 0.8, 0.2
MASK_KEY = "amp_walk_mask"
DISC_KEY = "disc_local_obs"
DISC_KEY_BODIES = HUMAN_MODEL_V5_KEY_BODIES_NOARM_NOHEAD
DISC_CHAIN_PAIRS = HUMAN_MODEL_V5_CHAIN_NOARM_NOHEAD_BODY_PAIRS
DISC_CHAIN_DROP_BODIES = HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES


def disc_static(robot_cfg):
    ki = robot_cfg.kinematic_info
    pairs, drop = chain_option_ids(list(ki.body_names), list(ki.dof_names), DISC_CHAIN_PAIRS, DISC_CHAIN_DROP_BODIES)
    return {"key_body_ids": key_body_ids_from_names(list(ki.body_names), DISC_KEY_BODIES), "num_frames": 2,
            "include_dof_vel": False, "chain_body_pairs": [list(p) for p in pairs], "drop_dof_ids": drop}


def env_config(robot_cfg, args):
    cfg = _k.env_config(robot_cfg, args)
    cfg.observation_components[DISC_KEY].static_params = {**disc_static(robot_cfg), "w_last": True}
    cfg.observation_components[MASK_KEY] = MdpComponent(compute_func=column_obs, dynamic_vars={"value": steering_path(MASK_KEY)})
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    cfg = _k.agent_config(robot_cfg, env_cfg, args)
    cfg.reference_obs_components[DISC_KEY].static_params = disc_static(robot_cfg)
    cfg.task_reward_w = TASK_W
    p = cfg.amp_parameters
    p.discriminator_reward_w, p.advantage_stream_balance, p.advantage_mask_key = AMP_W, True, MASK_KEY
    cfg.model.in_keys = list(cfg.model.in_keys) + [MASK_KEY]           # stored with the rollout; no network reads it
    return cfg
