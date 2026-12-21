# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T ALL LSGAN LOCAL r1 (2026-12-21). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_lsgan_r1 (LSGAN discriminator, grad penalty 5, lr 2.5e-5, logit wd 0.05, fresh) with
ONE more change: the discriminator sees the compact AMP observation of Peng et al. 2021 instead of the whole-body max-coords history
(protomotions/envs/obs/amp_local.py): for the current and the previous control frame, root height, root rotation (tan-norm) and root
linear / angular velocity in the heading frame, the 59 joint positions and 59 joint velocities, and the positions of 5 key bodies
(Head, L_Hand, R_Hand, L_Ankle, R_Ankle) relative to the root in the heading frame: 2 x 146 = 292, + cadence condition 1 = 293
discriminator inputs (777 before). The same per-frame function builds the agent observation (env state + state history) and the
expert observation (motion lib at t and t - dt). Why: 777 whole-body coordinates of every body let the discriminator separate agent and
reference on details (distal segment wobble, absolute body offsets) that the policy cannot remove; Peng's set is ~2.7 x smaller.
Observation key disc_local_obs replaces disc_coords_obs (env observation, model input, expert reference); the disc critic is unchanged.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_lsgan_r1 as _ls
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_lsgan_r1 import *  # noqa: F401,F403
from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.obs.amp_local import (HUMAN_MODEL_V5_KEY_BODIES, compute_amp_local_obs_from_motion_lib,
                                             compute_amp_local_obs_from_state, key_body_ids_from_names)

OLD_DISC_KEY = "disc_coords_obs"
DISC_KEY = "disc_local_obs"
DISC_KEY_BODIES = HUMAN_MODEL_V5_KEY_BODIES
DISC_FRAMES = 2
DISC_LOCAL_INCLUDE_DOF_VEL = True        # option disc_local_include_dof_vel (gv2t_all_lsganlocalnv_r1: False -> input 175)


def _key_ids(robot_cfg):
    return key_body_ids_from_names(list(robot_cfg.kinematic_info.body_names), DISC_KEY_BODIES)


def env_config(robot_cfg, args):
    return local_env_config(robot_cfg, args, DISC_LOCAL_INCLUDE_DOF_VEL)


def agent_config(robot_cfg, env_cfg, args):
    return local_agent_config(robot_cfg, env_cfg, args, DISC_LOCAL_INCLUDE_DOF_VEL)


def local_env_config(robot_cfg, args, include_dof_vel):
    cfg = _ls.env_config(robot_cfg, args)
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
        static_params={"key_body_ids": _key_ids(robot_cfg), "num_frames": DISC_FRAMES, "w_last": True,
                       "include_dof_vel": bool(include_dof_vel)})
    return cfg


def local_agent_config(robot_cfg, env_cfg, args, include_dof_vel):
    cfg = _ls.agent_config(robot_cfg, env_cfg, args)
    m = cfg.model
    swap = lambda keys: [DISC_KEY if k == OLD_DISC_KEY else k for k in keys]
    for module in (m.discriminator, *m.discriminator.models):
        module.in_keys = swap(module.in_keys)
    if OLD_DISC_KEY in m.disc_critic.in_keys:
        raise RuntimeError("gv2t_all_lsganlocal: the disc critic reads disc_coords_obs")
    m.in_keys = swap(m.in_keys)
    cfg.reference_obs_components.pop(OLD_DISC_KEY)
    cfg.reference_obs_components[DISC_KEY] = MdpComponent(
        compute_func=compute_amp_local_obs_from_motion_lib, dynamic_vars={},
        static_params={"key_body_ids": _key_ids(robot_cfg), "num_frames": DISC_FRAMES, "include_dof_vel": bool(include_dof_vel)})
    return cfg
