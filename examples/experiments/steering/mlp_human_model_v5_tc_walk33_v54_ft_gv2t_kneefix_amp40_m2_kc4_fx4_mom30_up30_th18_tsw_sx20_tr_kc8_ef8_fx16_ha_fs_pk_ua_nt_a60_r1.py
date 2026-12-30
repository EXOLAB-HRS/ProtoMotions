# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... HA FS PK UA NT A60 r1 (2026-12-30, Hangang). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 with
  the pelvis-chest rotation left out of what the arm and neck judge sees (envs/obs/upper_style.py, trunk_twist=False; a new judge starts because its input is another one), and
  task / AMP 0.4 / 0.6 instead of 0.6 / 0.4 (the balanced streams of the main judge: legs, pelvis, trunk; exception to the 40 % decided on 12-21, user request 12-30).
Question: does the chest turn less when the arm and neck judge no longer sees the motion pack's trunk rotation? Control: ..._ua_a60_r1."""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 as _u
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 import *  # noqa: F401,F403

TASK_W, AMP_W = 0.4, 0.6


def style_static(robot_cfg):
    return _u.upper_style_ids(robot_cfg.kinematic_info.body_names, robot_cfg.kinematic_info.dof_names, trunk_twist=False)


def env_config(robot_cfg, args):
    cfg = _u.env_config(robot_cfg, args)
    cfg.observation_components[_u.STYLE_KEY].static_params = style_static(robot_cfg)
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    ag = _u.agent_config(robot_cfg, env_cfg, args)
    ag.task_reward_w, ag.amp_parameters.discriminator_reward_w = TASK_W, AMP_W
    ag.upper_style.static = style_static(robot_cfg)
    return ag
