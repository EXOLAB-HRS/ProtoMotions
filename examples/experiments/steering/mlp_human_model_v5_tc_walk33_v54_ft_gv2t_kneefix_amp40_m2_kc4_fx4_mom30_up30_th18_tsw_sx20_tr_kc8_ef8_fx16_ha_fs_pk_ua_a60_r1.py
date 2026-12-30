# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... HA FS PK UA A60 r1 (2026-12-30, Hangang). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 with

  task / AMP 0.4 / 0.6 instead of 0.6 / 0.4 (the balanced streams of the main judge: legs, pelvis, trunk; exception to the 40 % decided on 12-21, user request 12-30).
Question: does more AMP alone make the whole body more like people's? Control: L2c (the same start and settings, 40 %)."""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 as _u
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 import *  # noqa: F401,F403

TASK_W, AMP_W = 0.4, 0.6


def agent_config(robot_cfg, env_cfg, args):
    ag = _u.agent_config(robot_cfg, env_cfg, args)
    ag.task_reward_w, ag.amp_parameters.discriminator_reward_w = TASK_W, AMP_W
    return ag
