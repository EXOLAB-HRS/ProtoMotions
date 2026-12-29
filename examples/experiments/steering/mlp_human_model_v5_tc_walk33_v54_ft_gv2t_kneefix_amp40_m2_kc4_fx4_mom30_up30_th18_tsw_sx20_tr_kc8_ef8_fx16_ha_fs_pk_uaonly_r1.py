# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... HA FS PK UAONLY r1 (2026-12-29). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 with STYLE_SHARE 1.0: the head and arm outputs learn from the arm and neck judge alone
(+ main_mix 0.2 of the main signal, as before); the hand-written arm terms are only logged. Question: do people's arm motion and neck posture come from the judge without any target per angle?"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 as _u
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 import *  # noqa: F401,F403

STYLE_SHARE = 1.0


def agent_config(robot_cfg, env_cfg, args):
    ag = _u.agent_config(robot_cfg, env_cfg, args)
    ag.upper_style.share = STYLE_SHARE
    return ag
