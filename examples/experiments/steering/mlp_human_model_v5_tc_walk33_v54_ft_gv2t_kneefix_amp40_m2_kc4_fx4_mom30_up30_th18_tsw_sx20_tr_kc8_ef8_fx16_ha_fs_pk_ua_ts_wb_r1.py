# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... UA TS WB r1 (2026-12-30, Hangang run O). = ..._ua_ts_r1 (people's pelvis-chest turn x 0.55) and
  the second judge sees the WHOLE BODY (neck, head, arms, trunk, hips, knees, ankles, pelvis tilt) and moves every output: 70 % of the head and arm signal as before, and 20 % of the signal of the others.
  task / main AMP 0.75 / 0.25 before that share, so about 0.60 task, 0.20 main judge, 0.20 whole-body judge: the AMP share in total stays 40 %.
  force signal (all outputs but head, arms and trunk rotation): knee_stiffness 6 -> 12, + frontal_shape 4 (thorax side lean and arm abduction against people's curve now), gain 0.75 -> 1.0 (the sum of the
  terms grew, see force_stream.py). Why: total knee stiffness 76-101 N m/rad at 30-45 % of the stride (goal 75), the chest leans 7-8 deg from side to side per stride in runs I and K (J and the motion pack 4.8).
Candidate, no version name. Task weights unchanged. Made for RESID=body_hand RESID_CONTINUE=1 KEEP_STATE=1 from L2 last (185e1dd0)."""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 as _u
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 import *  # noqa: F401,F403
from protomotions.agents.amp.force_stream import ForceStreamConfig as _ForceStreamConfig

FORCE_TERMS = {**_u.FORCE_TERMS, "knee_stiffness": 12.0, "frontal_shape": 4.0}
FORCE_GAIN = 1.0
TWIST_SCALE, MAIN_SHARE = 0.55, 0.2
TASK_W, AMP_W = 0.75, 0.25

def style_static(robot_cfg):
    return _u.upper_style_ids(robot_cfg.kinematic_info.body_names, robot_cfg.kinematic_info.dof_names, whole_body=True)


def env_config(robot_cfg, args):
    cfg = _u.env_config(robot_cfg, args)
    cfg.observation_components[_u.STYLE_KEY].static_params = style_static(robot_cfg)
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    ag = _u.agent_config(robot_cfg, env_cfg, args)
    ag.force_stream = _ForceStreamConfig(terms=dict(FORCE_TERMS), gain=FORCE_GAIN, warmup_epochs=_u.FORCE_WARMUP_EPOCHS)
    ag.upper_style.twist_scale = TWIST_SCALE
    static = ag.reference_obs_components["disc_local_obs"].static_params
    ag.reference_obs_components["disc_local_obs"].static_params = {**static, "chain_twist_scale": TWIST_SCALE}
    ag.task_reward_w, ag.amp_parameters.discriminator_reward_w = TASK_W, AMP_W
    ag.upper_style.static, ag.upper_style.main_share = style_static(robot_cfg), MAIN_SHARE
    return ag
