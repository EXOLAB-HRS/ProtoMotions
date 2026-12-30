# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... UA TS r1 (2026-12-30, Hangang run N). = ..._ha_fs_pk_ua_r1 with
  people's pelvis-chest turn x 0.55 in what BOTH judges take for people (main judge: chain Pelvis -> Chest; arm and neck judge: its angle; a new arm and neck judge starts).
  Why: the pack's people turn the chest 23.5 deg against the pelvis at 1.0 m/s (46 clips), the gait judge's people 12.4. x 0.55 gives 12.9 deg, and the chest in space 11.8 -> 8.1 deg (people 7.6); 1.4 m/s: 14.9 and 8.6 (6.4).
  force signal (all outputs but head, arms and trunk rotation): knee_stiffness 6 -> 12, + frontal_shape 4 (thorax side lean and arm abduction against people's curve now), gain 0.75 -> 1.0 (the sum of the
  terms grew, see force_stream.py). Why: total knee stiffness 76-101 N m/rad at 30-45 % of the stride (goal 75), the chest leans 7-8 deg from side to side per stride in runs I and K (J and the motion pack 4.8).
Candidate, no version name. Task weights unchanged. Made for RESID=body_hand RESID_CONTINUE=1 KEEP_STATE=1 from L2 last (185e1dd0)."""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 as _u
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 import *  # noqa: F401,F403
from protomotions.agents.amp.force_stream import ForceStreamConfig as _ForceStreamConfig

FORCE_TERMS = {**_u.FORCE_TERMS, "knee_stiffness": 12.0, "frontal_shape": 4.0}
FORCE_GAIN = 1.0
TWIST_SCALE = 0.55

def agent_config(robot_cfg, env_cfg, args):
    ag = _u.agent_config(robot_cfg, env_cfg, args)
    ag.force_stream = _ForceStreamConfig(terms=dict(FORCE_TERMS), gain=FORCE_GAIN, warmup_epochs=_u.FORCE_WARMUP_EPOCHS)
    ag.upper_style.twist_scale = TWIST_SCALE
    static = ag.reference_obs_components["disc_local_obs"].static_params
    ag.reference_obs_components["disc_local_obs"].static_params = {**static, "chain_twist_scale": TWIST_SCALE}
    return ag
