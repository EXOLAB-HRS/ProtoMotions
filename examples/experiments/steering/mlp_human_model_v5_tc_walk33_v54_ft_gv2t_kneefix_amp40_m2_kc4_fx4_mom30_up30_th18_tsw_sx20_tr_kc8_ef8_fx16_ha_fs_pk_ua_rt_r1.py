# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... UA RT r1 (2026-12-30, Hangang run M). = ..._ha_fs_pk_ua_r1 with
  the trunk rotation outputs (Torso_z, Spine_z, Chest_z) out of the head and arm signal: they learn from thorax_curve alone (Van Criekinge people's rotation curves) + 0.2 x the main advantage.
  Why: the arm and neck judge compares with the motion pack, whose people turn the chest 11.8 deg per stride (23.5 deg against the pelvis) at 1.0 m/s; the gait judge's people 7.6 (12.4). L2 13.7 (22.6).
  force signal (all outputs but head, arms and trunk rotation): knee_stiffness 6 -> 12, + frontal_shape 4 (thorax side lean and arm abduction against people's curve now), gain 0.75 -> 1.0 (the sum of the
  terms grew, see force_stream.py). Why: total knee stiffness 76-101 N m/rad at 30-45 % of the stride (goal 75), the chest leans 7-8 deg from side to side per stride in runs I and K (J and the motion pack 4.8).
Candidate, no version name. Task weights unchanged. Made for RESID=body_hand RESID_CONTINUE=1 KEEP_STATE=1 from L2 last (185e1dd0)."""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 as _u
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1 import *  # noqa: F401,F403
from examples.experiments.steering.gv2t_launch.resid_spec import TRUNK_ROT as _trunk_rot, output_names as _output_names
from protomotions.agents.amp.force_stream import ForceStreamConfig as _ForceStreamConfig

FORCE_TERMS = {**_u.FORCE_TERMS, "knee_stiffness": 12.0, "frontal_shape": 4.0}
FORCE_GAIN = 1.0
TRUNK_TERMS = {"thorax_curve": 3.2}

def agent_config(robot_cfg, env_cfg, args):
    ag = _u.agent_config(robot_cfg, env_cfg, args)
    ag.force_stream = _ForceStreamConfig(terms=dict(FORCE_TERMS), gain=FORCE_GAIN, warmup_epochs=_u.FORCE_WARMUP_EPOCHS)
    names = _output_names(env_cfg, robot_cfg)
    ag.upper_style.trunk_idx, ag.upper_style.trunk_terms = tuple(sorted(names.index(f"target {j}") for j in _trunk_rot)), dict(TRUNK_TERMS)
    return ag
