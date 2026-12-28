# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR KC8 EF8 FX16 HA FS PK r1 (2026-12-29). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_r1 with a new term in each of the two separate signals. No weight of the task reward changes.
1 head and arm signal: + posture_axes 12.0 (environment weight 0.0; protomotions/envs/control/human_target_posture.py: neck tilt forward and to the side, rotation of the upper arm about its long axis,
  twist of the hand about the forearm, bend of the hand, against people's AMASS walking) and the ten forearm and hand outputs, frozen since the first residual run (HAND_JOINTS of resid_spec.py).
  Why: no reward reads these angles. kaR5 at 1.0 m/s: neck 31 deg forward (people 0.5 +- 4) and 16 deg to the right, upper arms turned inward 61 / 21 deg (-6 +- 8), the right hand turns 84 deg about
  the forearm per stride (8). Weight 12.0: a little above upper_curve (10.7), the largest term so far; the five axes share it.
2 force signal of the hip, knee and ankle outputs: + knee_stiffness 6.0, gain 0.5 -> 0.75, as in ..._ha_fs_ks_r1 (the reasons and the measured gain are written there).
Design choices, not tuned. Made for the residual run gv2t_launch KEEP_STATE=1 from kaR5_avgHL with RESID=hipkneeankle_upper_rot_hand, or RESID=upper_rot_hand: legs frozen, the force signal is then
skipped (README there).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_r1 import *  # noqa: F401,F403
from examples.experiments.steering.gv2t_launch.resid_spec import HAND_JOINTS as _hand_joints, output_names
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import steering_fields
from protomotions.agents.amp.force_stream import ForceStreamConfig
from protomotions.agents.amp.split_stream import SplitStreamConfig
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_posture import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffPostureVicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

KNEE_STIFFNESS_W, KNEE_STIFFNESS_MARGIN = 0.0, 1.25        # W = weight in the task reward
POSTURE_AXES_W, POSTURE_AXES_MIX, POSTURE_AXES_SPAN = 0.0, 0.5, 16.0
POSTURE_AXES_FILE = "robot_configs/human_model/human_model_v5_4/posture_axes_targets.json"
POSTURE_AXES_SHA = "a2205312ad7d0c425a5d4646c078ed473352f942b180b9680a3ca4f2c3adc6f8"
SPLIT_OUTPUTS = _p.SPLIT_OUTPUTS + tuple(f"target {j}" for j in _hand_joints)
SPLIT_TERMS = {**_p.SPLIT_TERMS, "posture_axes": 12.0}
FORCE_TERMS = {**_p.FORCE_TERMS, "knee_stiffness": 6.0}
FORCE_GAIN = 0.75


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    assert not {"knee_stiffness", "posture_axes"} & set(cfg.reward_components)
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffPostureVicSteeringConfig(
        **steering_fields(cfg), knee_stiffness_passive_margin=KNEE_STIFFNESS_MARGIN, posture_axes_file=POSTURE_AXES_FILE, posture_axes_sha256=POSTURE_AXES_SHA,
        posture_axes_linear_mix=POSTURE_AXES_MIX, posture_axes_span=POSTURE_AXES_SPAN)
    for k, x in (("posture_axes", POSTURE_AXES_W), ("knee_stiffness", KNEE_STIFFNESS_W)):
        cfg.reward_components[k] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path(f"ht_{k}")}, static_params={"weight": x})
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    ag = _p.agent_config(robot_cfg, env_cfg, args)
    names = output_names(env_cfg, robot_cfg)
    ag.split_stream = SplitStreamConfig(action_idx=tuple(sorted(names.index(n) for n in SPLIT_OUTPUTS)), terms=dict(SPLIT_TERMS), gain=_p.SPLIT_GAIN, main_mix=_p.SPLIT_MAIN_MIX,
                                        warmup_epochs=_p.SPLIT_WARMUP_EPOCHS)
    ag.force_stream = ForceStreamConfig(terms=dict(FORCE_TERMS), gain=FORCE_GAIN, warmup_epochs=_p.FORCE_WARMUP_EPOCHS)
    return ag
