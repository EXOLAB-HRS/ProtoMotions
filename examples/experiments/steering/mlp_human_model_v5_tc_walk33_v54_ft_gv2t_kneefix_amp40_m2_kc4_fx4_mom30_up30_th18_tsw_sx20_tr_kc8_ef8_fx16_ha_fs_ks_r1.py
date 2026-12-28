# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR KC8 EF8 FX16 HA FS KS r1 (2026-12-29). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_r1 with one more term in the separate force signal of the hip, knee and ankle outputs. No weight of the task reward and nothing in the head and arm signal changes.
  knee_stiffness, environment weight 0.0 (protomotions/envs/control/human_target_posture.py: total knee stiffness, active + passive tissue, against people's range; computed and logged,
  not in the task reward), weight 6.0 in FORCE_TERMS; FORCE_GAIN 0.5 -> 0.75
Why: the knee of kaR5 is 2-4 deg straighter than people's at landing and at 30-45 % of the stride; its passive tissue then gives 40-90 N m/rad and the total is 90-150 N m/rad there (people 15-75).
knee_curve accepts 4-5 deg and does not see it.
FORCE_GAIN: the force signal is divided by its own spread, not by the sum of the weights. A new term makes the spread larger, so the same gain would leave less for the two old terms. Measured on
recorded walking of kaR5 (0.8, 1.0, 1.4 m/s, 64 environments each; advantage with a value averaged per phase), the spread grows 1.52-1.54 x with knee_stiffness 6.0, so 0.5 x 1.5 = 0.75 keeps the
absolute share of effort_curve and force_curve. In training: force_stream/multiplier should stay near kaR5's 2.1.
Design choices, not tuned. Made for the residual run gv2t_launch RESID=hipkneeankle_upper_rot KEEP_STATE=1 from kaR5_avgHL (README there).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import steering_fields
from protomotions.agents.amp.force_stream import ForceStreamConfig
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_posture import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffVicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

KNEE_STIFFNESS_W, KNEE_STIFFNESS_MARGIN = 0.0, 1.25        # W = weight in the task reward
FORCE_TERMS = {**_p.FORCE_TERMS, "knee_stiffness": 6.0}
FORCE_GAIN = 0.75


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    assert "knee_stiffness" not in cfg.reward_components
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiffVicSteeringConfig(
        **steering_fields(cfg), knee_stiffness_passive_margin=KNEE_STIFFNESS_MARGIN)
    cfg.reward_components["knee_stiffness"] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_knee_stiffness")}, static_params={"weight": KNEE_STIFFNESS_W})
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    ag = _p.agent_config(robot_cfg, env_cfg, args)
    ag.force_stream = ForceStreamConfig(terms=dict(FORCE_TERMS), gain=FORCE_GAIN, warmup_epochs=_p.FORCE_WARMUP_EPOCHS)
    return ag
