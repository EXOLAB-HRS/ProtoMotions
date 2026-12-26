# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR KC8 EF8 r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_r1 (knee_curve 8) with one new reward term and one weight step:
  pushoff_focus  4.5 -> 1.5  (back to the A3 recipe's weight: it reads the validator's ankle power A2, whose velocity is half a control step early; the ankle's real positive work
                             is already 0.9 / 1.0 / 1.4 x people's at 0.8 / 1.0 / 1.4 m/s, so 4.5 would pull it above people, against the ankle part of effort_curve)
  effort_curve, weight 8.0 (protomotions/envs/control/human_target_effort.py: hip moment, hip power and ankle power against people's mean curves, now, and the
last stride's positive work of hip, knee and ankle and negative work of the knee against people's; shares EF_SHARE;
0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1)); protected, never staged.
Why: the hip of the best teacher does 1.6-1.9 x people's positive work and no reward reads the hip power over the stride. Weight: design choice, that of knee_curve in the
control recipe (the other quantity this continuation is for). Not tuned.
Made for the residual continuation gv2t_launch RESID=hipkneeankle KEEP_STATE=1 from the A3 run or from the kc8 residual run (README there).
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import steering_fields
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_effort import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

EFFORT_CURVE_W, EFFORT_CURVE_MIX, EFFORT_CURVE_SPAN = 8.0, 0.5, 8.0
EFFORT_CURVE_PAIRING = "step"                  # moment and angular velocity at the same instant, not the validator's pairing (human_target_effort.py)
REWARD_WEIGHT_STEP = {"pushoff_focus": (4.5, 1.5)}      # reward term: (control recipe's weight, this recipe's weight)
EFFORT_CURVE_FILE = "robot_configs/human_model/human_model_v5_4/effort_curve_targets.json"
EFFORT_CURVE_SHA = "2cb72c19348f6cbf4a2e328a92f4fab94ed04f29b8062050ead4b8a8fb267e0c"


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    assert {"knee_curve", "force_curve", "thorax_curve"} <= set(cfg.reward_components) and "effort_curve" not in cfg.reward_components
    for k, (old, new) in REWARD_WEIGHT_STEP.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteeringConfig(
        **steering_fields(cfg), effort_curve_file=EFFORT_CURVE_FILE, effort_curve_sha256=EFFORT_CURVE_SHA, effort_curve_linear_mix=EFFORT_CURVE_MIX,
        effort_curve_span=EFFORT_CURVE_SPAN, effort_curve_pairing=EFFORT_CURVE_PAIRING)
    cfg.reward_components["effort_curve"] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_effort_curve")},
                                                         static_params={"weight": EFFORT_CURVE_W})
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + ("effort_curve",))
    return cfg
