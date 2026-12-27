# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR KC8 EF8 FX16 HA r1 (2026-12-27). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_r1 (force_curve 16) with a separate learning signal for the head and arm outputs. No weight of the task reward changes.
  upper_curve, environment weight 0.0 (protomotions/envs/control/human_target_headarm.py: head rotation, shoulder and elbow flexion against people's curves; computed and logged, not in the task reward)
  agent = protomotions/agents/amp/split_stream.py: the outputs SPLIT_OUTPUTS learn from SPLIT_TERMS (own critic) + 0.2 x the task / AMP advantage; the other outputs learn from the task / AMP advantage alone
Why: the round 2 teacher turns its head 41 deg per stride (people 5) and walks with elbows at 8 / 16 deg (people 32); no reward read the head's rotation, and one advantage over 37 terms hardly moved the
targeted scores in 900 epochs. SPLIT_TERMS: upper_curve 8.0 (weight of knee_curve / effort_curve), the existing head and arm terms at their task weights. Design choices, not tuned.
Made for the residual run gv2t_launch RESID=hipkneeankle_upper KEEP_STATE=1 from the round 2 checkpoint (README there).
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_r1 import *  # noqa: F401,F403
from examples.experiments.steering.gv2t_launch.resid_spec import UPPER_JOINTS, output_names
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import steering_fields
from protomotions.agents.amp.split_stream import SplitStreamAMPAgentConfig, SplitStreamConfig
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_headarm import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

UPPER_CURVE_W, UPPER_CURVE_MIX, UPPER_CURVE_SPAN = 0.0, 0.5, 16.0        # W = weight in the task reward
UPPER_CURVE_FILE = "robot_configs/human_model/human_model_v5_4/headarm_curve_targets.json"
UPPER_CURVE_SHA = "f4d4f314a636b9fcb03dc73c47dbe6c79bc0698f3bc8d768e09f4ea1786f39d7"
SPLIT_OUTPUTS = tuple(f"target {j}" for j in UPPER_JOINTS)
SPLIT_TERMS = {"upper_curve": 8.0, "head_focus": 1.0, "head_roll_stability": 0.15, "head_angular_stability": 0.15, "frontal_shape": 1.0, "elbow_flexion": 0.3, "vic_upper_prior": 0.3, "upper3_focus": 1.5}
SPLIT_GAIN, SPLIT_MAIN_MIX, SPLIT_WARMUP_EPOCHS = 1.0, 0.2, 15


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    assert {"knee_curve", "force_curve", "thorax_curve", "effort_curve"} <= set(cfg.reward_components) and "upper_curve" not in cfg.reward_components
    for k, x in SPLIT_TERMS.items():
        assert k == "upper_curve" or cfg.reward_components[k].static_params["weight"] == x, (k, cfg.reward_components[k].static_params["weight"], x)
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteeringConfig(
        **steering_fields(cfg), upper_curve_file=UPPER_CURVE_FILE, upper_curve_sha256=UPPER_CURVE_SHA, upper_curve_linear_mix=UPPER_CURVE_MIX, upper_curve_span=UPPER_CURVE_SPAN)
    cfg.reward_components["upper_curve"] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_upper_curve")}, static_params={"weight": UPPER_CURVE_W})
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + ("upper_curve",))
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    ag = _p.agent_config(robot_cfg, env_cfg, args)
    names = output_names(env_cfg, robot_cfg)
    return SplitStreamAMPAgentConfig(**{f.name: getattr(ag, f.name) for f in dataclasses.fields(ag) if f.name != "_target_"},
                                     split_stream=SplitStreamConfig(action_idx=tuple(sorted(names.index(n) for n in SPLIT_OUTPUTS)), terms=dict(SPLIT_TERMS), gain=SPLIT_GAIN,
                                                                    main_mix=SPLIT_MAIN_MIX, warmup_epochs=SPLIT_WARMUP_EPOCHS))
