# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR KC8 EF8 FX16 HA FS r1 (2026-12-28). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_r1 (separate signal for the head and arm outputs) with two changes. No weight of the task
reward changes.
1 head and arm signal: + mean arm abduction and + chest rotation.
  upper_curve reads a fourth curve, shoulder abduction (file headarm_curve_targets_abd.json); its weight goes 8 -> 8 x 4/3, so each of the three old curves keeps its weight
  + thorax_curve 3.2 and upper2_focus 1.0 (their task weights) and the outputs Torso_z, Spine_z, Chest_z (trunk rotation, frozen since the first residual run)
  Why: kaR4 (the control recipe) brought head, shoulder and elbow flexion into people's range, but its arms hang 23 deg from the trunk (people 10.5 +- 3.8) and its chest turns 13.2 deg
  per stride (7.6 +- 1.7): the signal held no term for the mean abduction and none for the chest.
2 force signal for the other outputs (hip, knee, ankle): agent = protomotions/agents/amp/force_stream.py, FORCE_TERMS with their own critic, gain 0.5; the AMP share stays 40 %.
  Why: in kaR4 effort_curve moved 0.692 -> 0.701 and force_curve 0.729 -> 0.743 in 915 epochs inside the sum of 37 terms; hip work is 1.2 - 1.35 x people's, ankle work 0.8 x at 0.8 m/s and
  1.4 x at 1.4 m/s. FORCE_TERMS: effort_curve (hip, knee, ankle work, hip moment, hip and ankle power) 8, force_curve (fore-aft ground force) 4 = their weights before force_curve went to 16.
Design choices, not tuned. Made for the residual run gv2t_launch RESID=hipkneeankle_upper_rot KEEP_STATE=1 from kaR4_avg (README there).
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_r1 import *  # noqa: F401,F403
from examples.experiments.steering.gv2t_launch.resid_spec import TRUNK_ROT as _trunk_rot, output_names
from protomotions.agents.amp.force_stream import ForceStreamAMPAgentConfig, ForceStreamConfig
from protomotions.agents.amp.split_stream import SplitStreamConfig

UPPER_CURVE_FILE = "robot_configs/human_model/human_model_v5_4/headarm_curve_targets_abd.json"
UPPER_CURVE_SHA = "7fdbab7d722f3d0dd2f1fc043399e663c2bce89921f4baad9abd7a34d3a5db68"
SPLIT_OUTPUTS = _p.SPLIT_OUTPUTS + tuple(f"target {j}" for j in _trunk_rot)
SPLIT_TERMS = {**_p.SPLIT_TERMS, "upper_curve": 8.0 * 4 / 3, "thorax_curve": 3.2, "upper2_focus": 1.0}
FORCE_TERMS = {"effort_curve": 8.0, "force_curve": 4.0}
FORCE_GAIN, FORCE_WARMUP_EPOCHS = 0.5, 25


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    for k in ("thorax_curve", "upper2_focus"):
        assert cfg.reward_components[k].static_params["weight"] == SPLIT_TERMS[k], k
    assert set(FORCE_TERMS) <= set(cfg.reward_components)
    st = cfg.control_components["steering"]
    st.upper_curve_file, st.upper_curve_sha256 = UPPER_CURVE_FILE, UPPER_CURVE_SHA
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    ag = _p.agent_config(robot_cfg, env_cfg, args)
    names = output_names(env_cfg, robot_cfg)
    return ForceStreamAMPAgentConfig(**{f.name: getattr(ag, f.name) for f in dataclasses.fields(ag) if f.name not in ("_target_", "split_stream")},
                                     split_stream=SplitStreamConfig(action_idx=tuple(sorted(names.index(n) for n in SPLIT_OUTPUTS)), terms=dict(SPLIT_TERMS), gain=_p.SPLIT_GAIN,
                                                                    main_mix=_p.SPLIT_MAIN_MIX, warmup_epochs=_p.SPLIT_WARMUP_EPOCHS),
                                     force_stream=ForceStreamConfig(terms=dict(FORCE_TERMS), gain=FORCE_GAIN, warmup_epochs=FORCE_WARMUP_EPOCHS))
