# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 HD SS20 SQ TSW r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq_r1 with ONE idea: the thorax is scored by its curve over the stride instead of by ranges known after landing. Reward sum unchanged (38.13).
  thorax_curve  + 3.2 (new term of recipe ..._th18_tc4_r1, same score, targets and span)
  thorax_focus  1.8 -> 0.1   (thorax tilt range, lean mean; a protected term must stay above 0; the lean mean stays in posture_means and upper_targets)
  upper3_focus  3.0 -> 1.5   (thorax rotation range, elbow flexion mean, arm - hip lag; the value of the runs before th18)
Why: 45 judged checkpoints. Run D1 (th18 + thorax_curve 4.0) brings the thorax family of gait_val_v2 to 0.65-0.84 (gate 1.71; the control 1.8-3.2), but adding
4.0 to the sum takes 9.5 % of the weight from every other term, and the hip quasi-stiffness goes from 2.8-3.1 to 3.5-3.7 (gate 3.16). Here the range terms pay for it.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_r1 import add_thorax_curve

THORAX_CURVE_W = 3.2
REWARD_WEIGHT_STEP = {"thorax_focus": (1.8, 0.1), "upper3_focus": (3.0, 1.5)}      # reward term: (control recipe's weight, this recipe's weight)


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    for k, (old, new) in REWARD_WEIGHT_STEP.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return add_thorax_curve(cfg, THORAX_CURVE_W)
