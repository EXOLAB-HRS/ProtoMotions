# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 HD TSW KC6 r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_tsw_r1 with ONE idea: the knee is scored more by its curve over the stride and less by two numbers per stride. Reward sum unchanged (38.13).
  knee_curve          4.0 -> 6.0   (knee angle and net knee moment against people's curves now)
  knee_landing_focus  3.0 -> 1.0   (knee_loading_peak, knee_at_landing, known once per stride; 1.0 = its weight before kl3)
Why: 14 runs, 42 judged checkpoints: the knee angle at 10 % of the stride after landing goes with the knee moment (rank correlation of its RMS z -0.93), the knee angles (-0.71) and the
hip power (-0.63) of gait_val_v2 (run means, exploratory). The seven runs with the most flexed knee are exactly the seven with knee_curve; three times the weight on knee_landing_focus (N2) did not move the knee.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_tsw_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_tsw_r1 import *  # noqa: F401,F403

REWARD_WEIGHT_STEP = {"knee_curve": (4.0, 6.0), "knee_landing_focus": (3.0, 1.0)}      # reward term: (control recipe's weight, this recipe's weight)


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    for k, (old, new) in REWARD_WEIGHT_STEP.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return cfg
