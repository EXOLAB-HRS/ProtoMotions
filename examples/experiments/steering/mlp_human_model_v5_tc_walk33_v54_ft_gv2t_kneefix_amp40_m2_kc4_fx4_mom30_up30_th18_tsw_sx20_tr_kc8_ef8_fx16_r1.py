# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR KC8 EF8 FX16 r1 (2026-12-27). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_r1 with one weight step. No other reward change.
  force_curve  4.0 -> 16.0   (each leg's fore-aft ground force against people's curve now; targets, tolerance and score shape unchanged)
Why: the round 2 teacher (kaR2) still does 1.4-1.5 x people's positive hip work. At 10-30 % of the stride its excess hip extension moment (-0.16 / -0.18 / -0.21 N m/kg at 0.8 / 1.0 / 1.4 m/s) is the
missing braking force x hip height (-0.22 / -0.20 / -0.18); the part from the hip's position over the foot is about 0. The force is 1-1.7 tolerances away from people there and at push-off, where the
score is steepest, so the weight is raised and the tolerance kept. Adding this term (0 -> 4) had moved the force before; 16 is a design choice, not tuned.
Made for the continued residual run gv2t_launch RESID=hipkneeankle KEEP_STATE=1 RESID_CONTINUE=1 from the round 2 checkpoint (README there).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_r1 import *  # noqa: F401,F403

REWARD_WEIGHT_STEP = {"force_curve": (4.0, 16.0)}      # reward term: (control recipe's weight, this recipe's weight)


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    for k, (old, new) in REWARD_WEIGHT_STEP.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return cfg
