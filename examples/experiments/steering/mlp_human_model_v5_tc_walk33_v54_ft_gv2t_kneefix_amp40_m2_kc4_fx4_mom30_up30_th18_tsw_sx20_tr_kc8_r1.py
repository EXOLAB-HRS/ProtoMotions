# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR KC8 r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_r1 with two weight steps: the knee curve over the stride and the ankle push-off count more. No other reward change.
  knee_curve          4.0 -> 8.0   (knee angle and net knee moment against people's curves now)
  knee_landing_focus  3.0 -> 1.0   (knee_loading_peak, knee_at_landing, known once per stride; did not move the knee in earlier runs)
  pushoff_focus       1.5 -> 4.5   (propulsion force, ankle power A2, knee power K4, stance %; added 2026-12-26 before the main run: the
                                    parent's hip does 1.6-1.9 x and its ankle 0.6-0.7 x people's positive work at 0.8 / 1.0 m/s. The same step
                                    had no effect in m2_po45, where every joint could move)
Made for the residual continuation of the A3 run (gv2t_launch RESID=kneeankle KEEP_STATE=1): only the knee, ankle and, at weight 0.3, hip flexion outputs may leave the parent policy. The residual is a
setting of the run (HC_RESID_*, manifest.json, hc_residual.json), not of this recipe.
Why: knee_curve 4 -> 6 (kc6) moved the knee about 2 deg while every joint could move; here the other outputs cannot answer the larger weight.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_r1 import *  # noqa: F401,F403

REWARD_WEIGHT_STEP = {"knee_curve": (4.0, 8.0), "knee_landing_focus": (3.0, 1.0), "pushoff_focus": (1.5, 4.5)}      # reward term: (control recipe's weight, this recipe's weight)


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    for k, (old, new) in REWARD_WEIGHT_STEP.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return cfg
