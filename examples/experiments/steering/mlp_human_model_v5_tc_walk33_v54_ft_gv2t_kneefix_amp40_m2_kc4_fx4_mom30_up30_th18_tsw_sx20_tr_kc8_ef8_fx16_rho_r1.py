# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... FX16 RHO r1 (2026-12-31, Hangang slot "old policy"). Candidate, no version name. = ..._kc8_ef8_fx16_r1 with the step-rate ratio rho as a real command:
  rho uniform in 0.8-1.35, natural (rho = 1) in 30 % of the commands (before: always 1). Commanded step rate f* = rho x (0.824 v + 0.894) steps/s.
  cadence_tracking 0.8 -> 16, cadence_phase_contact (gait clock) 0.1 -> 4: 20 of 79 of the task weight. Why: the October teacher that follows rho (teacher_cadence_v1 r8) had cadence 0.20 and clock 0.10
  beside about 1 of other terms, and the runs with a small share (r1-r7, v5.0 cad08 / clock05) never answered to rho.
  ratio_tolerance_gain 2 -> 6: tolerances of people's curves x (1 + 6 |rho - 1|), 2.5 x at rho 1.25. Those curves are people at their own step rate; people's step length changes with rho at a given speed.
Made for a full fine-tune (no residual) from ws344 epoch 1071: the 11-19 workshop policy, trained with rho 0.8-1.25 on human_model_v3.6 and carried to v5.4 by the ws344 adapter."""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_r1 as _c
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_r1 import *  # noqa: F401,F403

RHO_NATURAL_FRACTION = 0.3
RHO_TOLERANCE_GAIN = 6.0
RHO_WEIGHTS = {"cadence_tracking": (0.8, 16.0), "cadence_phase_contact": (0.1, 4.0)}      # reward term: (control recipe's weight, this recipe's weight)


def env_config(robot_cfg, args):
    cfg = _c.env_config(robot_cfg, args)
    st = cfg.control_components["steering"]
    assert (st.cadence_ratio_fixed, st.cadence_ratio_min, st.cadence_ratio_max, st.ratio_tolerance_gain) == (1.0, 0.8, 1.35, 2.0)
    st.cadence_ratio_fixed, st.cadence_natural_fraction, st.ratio_tolerance_gain = None, RHO_NATURAL_FRACTION, RHO_TOLERANCE_GAIN
    for k, (old, new) in RHO_WEIGHTS.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return cfg
