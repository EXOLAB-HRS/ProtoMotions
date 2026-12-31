# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... UA TS RHO r1 (2026-12-31, Hangang slot "N + rho"). Candidate, no version name. = ..._ha_fs_pk_ua_ts_r1 (teacher N) with the step-rate ratio rho as a real command:
  rho uniform in 0.8-1.35, natural (rho = 1) in 10 % of the commands; weights, tolerances and reasons as in ..._fx16_rho_r1.
  force signal (all outputs but head, arms and trunk rotation): + cadence_tracking 16, so that the leg outputs see the step rate in both of their signals.
Made for RESID=body_hand KEEP_STATE=1 from N epoch 850 (1e5c8406) with HC_RESID_GATE=1:0.1: N is frozen and the new residual is multiplied by clamp(|rho - 1| / 0.1, 0, 1).
At rho = 1 and while standing the policy is N itself, so what this run learns cannot change N's judged walking (L1-L6); samples there train the critics only."""
from protomotions.agents.amp.force_stream import ForceStreamConfig as _ForceStreamConfig
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_r1 as _c
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_r1 import *  # noqa: F401,F403

RHO_NATURAL_FRACTION = 0.1
RHO_TOLERANCE_GAIN = 6.0
RESID_GATE = "1:0.1"      # HC_RESID_GATE, set by gv2t_job.sh and checked by the launcher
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

FORCE_TERMS = {**_c.FORCE_TERMS, "cadence_tracking": 16.0}


def agent_config(robot_cfg, env_cfg, args):
    ag = _c.agent_config(robot_cfg, env_cfg, args)
    ag.force_stream = _ForceStreamConfig(terms=dict(FORCE_TERMS), gain=_c.FORCE_GAIN, warmup_epochs=_c._u.FORCE_WARMUP_EPOCHS)
    return ag
