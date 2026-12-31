# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""... UA TS RHO C32 r1 (2026-12-31, ghlee slot). Candidate, no version name. = ..._ua_ts_rho_r1 with the cadence weights doubled, nothing else:
  cadence_tracking 16 -> 32, cadence_phase_contact 4 -> 8 (40 of 99 of the task weight instead of 20 of 79); cadence_tracking in the force signal 16 -> 32.
Why: how large the cadence share must be for a policy that has only ever walked at rho = 1 is not known (October: 0.20 + 0.10 of about 1.3 worked after 70M, smaller shares never did). The residual is off
at rho = 1, so the larger share costs nothing there; it may cost human-likeness at rho != 1, which the comparison with ..._rho_r1 shows."""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_rho_r1 as _r
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_rho_r1 import *  # noqa: F401,F403
from protomotions.agents.amp.force_stream import ForceStreamConfig as _ForceStreamConfig

RHO_WEIGHTS = {"cadence_tracking": (16.0, 32.0), "cadence_phase_contact": (4.0, 8.0)}
FORCE_TERMS = {**_r.FORCE_TERMS, "cadence_tracking": 32.0}


def env_config(robot_cfg, args):
    cfg = _r.env_config(robot_cfg, args)
    for k, (old, new) in RHO_WEIGHTS.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    ag = _r.agent_config(robot_cfg, env_cfg, args)
    ag.force_stream = _ForceStreamConfig(terms=dict(FORCE_TERMS), gain=_r._c.FORCE_GAIN, warmup_epochs=_r._c._u.FORCE_WARMUP_EPOCHS)
    return ag
