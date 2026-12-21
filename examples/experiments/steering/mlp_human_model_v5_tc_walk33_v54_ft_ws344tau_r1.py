# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""WS344TAU r1 (2026-12-21, human-plant-v2 output/261221/e01_workshop_policy_v54_ft). Candidate, no version name.
= mlp_..._ws344_r1 (workshop policy armsym1 + v3.6 -> v5.4 adapter) with ONE change: the VIC residual torque keeps the workshop
policy's own normalisation, tau_res = tau_res_scale * v4_tau_norm * tanh(b) with tau_res_scale 1.0 and v4_tau_norm = the old tuple
(219.5, 149, 118.3, 219.5, 149, 118.3, 170.5, 170.5, 18.16, 18.16) N m, read from the map file, whose builder copies them from the
policy's training config (armsym1 resolved_configs.yaml, equal to 344's). Reason (12-21 diagnosis of job 10392): with the v5.4
contract 0.33 x effort limit the same outputs give 27 / 44 / 42 / 16 / 54 % of the old feed-forward torque (Hip_y / Knee / Ankle /
Hip_x / Subtalar) and the policy falls forward without stepping. This BREAKS the v5.4 VIC contract (0.33 of the strength cap) and
changes the effort / co-contraction cost normalisation (_tau_cost = v4_tau_norm); candidate for the zero-shot check only until approved.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_ws344_r1 as _ws
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_ws344_r1 import *  # noqa: F401,F403
from protomotions.envs import ws344_adapter
import dataclasses

_M = ws344_adapter.load_map(_ws.MAP_FILE)
OLD_TAU = {"tau_res_scale": float(_M["old_tau_res_scale"]), "v4_tau_norm": tuple(float(x) for x in _M["old_v4_tau_norm"])}
VIC = {**_ws.VIC, **OLD_TAU}                     # the launcher checks the steering against this dict


def env_config(robot_cfg, args):
    cfg = _ws.env_config(robot_cfg, args)
    st = cfg.control_components["steering"]
    if list(st.vic_joints) != list(_M["old_vic_joints"]) or st.vic_law != _M["old_vic_law"]:
        raise RuntimeError("ws344tau: vic_joints / law differ from the workshop policy's")
    cfg.control_components["steering"] = dataclasses.replace(st, **OLD_TAU)
    return cfg
