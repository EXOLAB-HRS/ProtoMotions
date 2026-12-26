# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_r1 with ONE idea: thorax_curve (weight 3.2, unchanged) also scores the rotation of the thorax itself in the
frame of the commanded direction, 1/3 each: thorax against pelvis rotation, thorax tilt, thorax rotation (protomotions/envs/control/human_target_thorax.py).
Why: the thorax rotation range at 1.0 m/s (people 7.6 +- 1.7 deg) moves between 7 and 19 deg over 61 judged checkpoints and no curve term reads it. Runs A and B have the same thorax_curve;
A keeps 9-11 deg and passes the thorax family (1.2-1.6, gate 1.71), B has 17 deg and fails it (2.2-2.4). The range term upper3_focus did not hold it (E2, weight 3.0: 16-19 deg).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_r1 import *  # noqa: F401,F403

THORAX_LAB_FILE = "robot_configs/human_model/human_model_v5_4/thorax_rotation_targets.json"
THORAX_LAB_SHA = "67d44147d53e9e41fa9fa95cd0f21f3bc7fec7b74ffc740986eb84c38e0ccf89"


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    s = cfg.control_components["steering"]
    s.thorax_curve_lab_file, s.thorax_curve_lab_sha256 = THORAX_LAB_FILE, THORAX_LAB_SHA
    return cfg
