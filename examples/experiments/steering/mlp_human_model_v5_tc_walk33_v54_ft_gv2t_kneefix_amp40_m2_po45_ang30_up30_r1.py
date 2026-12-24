# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 PO45 ANG30 UP30 r1 (2026-12-24). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_r1 with TWO weight changes that act
on different gait_val_v2 rows: human_angles 1.5 -> 3.0 (hip / knee / ankle stride curves: L2) and upper3_focus 1.5 -> 3.0 (thorax rotation range,
elbow flexion mean, arm - contralateral hip lag: L6). Same scores, targets and protection.
Why: M2 locks the stance knee more than its control (knee below 0 deg in 81-85 % of stance samples, 61-69 % without the moment weight) and the
thorax family stays just outside its gate; the stride-peak term knee_landing_focus x 3 did not move the knee, so the per-step curve term is raised.
Two changes in one run because only two rounds fit (user 12-24); their effects are read in separate rows. Control = m2_po45 with the same seed.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_po45_r1 import *  # noqa: F401,F403

REWARD_WEIGHT_STEP = {'human_angles': (1.5, 3.0), 'upper3_focus': (1.5, 3.0)}      # reward term: (control recipe's weight, this recipe's weight)


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    for k, (old, new) in REWARD_WEIGHT_STEP.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return cfg
