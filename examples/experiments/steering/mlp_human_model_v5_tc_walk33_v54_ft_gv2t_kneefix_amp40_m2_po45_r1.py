# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 PO45 r1 (2026-12-24). Candidate, no version name. "m2" = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_kl3_mom15_r1
(run M2: knee_landing_focus 3.0, human_moments 1.5). = m2 with exactly ONE change: reward weight pushoff_focus 1.5 -> 4.5 (propulsion peak,
ankle A2, knee K4, stance %; same score, targets and protection).
Why: M2 epoch 850 is inside every core family gate of gait_val_v2 except ankle power (3.94, gate 2.94) and thorax (1.85, gate 1.71). Ankle A2 at
1.0 m/s is 1.0-1.3 W/kg (people 2.78) while at 1.4 m/s it is 2.8 (people 3.7), so the plant can push off; at 1.0 m/s one SD of A2 is worth
only about 0.05 of 15.8 reward. Control = M2 with the same seed.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_kl3_mom15_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_kl3_mom15_r1 import *  # noqa: F401,F403

REWARD_WEIGHT_STEP = {'pushoff_focus': (1.5, 4.5)}      # reward term: (control recipe's weight, this recipe's weight)


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    for k, (old, new) in REWARD_WEIGHT_STEP.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return cfg
