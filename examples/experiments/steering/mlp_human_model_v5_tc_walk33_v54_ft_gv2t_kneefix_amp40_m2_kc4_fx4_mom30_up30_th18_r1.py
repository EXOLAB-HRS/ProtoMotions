# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 r1 (2026-12-25). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_r1
with THREE weight changes aimed at the two gait_val_v2 families that run K4 (m2_kc4) lost against M2; same scores, targets and protection:
  human_moments 1.5 -> 3.0   hip quasi-stiffness (L5) and knee power (L3): 0.5 -> 1.5 took them from 5.0-5.2 to 2.9-3.2 (gate 3.16) and from
                             3.1-3.5 to 2.2-2.4 (gate 2.42) in M2; K4 is back at 4.1-4.5 and 2.5-2.8. M2 paid with a locked stance knee: knee_curve holds that here
  thorax_focus  0.6 -> 1.8   thorax tilt range (K4 5.2-5.6 deg at 1.0 m/s, people 2.9) and lean mean
  upper3_focus  1.5 -> 3.0   thorax rotation range in the lab (13.9 deg, people 7.2), elbow flexion mean, arm - contralateral hip lag
upper2_focus (thorax against pelvis rotation, 24 deg, people 12) stays: the AMASS walking clips the discriminator compares with have 24 deg too.
Moments are read in L5 / L3 rows, the trunk weights in L6 rows. Control = m2_kc4_fx4 with the same seed.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_r1 import *  # noqa: F401,F403

REWARD_WEIGHT_STEP = {'human_moments': (1.5, 3.0), 'thorax_focus': (0.6, 1.8), 'upper3_focus': (1.5, 3.0)}      # reward term: (control recipe's weight, this recipe's weight)


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    for k, (old, new) in REWARD_WEIGHT_STEP.items():
        p = cfg.reward_components[k].static_params
        assert p["weight"] == old, (k, p["weight"], old)
        p["weight"] = new
    return cfg
