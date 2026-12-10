# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v5.0 fine-tune (candidate, 2026-12-11): ONE change, the elbow-flexion term, second form (r2).
Why r2: elbow r1 (job 9745, from s3101 last: weight 0.15, score K(d / 6 deg)) left the stride-mean elbow flexion at 1.9-3.6 deg
over 550 of 915 epochs (people 32 +- 6). Twenty degrees below the band K changes by about 0.014 per degree, so the term had
almost no slope (the same fault as the cadence kernel). r2 keeps the band and SD and changes the form and weight of this one term:
  score = 0.5 K(d / 6 deg) + 0.5 clamp(1 - d / 22 deg, 0, 1), d = distance of the stride-mean elbow flexion from 22-41 deg
  weight 0.3 (= the arm term): the kernel part keeps the r1 weight 0.15, the linear part adds an equal 0.15
Band, data source and everything else: see mlp_human_model_v5_tc_walk33_v50_ft_elbow_r1 (Van Criekinge 128 people, IK on v5.0).
"""
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_ft_common import finetune_curriculum
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_scratch_r1 import *  # noqa: F401,F403

ELBOW_FREE, ELBOW_SD, ELBOW_WEIGHT, ELBOW_LINEAR_MIX, ELBOW_SPAN = (22.0, 41.0), 6.0, 0.3, 0.5, 22.0


def env_config(robot_cfg, args):
    cfg = _v50.env_config(robot_cfg, args)
    st = cfg.control_components["steering"]
    st.elbow_free, st.elbow_sd, st.elbow_linear_mix, st.elbow_span = ELBOW_FREE, ELBOW_SD, ELBOW_LINEAR_MIX, ELBOW_SPAN
    cfg.reward_components["elbow_flexion"] = MdpComponent(
        compute_func=value_reward, dynamic_vars={"value": _v50.steering_path("ht_elbow")}, static_params={"weight": ELBOW_WEIGHT})
    cfg.reward_curriculum = finetune_curriculum(cfg.reward_curriculum)
    return cfg
