# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v5.0 fine-tune (candidate, 2026-12-11): ONE change, an elbow-flexion term (ablation: elbow). User request 12-11:
AMP = AMASS, task = WBDS (legs) + Van Criekinge (upper body), and the policy should bend its elbows by itself.

State of the parents: scratch r1 s3101 walks with straight elbows (stride-mean flexion 0-2 deg at 1.0 m/s, pinned at the
extension limit 2.8 deg); s3102 bends them 25-30 deg, so the elbow is not tied down by any reward. The arm term
(vic_upper_prior) reads the shoulder only (swing amplitude and timing); the discriminator sees elbow / wrist / hand positions
but not the shoulder or trunk bodies.

New term elbow_flexion, weight 0.15 (= one half of the arm term 0.3, whose two halves are amplitude and timing):
  score = K(d / 6 deg), d = distance of the stride-mean elbow flexion (-Elbow_y) from the free band 22-41 deg, K(z) = 1 / (1 + z^2 / 2)
Band = 5th-95th percentile of the per-person stride-mean elbow flexion, SD 5.9 deg between people: Van Criekinge 2023,
128 people, marker IK on the v5.0 skeleton (human-controller output/261209/e07_ik_on_hm50 data/vc_ik_strides.npz; mean 32.3).
Same form as the arm-amplitude band (free band + SD outside). The design-set table upper_vc_design.csv gives 30-34 deg at
1.0-1.6 m/s with no clear speed dependence, so one band for all speeds. Known uncertainty: this IK elbow is 5.9 deg more
flexed than the angles stored by the authors (elbow-centre definition); the band is wider than that.
Everything else is the scratch r1 recipe; the task-target table is whatever HC_V50_TARGETS pins (r2 for the s3101 parent,
WBDS r3 for the s3103 parent). The critic and policy inputs are unchanged (the parent checkpoint loads as is).
"""
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_ft_common import finetune_curriculum
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_scratch_r1 import *  # noqa: F401,F403

ELBOW_FREE, ELBOW_SD, ELBOW_WEIGHT = (22.0, 41.0), 6.0, 0.15


def env_config(robot_cfg, args):
    cfg = _v50.env_config(robot_cfg, args)
    st = cfg.control_components["steering"]
    st.elbow_free, st.elbow_sd = ELBOW_FREE, ELBOW_SD
    cfg.reward_components["elbow_flexion"] = MdpComponent(
        compute_func=value_reward, dynamic_vars={"value": _v50.steering_path("ht_elbow")}, static_params={"weight": ELBOW_WEIGHT})
    cfg.reward_curriculum = finetune_curriculum(cfg.reward_curriculum)
    return cfg
