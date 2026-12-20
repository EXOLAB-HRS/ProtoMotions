# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""WS r2 (2026-12-21, run ft-posesymvicAB-to-wsref-r2 / ft-wsrefr1-to-wsref-r2; human-plant-v2 output/261220/e13_workshop_motion_reference).
Candidate, no version name. User priority 12-21: KINEMATICS FIRST (joint-angle trajectories and video), kinetics may get less weight.
= the r1 recipe (mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1: A + B VIC continuation alpha 1 / beta 0, workshop AMP pack,
whole-body discriminator, same table / DOFs / tolerance) with ONE change, "stronger pose imitation":
  ws_pose_track (4.0, 39 DOFs averaged, 0.5 K + 0.5 linear) is replaced by three DeepMimic-style group terms
  (protomotions/envs/control/human_target_wsref_r2.py): r_g = exp(-mean_{d in g} z_d^2 / c_g), protected (on in every stage)
      ws_arms    20 DOFs  c 45  weight 3.0     (Thorax, Shoulder, Elbow_y, Wrist)
      ws_trunk   15 DOFs  c 10  weight 2.0     (Torso, Spine, Chest, Neck, Head)
      ws_hipfoot  4 DOFs  c 17  weight 1.0     (Hip_z, Subtalar_x)
  c_g = 0.6 x the A + B parent's mean z^2 of the group (75.5 / 16.3 / 28.5 on e01 gait_val_v1 vicAB_ss_s7_v10): the parent scores
  0.25 / 0.23 / 0.24 per group and 0.67 when every z is halved (r1's score in the same groups: 0.38 -> 0.55, 0.60 -> 0.74, 0.49 -> 0.66).
  Kinetic targets halved per the e13 README order: human_moments 1.0 -> 0.5, ground_force 0.8 -> 0.4.
  Pose weight 6.0 of the task weight sum 14.33 = 41.9 % (r1: 4.0 / 13.23 = 30 %).
Unchanged: human_angles 1.5 (WBDS, its 8 DOFs stay out of the pose groups), arm / head terms, AMP (task_w 0.6 / disc 0.4: in r1 the
AMP advantage std is 0.13 vs task 19, i.e. ~0 % of the update; left as is so the only change is the pose term).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1 as _r1
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1 import WS_DOFS, ws_fields
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import add_vic_cont
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.control.human_target_wsref_r2 import HumanTargetWsPoseGroupSymVicSteeringConfig
from protomotions.envs.mdp_component import MdpComponent
import dataclasses

_TRUNK = ("Torso", "Spine", "Chest", "Neck", "Head")
_ARM = ("Thorax", "Shoulder", "Elbow", "Wrist")
WS_GROUPS = (("arms", tuple(d for d in WS_DOFS if d[2:].split("_")[0] in _ARM), 45.0),
             ("trunk", tuple(d for d in WS_DOFS if d.split("_")[0] in _TRUNK), 10.0),
             ("hipfoot", tuple(d for d in WS_DOFS if d[2:].split("_")[0] in ("Hip", "Subtalar")), 17.0))
WS_GROUP_WEIGHTS = {"arms": 3.0, "trunk": 2.0, "hipfoot": 1.0}
KINETIC_WEIGHTS = {"human_moments": 0.5, "ground_force": 0.4}
WS_WEIGHT = None                                                   # r1's ws_pose_track is not used in r2


def add_ws_group_rewards(cfg):
    assert "ws_pose_track" not in cfg.reward_components
    for k, w in KINETIC_WEIGHTS.items():
        comp = cfg.reward_components[k]
        cfg.reward_components[k] = MdpComponent(compute_func=comp.compute_func, dynamic_vars=dict(comp.dynamic_vars),
                                                static_params={**comp.static_params, "weight": w})
    names = []
    for g, _, _ in WS_GROUPS:
        n = f"ws_{g}"
        assert n not in cfg.reward_components
        cfg.reward_components[n] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path(f"ht_ws_{g}")},
                                                static_params={"weight": WS_GROUP_WEIGHTS[g]})
        names.append(n)
    cfg.reward_curriculum = dataclasses.replace(
        cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + tuple(names))
    return cfg


def env_config(robot_cfg, args):
    return add_ws_group_rewards(add_vic_cont(_r1._a.env_config(robot_cfg, args), HumanTargetWsPoseGroupSymVicSteeringConfig,
                                             dict(ws_fields(), ws_groups=WS_GROUPS)))
