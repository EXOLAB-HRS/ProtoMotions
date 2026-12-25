# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 HD SS20 r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_r1 with exactly ONE change: 20 % of the training resets start in quiet standing at rest with the command
"stand" for 1-4 s (EnvConfig.stand_start_*), then the usual command sampling.
Why: in all 13 checkpoints of rounds 2-4, 192 of 192 validation rollouts step while the command is "stand" (0-2.9 s), and E2 fell there in 24 / 0 / 51 of 192 at
1.0 m/s. The validation starts from this pose at rest; training only started from frames of the walking pack.
Pose: robot_configs/human_model/human_model_v5_4/stand_pose.json, the start pose of the gait_val_v2 rollouts. Share: design choice (= init_start_prob 0.2).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_r1 import *  # noqa: F401,F403

STAND_START_PROB = 0.2
STAND_START_POSE = "robot_configs/human_model/human_model_v5_4/stand_pose.json"


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    cfg.stand_start_prob, cfg.stand_start_pose_file = STAND_START_PROB, STAND_START_POSE
    return cfg


def apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args):
    _p.apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args)
    if env_cfg is not None:
        env_cfg.stand_start_prob = 0.0
