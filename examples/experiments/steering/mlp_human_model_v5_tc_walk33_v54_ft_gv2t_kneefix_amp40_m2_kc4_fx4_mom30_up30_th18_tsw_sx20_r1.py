# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 r1 (2026-12-26). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_r1 with ONE idea: 20 % of the training resets start in quiet standing at rest, facing the commanded direction, with
the command "stand" for 1-4 s, then the usual command sampling. All other starts and every reward are unchanged (weight sum 38.13).
Why: run A (tsw, seed 3203) passes gait_val_v2 L2-L6 at its last checkpoint and fails L1 only by falls at the start: 1 / 18 / 46 of 576 at epochs 700 / 850 / last, all 1.7-3.7 s after the
start from quiet standing (walk command at 3.0 s). Training starts only from frames of the walking pack. Run F2 (standing starts, share 0.2) had 0 of 576 in all four checkpoints.
F2 also changed the start heading of every env (..._hd), which by itself did not help (F1); here only the standing starts face the command (EnvConfig.stand_start_face_x).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_r1 import *  # noqa: F401,F403

STAND_START_PROB = 0.2
STAND_START_POSE = "robot_configs/human_model/human_model_v5_4/stand_pose.json"


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    cfg.stand_start_prob, cfg.stand_start_pose_file, cfg.stand_start_face_x = STAND_START_PROB, STAND_START_POSE, True
    return cfg


def apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args):
    _p.apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args)
    if env_cfg is not None:
        env_cfg.stand_start_prob = 0.0
