# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v5.1 continuation with the posture term (2026-12-16): the scratch r2 reward set (scratch r1 + posture_means 0.8) started from a
finished v5.1 scratch r1 run, stage-2 terms on from the first epoch (launcher restores the parent's curriculum state at stage 2).
Run name vic4-tc-walk33-v51wbds-from-s3202last-posture08-r1-s<seed>. Reward text: mlp_human_model_v5_tc_walk33_v51_scratch_r2.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v51_scratch_r2 as _r2
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_ft_common import finetune_curriculum
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v51_scratch_r2 import *  # noqa: F401,F403


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _r2.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = _r2.env_config(robot_cfg, args)
    cfg.reward_curriculum = finetune_curriculum(cfg.reward_curriculum)
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    return _r2.agent_config(robot_cfg, env_cfg, args)
