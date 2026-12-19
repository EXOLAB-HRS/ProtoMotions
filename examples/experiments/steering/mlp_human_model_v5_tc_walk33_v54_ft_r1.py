# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""human_model_v5.4 (joint_plant_v5.4) continuation (2026-12-19): the v5.4 scratch r3 reward set started from a finished walking run
of an earlier body (parent: the v5.2 scratch r3 run), stage-2 terms on from the first epoch (the launcher restores the parent's
curriculum state at stage 2). Same pattern as mlp_human_model_v5_tc_walk33_v51_ft_posture_r1. Reward text: ..._v54_scratch_r3.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_scratch_r3 as _r3
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_ft_common import finetune_curriculum
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_scratch_r3 import *  # noqa: F401,F403


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _r3.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = _r3.env_config(robot_cfg, args)
    cfg.reward_curriculum = finetune_curriculum(cfg.reward_curriculum)
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    return _r3.agent_config(robot_cfg, env_cfg, args)
