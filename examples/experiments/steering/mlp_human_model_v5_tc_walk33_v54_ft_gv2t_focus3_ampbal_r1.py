# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS3 AMPBAL r1 (2026-12-22, human-plant-v2 output/261223/e01_teacher_v54_gv2t_focus3). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus3_r1 with exactly ONE change: amp_parameters.advantage_stream_balance True (the
discriminator advantage is scaled to the task advantage's robust scale before task 0.6 / AMP 0.4 apply; gain cap 200).
Why: in the parent run the two parts of the PPO advantage have SD 21.6 (task) and 0.185 (AMP): AMP is ~1 % of the update, not 40 %.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus3_r1 as _f3
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus3_r1 import *  # noqa: F401,F403


def agent_config(robot_cfg, env_cfg, args):
    cfg = _f3.agent_config(robot_cfg, env_cfg, args)
    cfg.amp_parameters.advantage_stream_balance = True
    return cfg
