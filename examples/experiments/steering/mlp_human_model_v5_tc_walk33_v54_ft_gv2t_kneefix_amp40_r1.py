# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 r1 (2026-12-23). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp20_r1 with exactly
ONE change: task / AMP 0.8 / 0.2 -> 0.6 / 0.4 (balanced streams, no AMP while standing, head-less fresh 79-input discriminator unchanged).
Why: at matched epochs (157-217, training log, L/R) the knee swing peak was 55/44 deg at a 40 % AMP share (focus3_ampbal), 43-46/39-44 deg at
20 % (kneefix_amp20, seeds 3202 / 3203) and 46/37 deg without a balanced AMP (kneefix); the side effects of the 40 % runs (head pitch
range, falls while standing) came with a discriminator that saw the head and an AMP that was also on while standing.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp20_r1 as _a20
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp20_r1 import *  # noqa: F401,F403

TASK_W, AMP_W = 0.6, 0.4


def agent_config(robot_cfg, env_cfg, args):
    cfg = _a20.agent_config(robot_cfg, env_cfg, args)
    cfg.task_reward_w = TASK_W
    cfg.amp_parameters.discriminator_reward_w = AMP_W
    return cfg
