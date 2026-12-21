# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""WS344 NOADAPT r1 (2026-12-21, e01_workshop_policy_v54_ft): zero-shot CONTROL only = mlp_..._ws344_r1 without the adapter
(native v5.4 PD action and observations, same 2048-1024 actor): shows what loading the workshop weights unmapped does."""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_ws344_r1 as _ws
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_ws344_r1 import *  # noqa: F401,F403

_ws.ADAPT = False
ADAPT = False


def env_config(robot_cfg, args):
    return _ws._r2.env_config(robot_cfg, args)
