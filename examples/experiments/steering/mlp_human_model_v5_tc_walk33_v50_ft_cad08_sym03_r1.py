# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v5.0 fine-tune step 2 (candidate, 2026-12-10): cadence change + symmetry reward, each run adding ONE change to its parent.
  s3101: vic4-tc-walk33-v50-from-s3101cad08-sym03-r1-s3101 from ...-from-s3101last-cad08-r1-s3101 (adds the symmetry reward)
  s3102: vic4-tc-walk33-v50-from-s3102sym03-cad08-r1-s3102 from ...-from-s3102last-sym03-r1-s3102 (adds the cadence change)
Both seeds end on the same reward set; the order differs, so step 1 vs step 2 of each seed is the ablation of the added change.
Definitions: ..._ft_cad08_r1 (cadence) and ..._ft_sym03_r1 (symmetry). ~60M transitions.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_ft_cad08_r1 as _cad
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_ft_sym03_r1 as _sym
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_scratch_r1 import *  # noqa: F401,F403


def env_config(robot_cfg, args):
    cfg = _sym.env_config(robot_cfg, args)                  # symmetry steering + reward, fine-tune curriculum
    cfg.control_components["steering"].cadence_linear_mix = _cad.CADENCE_LINEAR_MIX
    cfg.reward_components["cadence_tracking"].static_params["weight"] = _cad.CADENCE_WEIGHT
    return cfg
