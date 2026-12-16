# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v5.0 fine-tune for seed 3101 (candidate, 2026-12-10): ONE change, the cadence-tracking term (ablation: cadence).
Run vic4-tc-walk33-v50-from-s3101last-cad08-r1-s3101, from vic4-tc-walk33-v50-scratch-r1-s3101 last.ckpt, ~60M transitions.

Training-time state of the parent (epoch ~2580): 2.1 steps/s at every commanded speed (law 0.810 v + 0.791: 1.11 at 0.4 m/s,
1.99 at 1.5 m/s), i.e. quick shuffling steps when slow. The cadence term exp(-z^2), z = (f - f*) / (0.15 f*), is ~0 with no
gradient there (z = 2 at 1.0 m/s, 6 at 0.4 m/s), so a larger weight alone cannot help. Two changes, nothing else:
  cadence_linear_mix 0.5: score = 0.5 exp(-z^2) + 0.5 clamp(1 - |f - f*| / f*, 0, 1) (the form of speed_tracking)
  cadence_tracking weight 0.4 -> 0.8: the Gaussian part keeps its old effective weight (0.8 x 0.5 = 0.4, same pull near the
    target) and the linear part gets an equal 0.4; the term stays below speed_tracking 1.0
Both edit the same term (one factor: how strongly cadence is tracked). Target f* = rho* (0.810 v + 0.791) steps/s: least-squares
line of WBDS (Fukuchi 2018) overground + QC-passed treadmill below 0.75 m/s, 0.4-1.7 m/s, Hof-normalised to leg length 0.846 m
(human-controller output/261206/e01_data_refine_rb1 data/cadence_law_rb1.json); unchanged, as are the AMP cadence labels.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_ft_common import finetune_curriculum
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_scratch_r1 import *  # noqa: F401,F403

CADENCE_WEIGHT, CADENCE_LINEAR_MIX = 0.8, 0.5


def env_config(robot_cfg, args):
    cfg = _v50.env_config(robot_cfg, args)
    cfg.control_components["steering"].cadence_linear_mix = CADENCE_LINEAR_MIX
    cfg.reward_components["cadence_tracking"].static_params["weight"] = CADENCE_WEIGHT
    cfg.reward_curriculum = finetune_curriculum(cfg.reward_curriculum)
    return cfg
