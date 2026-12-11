# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v5.0 fine-tune, DIAGNOSTIC (candidate, 2026-12-11): ONE change, gait-clock contact reward weight 0.1 -> 0.5.
Run vic4-tc-walk33-v50wbds-from-s3103last-clock05-r1-s3103, from vic4-tc-walk33-v50wbds-scratch-r1-s3103 last.ckpt (WBDS r3 task
targets, the parent's own table), 30M transitions. AMP stays as the parent (discriminator_reward_w 0.4).

Question (human-controller N1, after the AMP-off run ft_noamp_r1): every v5.0 teacher steps at ~2.0-2.2 steps/s whatever the
commanded speed (0.4-1.4 m/s) and cadence ratio rho* (0.8-1.35); with AMP off the response to rho* is exactly 0, so AMP is not the
lock. The cadence term ht_cadence is a Gaussian of width 15 % of f*; the policy sits 30-95 % above f*, where the term is ~0
(exp(-4) to exp(-36)) and flat, so rho* never got a learning signal (a 0.5 linear mix, ft cad08, moved the cadence by only
0.02 steps/s in 915 epochs). The gait clock (cadence_phase observation, phase rate pi * rho* * f0(v)) gives a dense per-tick
signal at the commanded rate: ht_clock = +1 when the clock's stance leg is the single-support leg, -1 when it is the other one.
Parent's clock reward is 0.09-0.11 (no phase lock). If raising its weight to 0.5 (about 11 % of the task weights) makes the
cadence follow rho* (df/drho >= 0.5 f0(v)), the cause was the missing gradient; if not, something else holds 2 steps/s
(plant / angle-moment targets). Not a candidate teacher by itself.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_ft_common import finetune_curriculum
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_scratch_r1 import *  # noqa: F401,F403

CLOCK_WEIGHT = 0.5


def env_config(robot_cfg, args):
    cfg = _v50.env_config(robot_cfg, args)
    cfg.reward_curriculum = finetune_curriculum(cfg.reward_curriculum)
    cfg.reward_components["cadence_phase_contact"].static_params["weight"] = CLOCK_WEIGHT
    return cfg
