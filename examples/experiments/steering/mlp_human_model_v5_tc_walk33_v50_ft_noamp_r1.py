# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v5.0 fine-tune, DIAGNOSTIC (candidate, 2026-12-11): ONE change, the AMP style reward off (discriminator_reward_w 0.4 -> 0).
Run vic4-tc-walk33-v50wbds-from-s3103last-noamp-r1-s3103, from vic4-tc-walk33-v50wbds-scratch-r1-s3103 last.ckpt (WBDS r3 task
targets, the parent's own table), 30M transitions.

Question (human-controller N1): every v5.0 teacher steps at ~2.0 steps/s whatever the commanded speed and cadence ratio, while the
task target is f* = rho* (0.810 v + 0.791) = 1.12-2.00 steps/s. Is the quick cadence held by the AMP prior (AMASS clips) rather
than by the task terms? With the style advantage removed, only the task terms (cadence_tracking 0.4, speed, human targets, ...)
shape the policy: if the cadence then moves toward f*, AMP is what locks it; if it does not, the cause is in the task side
(cadence term shape / gate / observation). Not a candidate teacher (no style prior), not for MC/CB.
Only the policy advantage changes: discriminator, its critic and their optimisers keep training as before (their outputs are
unused), task_reward_w stays 0.6, every env setting (commands, rewards, weights, curriculum = fine-tune stage 2) is scratch r1's.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_ft_common import finetune_curriculum
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_scratch_r1 import *  # noqa: F401,F403

DISCRIMINATOR_REWARD_W = 0.0


def env_config(robot_cfg, args):
    cfg = _v50.env_config(robot_cfg, args)
    cfg.reward_curriculum = finetune_curriculum(cfg.reward_curriculum)
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    cfg = _v50.agent_config(robot_cfg, env_cfg, args)
    cfg.amp_parameters.discriminator_reward_w = DISCRIMINATOR_REWARD_W
    return cfg
