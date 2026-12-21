# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS NOSHIFT r1 (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 with ONE change: the ws344 adapter's fixed workshop-kit arm shift on the old
shoulder targets (L_Shoulder_x -38 deg, R_Shoulder_x +62 deg) is scaled 1 -> 0 linearly over the first 15M env steps of training
(ws_arm_shift_scale_schedule; ~229 epochs of 2048 x 32), so the policy can learn to hold the arms without it. Why: the shift is a
suspected cause of the asymmetric, raised arms (shoulder abduction L ~30 / R ~18 deg vs people ~10) and of the Head_y target clip.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 as _g
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 import *  # noqa: F401,F403

ARM_SHIFT_SCHEDULE = 15_000_000


def env_config(robot_cfg, args):
    return add_focus(_g.env_config(robot_cfg, args), ARM_SHIFT_SCHEDULE)
