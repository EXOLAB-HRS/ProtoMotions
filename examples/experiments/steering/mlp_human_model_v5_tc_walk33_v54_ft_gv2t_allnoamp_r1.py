# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T ALL-NO-AMPFIX r1 (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1 (F1 focus + F2 arm-shift ramp + F5 linear slopes, AMP pack AMASS, discriminator
started fresh) WITHOUT the F3 discriminator hyper-parameters: grad penalty 5, discriminator lr 1e-4, logit weight decay 0.01 (the
recipe defaults). Isolates F3 against gv2t_all_r1.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 as _g
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1 import *  # noqa: F401,F403

AMPFIX = None


def agent_config(robot_cfg, env_cfg, args):
    return apply_ampfix(_g.agent_config(robot_cfg, env_cfg, args), AMPFIX)
