# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX r1 (2026-12-22, human-plant-v2 output/261223/e02_teacher_v54_gv2t_kneefix). Candidate, no version name. Fine-tune from
epoch_850 of the gv2t_focus2_chainamp_noarm_r1 run (SHA-256 1940278d...).
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus3_r1 with exactly ONE change: the VIC law subtracts the knee's passive stiffness and
damping at >= 5 deg of flexion (v4_kpass_min_angle_deg {"Knee_y": 5}), blended in over 3200 control steps (100 epochs of 32).
Why: every policy's stance knee rests at -5 to -7 deg on passive tissue; there k_pass (~400 N m/rad) exceeds k_tot, so the PD stiffness
is on its floor (0.67 N m/rad) and neither the knee target nor the stiffness output acts. 5 deg: the flexion where the one-sided
hyperextension tissue is slack (design choice).
Evaluation: HC_VIC_FIXED=1,0 always gives the full new law, also for checkpoints saved during the ramp.
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus3_r1 as _f3
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus3_r1 import *  # noqa: F401,F403

KPASS_MIN_ANGLE_DEG = {"Knee_y": 5.0}
KPASS_RAMP_STEPS = 3200


def env_config(robot_cfg, args):
    cfg = _f3.env_config(robot_cfg, args)
    cfg.control_components["steering"] = dataclasses.replace(cfg.control_components["steering"], v4_kpass_min_angle_deg=dict(KPASS_MIN_ANGLE_DEG),
                                                             v4_kpass_min_angle_ramp_steps=KPASS_RAMP_STEPS)
    return cfg
