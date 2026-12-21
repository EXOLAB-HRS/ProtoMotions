# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS_NOSHIFT AMASS r1 (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_noshift_r1 with ONE change, as gv2t_amass_r1 is to gv2t_r1: the AMP reference motion is the
human AMASS pack (amass_pack_v50_r3_nosoft.pt, its cadence labels and AMP cells from the launcher's data env); MOTION_TAG lets the
launcher refuse a mismatch. The launcher starts the discriminator fresh when the pack differs from the parent run's.
"""
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_noshift_r1 import *  # noqa: F401,F403

MOTION_TAG = "amass_pack_v50_r3_nosoft"
