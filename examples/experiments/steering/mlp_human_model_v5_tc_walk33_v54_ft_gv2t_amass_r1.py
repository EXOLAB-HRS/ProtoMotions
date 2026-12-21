# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T AMASS r1 (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 with ONE change: the AMP reference motion is the human AMASS pack used by the
earlier v5.x runs (human-controller output/261216/e03_amass_pack_v50_r3_nosoft/data/amass_pack_v50_r3_nosoft.pt) with its own
cadence labels and AMP weight cells, instead of the workshop-policy rollout pack. The pack, labels and cells come from the
launcher's data env (V50_MOTION, HC_V50_LABELS, HC_V50_AMP_CELLS, SHA-pinned); MOTION_TAG lets the launcher refuse a mismatch.
The discriminator input is unchanged (777, whole body, 26 bodies) but its real data changes, so the launcher starts the
discriminator fresh (seeded torch default init, obs normaliser reset), as e13 did; actor, critic and disc critic come from the
parent. Task 0.6 / AMP 0.4 unchanged. Note: earlier v5.x runs used the AMASS pack with a discriminator WITHOUT the trunk /
girdle bodies (the pack twists the thorax ~2x people, human-controller output/261210/e06_amass_upper_body); here the
whole-body discriminator of the ws344 recipe is kept so the only change is the reference data.
"""
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 import *  # noqa: F401,F403

MOTION_TAG = "amass_pack_v50_r3_nosoft"
