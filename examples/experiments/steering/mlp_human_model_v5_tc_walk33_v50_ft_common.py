# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Shared part of the v5.0 fine-tune recipes (candidate, 2026-12-10): the stage-2 reward set from the first epoch.

A fine-tune starts from a finished v5.0 scratch r1 run (stage 2, ramp done). The launcher (human-controller
output/261210/e02_teacher_v50_ft/scripts/teacher_v50ft.py) writes the parent's env checkpoint with the curriculum at stage 2 and
scale 1 into the new model folder; this curriculum is the fallback if that state is missing: switch after the first epoch, no
ramp, never a failed run. Every other setting is the scratch r1 recipe's.
"""
import dataclasses


def finetune_curriculum(cur):
    return dataclasses.replace(cur, mode="epoch", switch_epoch=0, min_epoch=0, max_epoch=None, fail_at_max_epoch=False,
                               ramp_epochs=0)
