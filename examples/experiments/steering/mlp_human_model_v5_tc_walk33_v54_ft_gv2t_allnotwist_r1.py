# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T ALL-NO-TWIST r1 (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1 (F1 + F2 + F5 + F3 ampfix, AMASS pack, fresh discriminator) with ONE change: the
discriminator does not see the 8 trunk / girdle bodies Torso, Spine, Chest, Neck, L_Thorax, R_Thorax, L_Shoulder, R_Shoulder (all
their features: positions, rotations, linear and angular velocities), = the v5.0 AMASS recipes' DISC_DROP
(mlp_human_model_v5_tc_walk33_v50_scratch_r1). Why: the AMASS pack twists the thorax against the pelvis about twice as much as
people (human-controller output/261210/e06_amass_upper_body); with it in the discriminator the gv2t AMASS run's thorax-pelvis
rotation range grew 26 -> 30 deg. The other 18 bodies (pelvis, legs, head, upper arms' distal segments Elbow / Wrist / Hand) stay,
so head and arm motion relative to the pelvis is still judged. Discriminator input (2 history steps) 777 -> (15 x 18 - 2) x 2 + 1 = 537;
the discriminator starts fresh anyway (F3).
"""
from examples.experiments.steering import mlp_human_model_v3_teacher_se_v1_s5amp as _disc
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1 as _ws
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1 import *  # noqa: F401,F403

DISC_DROP = ("Torso", "Spine", "Chest", "Neck", "L_Thorax", "R_Thorax", "L_Shoulder", "R_Shoulder")
DISC_SET = "ws_notwist"


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    _ws.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)          # whole body set first (as gv2t_all_r1)
    names = list(robot_cfg.kinematic_info.body_names)
    ids = [i for i, n in enumerate(names) if n not in DISC_DROP]
    if len(names) != 26 or len(ids) != 18:
        raise RuntimeError(f"gv2t_allnotwist: body names {names}")
    _disc.BODY_SETS[DISC_SET] = ids
    _disc.DISC_BODIES = DISC_SET
