# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""WS (2026-12-21, run ft-posesymvicAB-to-wsref-r1; human-plant-v2 output/261220/e13_workshop_motion_reference). Candidate, no
version name. User decision 12-21: KINEMATICS FIRST, reuse the workshop teacher's motion (route b).
Parent: run A + B (ft-v54teacher-to-posesym-vic-r1-s3202) last.ckpt. = A + B VIC continuation (VIC_CONT: alpha 1, beta 0, no
re-ramp; mlp_human_model_v5_tc_walk33_v54_vicab_common) with TWO changes:
 (i)  AMP reference = the workshop pack (armsym1 workshop teacher on human_model_v3.6, converted to v5.4; e13 data/ws_pack_v54_r1.pt,
      its cadence labels and AMP weight cells, pinned by the launcher via V50_MOTION / HC_V50_LABELS / HC_V50_AMP_CELLS) and the
      discriminator sees the WHOLE body (26 bodies: + Torso, Spine, Chest, Neck, L/R Thorax, L/R Shoulder). The discriminator
      input grows 537 -> 777, so the launcher starts the discriminator fresh (actor, critic, disc critic load from the parent).
 (ii) ws_pose_track (protomotions/envs/control/human_target_wsref.py): phase-indexed whole-body joint-angle tracking of the
      workshop table (e13 data/ws_phase_table_r1.npz, HC_WS_TABLE), tol = max(stride SD, 3 deg), upper_score mix 0.5 span 16,
      weight WS_WEIGHT = 4.0 = 30 % of the task weight sum (13.23), 2.5 x the next largest term (posture_means 1.6): the DOMINANT
      task term this round; protected (on in every stage).
Human data still wins: human_angles (WBDS Hip_y, Knee_y, Ankle_y, Hip_x; 1.5) is unchanged and those 8 DOFs are NOT in
ws_pose_track (e13 evaluation/wbds_disagreement_r1.csv: the workshop curves differ from WBDS by > 1 SD on every one of them,
ankle offset -3.4..-4.1 SD, hip adduction offset -2.3..-3.0 SD). Kinetic terms unchanged. Arm / head terms on.
The reference is a policy's motion on an older plant, NOT human data: style / posture prior only; the hold-out-human validator
stays the judge.
"""
import os

from examples.experiments.steering import mlp_human_model_v3_teacher_se_v1_s5amp as _disc
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 as _a
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1 as _ab
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import VIC_CONT, VIC_REWARDS, S_LOGSTD, add_vic_cont  # noqa: F401
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.control.human_target_wsref import HumanTargetWsPoseSymVicSteeringConfig
from protomotions.envs.mdp_component import MdpComponent
import dataclasses

VIC = VIC_CONT                                                    # the launcher checks the steering against the recipe's VIC
WS_WEIGHT = 4.0
WS_TOL_FLOOR_DEG, WS_MIX, WS_SPAN, WS_OUT_TOL = 3.0, 0.5, 16.0, 1.5
DISC_SET = "ws_all"
HUMAN_ANGLE_DOFS = tuple(f"{s}_{j}" for s in "LR" for j in ("Hip_y", "Knee_y", "Ankle_y", "Hip_x"))   # scored by human_angles (WBDS)
LOCKED_DOFS = tuple(f"{s}_{j}" for s in "LR" for j in ("Elbow_x", "Elbow_z", "Hand_x", "Hand_y", "Hand_z"))  # range 1 deg
TOE_DOFS = ("L_Toe_y", "R_Toe_y")                                # old / v5 toe axes differ by 17 deg (e13 README)
V54_DOFS = ("L_Hip_y", "L_Hip_x", "L_Hip_z", "L_Knee_y", "L_Ankle_y", "L_Subtalar_x", "L_Toe_y", "R_Hip_y", "R_Hip_x", "R_Hip_z",
            "R_Knee_y", "R_Ankle_y", "R_Subtalar_x", "R_Toe_y", "Torso_y", "Torso_x", "Torso_z", "Spine_y", "Spine_x", "Spine_z",
            "Chest_y", "Chest_x", "Chest_z", "Neck_y", "Neck_x", "Neck_z", "Head_y", "Head_x", "Head_z", "L_Thorax_x", "L_Thorax_y",
            "L_Thorax_z", "L_Shoulder_y", "L_Shoulder_x", "L_Shoulder_z", "L_Elbow_y", "L_Elbow_x", "L_Elbow_z", "L_Wrist_z",
            "L_Wrist_x", "L_Wrist_y", "L_Hand_x", "L_Hand_y", "L_Hand_z", "R_Thorax_x", "R_Thorax_y", "R_Thorax_z", "R_Shoulder_y",
            "R_Shoulder_x", "R_Shoulder_z", "R_Elbow_y", "R_Elbow_x", "R_Elbow_z", "R_Wrist_z", "R_Wrist_x", "R_Wrist_y", "R_Hand_x",
            "R_Hand_y", "R_Hand_z")
WS_DOFS = tuple(d for d in V54_DOFS if d not in HUMAN_ANGLE_DOFS + LOCKED_DOFS + TOE_DOFS)          # 39 DOFs


def _need(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"v54 wsref recipe: {name} is not set")
    return value


def ws_fields():
    return dict(ws_table_file=_need("HC_WS_TABLE"), ws_table_sha256=_need("HC_WS_TABLE_SHA"), ws_dofs=WS_DOFS,
                ws_tol_floor_deg=WS_TOL_FLOOR_DEG, ws_linear_mix=WS_MIX, ws_span=WS_SPAN, ws_out_of_range_tol=WS_OUT_TOL)


def add_ws_reward(cfg):
    assert "ws_pose_track" not in cfg.reward_components
    cfg.reward_components["ws_pose_track"] = MdpComponent(
        compute_func=value_reward, dynamic_vars={"value": steering_path("ht_ws_pose")}, static_params={"weight": WS_WEIGHT})
    cfg.reward_curriculum = dataclasses.replace(
        cfg.reward_curriculum, protected_terms=tuple(cfg.reward_curriculum.protected_terms) + ("ws_pose_track",))
    return cfg


def whole_body_disc(robot_cfg):
    """All 26 bodies in the discriminator (the v50 set drops the 8 trunk / girdle bodies)."""
    names = list(robot_cfg.kinematic_info.body_names)
    if len(names) != 26:
        raise RuntimeError(f"v54 wsref recipe: expected 26 bodies, got {len(names)}")
    _disc.BODY_SETS[DISC_SET] = list(range(len(names)))
    _disc.DISC_BODIES = DISC_SET


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    _ab.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)
    whole_body_disc(robot_cfg)


def env_config(robot_cfg, args):
    return add_ws_reward(add_vic_cont(_a.env_config(robot_cfg, args), HumanTargetWsPoseSymVicSteeringConfig, ws_fields()))


def agent_config(robot_cfg, env_cfg, args):
    return _ab.agent_config(robot_cfg, env_cfg, args)
