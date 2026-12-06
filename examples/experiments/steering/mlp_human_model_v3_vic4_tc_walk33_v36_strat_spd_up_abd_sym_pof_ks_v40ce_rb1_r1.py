# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""rb1 candidate (2026-12-06, human-controller server; user: "데이터셋 정제부터 단 진행하고 바로 티쳐학습",
"순서 싹 진행 ㄱㄱ 티쳐 학습까지"). Candidate tag only, no version name.

The pof_ks_v40ce recipe with the server Q setting (launch with HC_METAB_WEIGHT=0, HC_CADENCE_W=0.6,
HC_CADENCE_SCALE=0.15), trained on the heel-fixed foot (human_model_v2.usda ankle prims typed Xform, ProtoMotions
branch rb1_cand_261206) with the first-pass cleaned human references (output/261206/e01_data_refine_rb1):

- human_gait_prior table_file       -> HC_RB1_ANGLE_TABLE   (Q used lencioni2019_..._holdout5.pt)
- pelvis_gait_prior table_file      -> HC_RB1_PELVIS_TABLE  (optional; unset keeps the inherited table)
- steering.v4_moment_table          -> HC_RB1_MOMENT_TABLE
- steering.v4_kinetic_table         -> HC_RB1_KINETIC_TABLE
- steering cadence law f0(v)        -> HC_RB1_CAD_SLOPE * v + HC_RB1_CAD_ICPT (Q: 0.608 v + 1.178)
- AMP cadence condition labels      -> HC_RB1_CAD_LABELS (r080_125) and HC_RB1_CAD_LABELS_BASE (default range), rb1 pack
- foot thresholds for the fixed foot (body origin heights, (Ankle, Toe)):
    stance  0.078 / 0.053 -> HC_RB1_STANCE  (default 0.047 / 0.027)
    strike  0.055 / 0.040 -> HC_RB1_CONTACT (default 0.024 / 0.014)
  The old values sat +10 mm (stance) and -13 / -2.5 mm (strike) from the old foot's flat-stance body heights (Ankle
  67.7 mm, Toe about 42.5 mm); the fixed foot's are 36.4 mm and about 16.3 mm (controller audit c4_heelfix_diag.json,
  armsym1 on the fixed foot), so the same offsets are kept. The ankle lever height v4_kinetic_ankle_height 0.065 m is
  the MJCF value and is now also the simulated foot's.
Every path is required (no silent fallback to the old tables).
"""
import dataclasses
import os

from examples.experiments.steering import mlp_human_model_v3_vic4_tc_walk33_v36_strat_spd_up_abd_sym_pof_ks_v40ce_r1 as _q
from examples.experiments.steering.mlp_human_model_v3_vic4_tc_walk33_v36_strat_spd_up_abd_sym_pof_ks_v40ce_r1 import *  # noqa: F401,F403


def _need(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"rb1 recipe: {name} is not set")
    if name.endswith(("_TABLE", "_LABELS")) and not os.path.isfile(value):
        raise RuntimeError(f"rb1 recipe: {name}={value} does not exist")
    return value


def _pair(name, default):
    return tuple(float(x) for x in os.environ.get(name, default).split(","))


def _labels():
    # The cadence modules read their label files from module globals at call time and check the pack SHA
    # (teacher_cadence_v1_r20 sets them to the d0b8c80d labels); point both at the rb1 pack's labels.
    import examples.experiments.steering.mlp_human_model_v3_c_a7_cadence as _c_a7_cadence
    import examples.experiments.steering.mlp_human_model_v3_teacher_cadence_v1_r3 as _r3
    from pathlib import Path
    _c_a7_cadence.LABEL_FILE = Path(_need("HC_RB1_CAD_LABELS_BASE"))
    _r3.R3_LABEL_FILE = Path(_need("HC_RB1_CAD_LABELS"))


def env_config(robot_cfg, args):
    _labels()
    cfg = _q.env_config(robot_cfg, args)
    cfg.reward_components["human_gait_prior"].static_params["table_file"] = _need("HC_RB1_ANGLE_TABLE")
    if os.environ.get("HC_RB1_PELVIS_TABLE"):
        cfg.reward_components["pelvis_gait_prior"].static_params["table_file"] = _need("HC_RB1_PELVIS_TABLE")
    cfg.control_components["steering"] = dataclasses.replace(
        cfg.control_components["steering"],
        v4_moment_table=_need("HC_RB1_MOMENT_TABLE"),
        v4_kinetic_table=_need("HC_RB1_KINETIC_TABLE"),
        cadence_f0_slope=float(_need("HC_RB1_CAD_SLOPE")),
        cadence_f0_intercept=float(_need("HC_RB1_CAD_ICPT")),
        stance_heights=_pair("HC_RB1_STANCE", "0.047,0.027"),
        foot_contact_heights=_pair("HC_RB1_CONTACT", "0.024,0.014"),
    )
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    _labels()
    cfg = _q.agent_config(robot_cfg, env_cfg, args)
    ref = cfg.reference_obs_components["cadence_cond"]
    params = ref.static_params if hasattr(ref, "static_params") else ref["static_params"]
    params["label_file"] = _need("HC_RB1_CAD_LABELS")
    return cfg
