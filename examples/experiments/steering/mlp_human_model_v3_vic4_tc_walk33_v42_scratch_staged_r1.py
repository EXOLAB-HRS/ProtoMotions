# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""v42 scratch staged candidate (2026-12-08, human-controller server; user decision 12-08: next base teacher on
human_model_v4.2 from scratch, cadence ratio 0.8-1.35, close the "no steps = cadence 1" hole, AMP labels on the
reward's absolute law, two-stage training with arm / head terms on in every stage). Candidate only, no version name.
Experiment name for teacher_followup.py: vic4-tc-walk33-v42-scratch-staged-r1 (root-repo registration still needed,
see output/261208/e06_v42_training_prep/README.md).

Parent recipe: ..._pof_ks_v40ce_rb1_r1 (rb1 tables / law / foot heights from HC_RB1_* env), changed as follows.

1. cadence_tracking reads ctx.steering.cadence_missing: 0 (not 1) when the command is walking, cadence_valid is False
   and no alternating strike for CADENCE_GRACE_S since the latest reset / resample / stop->walk / strike
   (CadenceSteeringConfig.cadence_missing_grace_s). 1.5 s > the slowest commanded step period 1 / (0.8 f0(0.3)) = 1.21 s.
2. Cadence ratio command 0.8-1.35 (was 0.8-1.25); the AMP labels must be clamped to the same range and labelled down to
   cadence_min_speed 0.3: HC_RB1_CAD_LABELS and HC_RB1_CAD_LABELS_BASE both point at the r080_135 ms03 file
   (e06 scripts/cadence_labels_abs_v42.py). check_cadence_labels() then fails the run at startup unless the labels'
   law = the steering law (HC_RB1_CAD_SLOPE / ICPT), normalisation "none", pack SHA = --motion, range = 0.8-1.35 and
   min speed = 0.3.
3. Two-stage reward curriculum (EnvConfig.reward_curriculum, envs/reward_curriculum.py). Stage 1: command tracking,
   cadence, AMP, stability, VIC regularisers and the arm / head terms. Stage 2 adds STAGE2_TERMS (human lower-limb
   priors: joint angles, moments, GRF / CoP, landing knee, pelvis, ankle-strategy band cost, L/R symmetry), each at
   its parent weight, ramped over HC_V42_RAMP_EPOCHS. Switch (default "criterion"): after HC_V42_SWITCH_MIN_EPOCH,
   when for HC_V42_SWITCH_PATIENCE consecutive epochs the training envs' steady walking env-steps have speed ratio
   sum(v) / sum(v*) > 0.7 and stepping fraction (cadence_valid with an alternating strike in the last 1.5 s) > 0.8;
   fallback at HC_V42_SWITCH_MAX_EPOCH. HC_V42_STAGE_MODE=epoch switches at HC_V42_SWITCH_EPOCH instead.
   vic_upper_prior (v4_upper_table), head_roll_stability and head_angular_stability are protected: never staged, weight
   > 0 checked here and in RewardCurriculum.
4. Speed settle cap (ContinuousSteeringConfig.transition_settle_max_seconds, HC_V42_SETTLE_MAX_S, default 2.0 s; "none"
   = parent behaviour): a speed command the policy never reaches no longer keeps the transition open for ever.
5. Plant provenance and contacts: asset SHA over the composed USD layer stack (human_model_asset_sha_mode "stack"),
   contact buffer >= 16 points per foot prim (contact_data_capacity, HC_CONTACT_CAPACITY).

human_model_v4.2 asset (built 12-08, protomotions/robot_configs/human_model/human_model_v4_2, robot name
human_model_v4_2): set HC_V42_USD to its root layer human_model_v4_2/assets/human_model_v4_2.usda; the robot must be
human_model_v4_2 and the loaded plant must be that file or have the same layer stack (checked at simulator creation).
HC_V42_ALLOW_NO_ASSET=1 still allows a CPU / smoke run on another plant (printed loudly).
6. Motion pack model (12-08): with the human_model_v4_2 robot the --motion pack must be a human_model_v4_2 pack (model_id
   and the SHA of human_model_v4_2.xml in human_model_metadata). Until the AMASS packs are re-retargeted onto v4.2,
   HC_V42_ALLOW_V2_PACK=1 lets a smoke run on a human_model_v2 pack (old ROM / box-foot retargeting), printed loudly.
"""
import dataclasses
import os
from pathlib import Path

from examples.experiments.steering import mlp_human_model_v3_vic4_tc_walk33_v36_strat_spd_up_abd_sym_pof_ks_v40ce_rb1_r1 as _rb1
from examples.experiments.steering.mlp_human_model_v3_vic4_tc_walk33_v36_strat_spd_up_abd_sym_pof_ks_v40ce_rb1_r1 import *  # noqa: F401,F403
import examples.experiments.steering.mlp_human_model_v3_teacher_cadence_v1_r3 as _r3
from protomotions.envs.context_views import EnvContext
from protomotions.envs.obs.cadence_label_check import check_cadence_labels
from protomotions.envs.reward_curriculum import ARM_HEAD_TERMS, RewardCurriculumConfig

# root .usda of the v4.2 body: protomotions/robot_configs/human_model/human_model_v4_2/assets/human_model_v4_2.usda
V42_USD_ENV = "HC_V42_USD"
V42_USD_PLACEHOLDER = "<<human_model_v4.2 root .usda: set HC_V42_USD>>"
V42_PROFILE = "human_model_v4_2"

RATIO_RANGE = (0.8, 1.35)
CADENCE_MIN_SPEED = 0.3          # reward side (teacher_se_v1_s3); the labels must use the same
CADENCE_GRACE_S = float(os.environ.get("HC_V42_CADENCE_GRACE_S", "1.5"))
_settle = os.environ.get("HC_V42_SETTLE_MAX_S", "2.0")
SETTLE_MAX_S = None if _settle.lower() == "none" else float(_settle)
CONTACT_CAPACITY = int(os.environ.get("HC_CONTACT_CAPACITY", "16"))
STAGE2_TERMS = tuple(t for t in os.environ.get(
    "HC_V42_STAGE2_TERMS",
    "human_gait_prior,vic_moment_prior,vic_kinetic_prior,knee_strike_prior,pelvis_gait_prior,vic_strategy_cost,gait_symmetry",
).split(",") if t)


def _opt_int(name, default):
    v = os.environ.get(name, default)
    return None if v in (None, "", "none") else int(v)


def curriculum_config():
    mode = os.environ.get("HC_V42_STAGE_MODE", "criterion")
    return RewardCurriculumConfig(
        stage2_terms=STAGE2_TERMS,
        mode=mode,
        switch_epoch=_opt_int("HC_V42_SWITCH_EPOCH", None),
        min_epoch=int(os.environ.get("HC_V42_SWITCH_MIN_EPOCH", "200")),
        max_epoch=_opt_int("HC_V42_SWITCH_MAX_EPOCH", "1500"),
        speed_ratio_min=float(os.environ.get("HC_V42_SPEED_RATIO_MIN", "0.7")),
        stepping_min=float(os.environ.get("HC_V42_STEPPING_MIN", "0.8")),
        patience=int(os.environ.get("HC_V42_SWITCH_PATIENCE", "5")),
        ramp_epochs=int(os.environ.get("HC_V42_RAMP_EPOCHS", "100")),
        protected_terms=ARM_HEAD_TERMS,
    )


def _label_file():
    labels = os.environ.get("HC_RB1_CAD_LABELS", "")
    base = os.environ.get("HC_RB1_CAD_LABELS_BASE", "")
    if not labels or Path(labels).resolve() != Path(base or "/nonexistent").resolve():
        raise RuntimeError("v42 recipe: HC_RB1_CAD_LABELS and HC_RB1_CAD_LABELS_BASE must both name the 0.8-1.35 "
                           f"absolute-law label file (got {labels!r} / {base!r})")
    return labels


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    _rb1.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)
    robot_cfg.human_model_asset_sha_mode = "stack"
    robot_cfg.contact_data_capacity = CONTACT_CAPACITY
    usd = os.environ.get(V42_USD_ENV, "")
    if usd:
        if not Path(usd).is_file():
            raise RuntimeError(f"v42 recipe: {V42_USD_ENV}={usd} does not exist")
        if getattr(robot_cfg, "human_model_profile", None) != V42_PROFILE:
            raise RuntimeError(f"v42 recipe: {V42_USD_ENV} is set but the robot profile is "
                               f"{getattr(robot_cfg, 'human_model_profile', None)!r}, not {V42_PROFILE} (--robot-name human_model_v4_2)")
        robot_cfg.human_model_expected_usd = str(Path(usd).resolve())
    elif os.environ.get("HC_V42_ALLOW_NO_ASSET") == "1":
        print(f"[v42] WARNING {V42_USD_PLACEHOLDER}: running on the launcher's current plant, NOT human_model_v4.2 "
              "(HC_V42_ALLOW_NO_ASSET=1)", flush=True)
    else:
        raise RuntimeError(f"v42 recipe: {V42_USD_PLACEHOLDER}; set {V42_USD_ENV} to the v4.2 root .usda "
                           "(or HC_V42_ALLOW_NO_ASSET=1 for a smoke on the current plant)")


def check_pack_model(motion_file, robot_cfg):
    """human_model_v4_2 robot: the pack must be retargeted on v4.2 (model_id + SHA of human_model_v4_2.xml).
    HC_V42_ALLOW_V2_PACK=1: explicit smoke bypass for a human_model_v2 pack, printed loudly. Other robots: no check."""
    if getattr(robot_cfg, "human_model_profile", None) != V42_PROFILE:
        return "not checked (robot is not human_model_v4_2)"
    import hashlib
    import torch
    from protomotions.robot_configs.human_model.human_model_v2.kinematic_models import kinematic_mjcf
    meta = torch.load(motion_file, map_location="cpu", weights_only=False).get("human_model_metadata", {})
    got, want = meta.get("model_id"), hashlib.sha256(kinematic_mjcf(V42_PROFILE).read_bytes()).hexdigest()
    if got == V42_PROFILE and meta.get("asset_sha256") == want:
        return "ok (human_model_v4_2 pack)"
    if os.environ.get("HC_V42_ALLOW_V2_PACK") == "1" and got == "human_model_v2":
        for _ in range(3):
            print(f"[v42] WARNING HC_V42_ALLOW_V2_PACK=1: motion pack {motion_file} is a human_model_v2 pack (old ROM, box-foot "
                  "retargeting) on the human_model_v4_2 robot; SMOKE ONLY, not a v4.2 training run", flush=True)
        return "BYPASSED (HC_V42_ALLOW_V2_PACK=1, human_model_v2 pack)"
    raise RuntimeError(f"v42 recipe: motion pack model {got!r} / asset {str(meta.get('asset_sha256'))[:12]} is not a "
                       f"human_model_v4_2 pack (want asset {want[:12]}); re-retarget onto v4.2 or set HC_V42_ALLOW_V2_PACK=1 "
                       "for a smoke")


def env_config(robot_cfg, args):
    labels = _label_file()
    print(f"[v42] motion pack model check: {check_pack_model(args.motion_file, robot_cfg)}", flush=True)
    _r3.RATIO_RANGE = RATIO_RANGE      # read by r3.env_config (label rho_range check and the steering command range)
    cfg = _rb1.env_config(robot_cfg, args)
    s = cfg.control_components["steering"]
    if (s.cadence_ratio_min, s.cadence_ratio_max) != RATIO_RANGE or s.cadence_min_speed != CADENCE_MIN_SPEED:
        raise RuntimeError(f"v42 recipe: steering ratio {(s.cadence_ratio_min, s.cadence_ratio_max)} / min speed "
                           f"{s.cadence_min_speed}, expected {RATIO_RANGE} / {CADENCE_MIN_SPEED}")
    cfg.control_components["steering"] = s = dataclasses.replace(
        s, cadence_missing_grace_s=CADENCE_GRACE_S, transition_settle_max_seconds=SETTLE_MAX_S)
    check_cadence_labels(labels, args.motion_file, float(s.cadence_f0_slope), float(s.cadence_f0_intercept),
                         RATIO_RANGE, CADENCE_MIN_SPEED, require_data=True)
    cfg.reward_components["cadence_tracking"].dynamic_vars["cadence_missing"] = EnvContext.steering.cadence_missing
    # Project rule (AGENTS.md 2026-11-09): arm and head terms on in every stage.
    rc = cfg.reward_components
    for term in ARM_HEAD_TERMS:
        if term not in rc or not float(rc[term].static_params.get("weight", 0)) > 0:
            raise RuntimeError(f"v42 recipe: {term} must be on (weight > 0)")
    if not s.v4_upper_table:
        raise RuntimeError("v42 recipe: vic_upper_prior needs steering.v4_upper_table")
    cfg.reward_curriculum = curriculum_config()
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    labels = _label_file()
    cfg = _rb1.agent_config(robot_cfg, env_cfg, args)
    ref = cfg.reference_obs_components["cadence_cond"]
    params = ref.static_params if hasattr(ref, "static_params") else ref["static_params"]
    if Path(params["label_file"]).resolve() != Path(labels).resolve():
        raise RuntimeError(f"v42 recipe: AMP label file {params['label_file']} != checked {labels}")
    return cfg
