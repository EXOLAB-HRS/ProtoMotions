"""human_model_v5.4 (2026-12-17, version number approved by the user 2026-12-17): human_model_v5.3 + ONE plant change, K10 short-range
damper on the knee.

K10: a passive joint damper that acts only over a short displacement and then slides (common/dynamics.HumanJointModel
.short_range_torque). Per DOF and physics substep dt, joint velocity qd (raw DOF order and sign):
    z_trial = z + qd dt;  z_new = clip(z_trial, -z_max, +z_max);  tau_sr = -b_short (z_new - z) / dt;  z = z_new
(tau_sr opposes the motion while the bristle follows, 0 while it slides at +-z_max; z [envs, DOF] is 0 at start and after a reset).
R_Knee_y and L_Knee_y: b_short = 1.45 N m s/rad (Zhang et al. 1998 J Biomech 31:71-76, relaxed knee 1.85 N m s/rad, minus the v5.2
K4 viscous 0.40), z_max = 2.25 deg (calibrated on the Zhang small-perturbation B and the Wartenberg pendulum swing count / relaxation
index, human-plant-v2 output/261217/e01_hm53_teacher_walk_check evaluation/screening/knee_short_range_damper_sweep.json); every
other DOF 0 (element absent). Values: per-joint profile fields short_range_damping_nms_per_rad / short_range_window_deg in
profiles/healthy_adult_v5_4.json, documented in its "short_range_damper" block (build_assets.py).
Applied as an explicit passive torque (it has state, so it cannot go into the PhysX implicit damping) in the eager implicit, the
CUDA-graph implicit, the eager explicit and the CUDA-graph explicit paths; counted in human_damping_torques (and so in passive /
applied). Clipped at the profile damping_force_cap_nm on its own (the v5.3 viscous and limit-damping terms are unchanged).
Everything else is v5.3: body (the v5.3 MJCF / USD / joint map files are used as they are, same bytes), DOF order, PD table
(pd_v5_3.json), K7 / K8 / K9, stand pose, observation and action spaces. v5.3 checkpoints load and run on v5.4 unchanged (only the
plant differs).
K10_KNEE_SHORT_RANGE_DAMPER = False (and build_assets rerun) gives the v5.3 plant (tests/common/test_human_model_v54.py).
Record: human-plant-v2 output/261217/e02_hm54_knee_short_range (data/v54_decisions.json).
"""
import json
import os
from pathlib import Path

from ..human_model_v5_3 import model_config as _v53

HERE = Path(__file__).resolve().parent
PROFILE_ID = "human_model_v5_4"
MODEL = {
    "model_id": "human_model_v5.4", "resource_directory": "human_model_v5_4",
    "profile_id": PROFILE_ID, "status": "candidate", "runnable": True,
    # K10 does not touch the body: the v5.3 files are used directly (no copy, so their SHA cannot drift).
    "assets": {"usd": "../human_model_v5_3/assets/human_model_v5_3.usda", "mjcf": "../human_model_v5_3/assets/human_model_v5_3.xml",
               "joint_map": "../human_model_v5_3/joint_map.json"},
    "profile": "profiles/healthy_adult_v5_4.json",
    "kinematic_model_id": PROFILE_ID,
}
K10_KNEE_SHORT_RANGE_DAMPER = True     # False (then rerun build_assets): no short-range damper = the v5.3 plant

stand_keyframe = _v53.stand_keyframe    # same MJCF file
pd_table = _v53.pd_table                # same PD table (pd_v5_3.json)
configure_gains = _v53.configure_gains


def short_range_damper():
    """The K10 block of the profile (law, values, calibration record, stability check, evidence tag)."""
    return json.loads((HERE / MODEL["profile"]).read_text())["short_range_damper"]


COMMAND_LAG_ENV = "HC_HUMAN_COMMAND_LAG"   # "0" / "false" / "off": teacher setting, the K7 command lag is not applied


def command_lag_enabled():
    """True (default): the validated plant, K7 command lag on. False with HC_HUMAN_COMMAND_LAG=0: the TEACHER setting (user decision
    2026-12-18: the teacher is trained without sensory or command delay; delays enter in the next controller stage). With the lag off
    the plant is not the one joint_val_v3 passed: its torque-rise rows (D1) fail, every other row is unchanged."""
    return os.environ.get(COMMAND_LAG_ENV, "1").strip().lower() not in ("0", "false", "off")


def human_model_parameters():
    """v5.3 parameters (K10 lives in the profile joint rows, read by HumanJointModel); without command_lag_s in the teacher setting."""
    out = _v53.human_model_parameters()
    if not command_lag_enabled():
        out.pop("command_lag_s", None)
    return out


def runtime_checks():
    """Called by integration.prepare_simulator before the plant is built."""
    from .build_assets import verify_manifest, K10_DOFS
    verify_manifest()
    _v53.runtime_checks()                       # v5.3 files (manifest) and the old-body environment switches
    rows = json.loads((HERE / MODEL["profile"]).read_text())["joints"]
    present = any("short_range_damping_nms_per_rad" in rows[n] for n in K10_DOFS)
    if present != bool(K10_KNEE_SHORT_RANGE_DAMPER):
        raise ValueError("human_model_v5.4: K10_KNEE_SHORT_RANGE_DAMPER does not match profiles/healthy_adult_v5_4.json "
                         "(rerun human_model_v5_4.build_assets)")


def robot_config():
    """The v5.3 robot config with the v5.4 profile (same body, assets, PD table, stand pose, parameters)."""
    from ..common.integration import apply_metadata
    robot = _v53.robot_config()
    robot.human_model_profile = PROFILE_ID
    robot.human_model_parameters = human_model_parameters()
    apply_metadata(robot)
    return robot
