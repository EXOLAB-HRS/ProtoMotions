"""human_model_v4.2 (candidate, 2026-12-08; name approved by the user): the human_model_v4.0 plant (v3.6 strength ceilings,
v3.5 de Leva mass properties, v3.1 collision filtering, ankle + knee series elastic elements, PD gains) on a new body:

  1. Sphere-contact foot (foot_design.py; reviewed output/261208/e02_sphere_foot_candidate): 6 spheres per foot (heel x2
     r 30 mm, metatarsal heads x2 concentric with the MTP axis, toes x2 r 15 mm), ankle box sole +30 mm, toe box sole
     +25 mm and its rear face cut back to the MTP origin. Flat-stance sole plane, foot length and heights = the box foot.
  2. Human-range joint limits (profiles/healthy_adult_v4_2.json; reviewed output/261208/e04_rom_audit_v42): Hip_y upper 30,
     Knee_y lower -9 (backstop), Ankle_y lower -16, Subtalar eversion 30, Thorax_x 25 / Thorax_y 20 / Thorax_z 20,
     Wrist_z radial 25 (16 limit values, L/R).
  3. Knee hyperextension soft stop: passive_v4_2.py = the v3.4 passive set + one exponential stop per side (1 N m at the
     side's anatomical straight knee, 40 N m at 3 deg past it), plus one-sided knee limit damping LIMIT_DAMPING (OpenSim
     CoordinateLimitForce damping 0.25 N m s/deg = 14.32 N m s/rad past the anatomical straight knee, common/dynamics.py).

Assets (build_assets.py, the only writer): human_model_v4_2_base.usda (v2 geometry + foot + limits) <- sublayer of
human_model_v4_2_collision.usda (byte copy of the v3.1 overlay) <- sublayer of human_model_v4_2.usda (byte copy of the
v3.5 mass overlay = the root layer the plant loads). MJCF human_model_v4_2.xml (kinematic, robot asset) and
human_model_v4_2_bsp.xml (v3.5 masses). The stack resolves entirely inside human_model_v4_2/, so no v2 / v3.x limit loads.

Everything else is identical to human_model_v4.0: robot_config() builds the v4.0 config and changes only the profile
(human_model_v4_2), the asset files, the passive set and adds limit_damping. The v4.0 tendon config (series_elastic, its
"model" tag stays "human_model_v4.0" = the tendon spec) is not touched.
"""
from copy import deepcopy

MODEL = {
    "model_id": "human_model_v4.2", "resource_directory": "human_model_v4_2",
    "profile_id": "human_model_v4_2", "status": "candidate", "runnable": True,
    "assets": {"usd": "assets/human_model_v4_2.usda",                       # root of the composed stack (HC_V42_USD)
               "base_usd": "assets/human_model_v4_2_base.usda",             # role of human_model_v2.usda
               "collision_usd": "assets/human_model_v4_2_collision.usda",   # role of human_model_v3_1.usda
               "mjcf": "assets/human_model_v4_2.xml",                       # role of human_model_v2.xml (kinematic)
               "mjcf_bsp": "assets/human_model_v4_2_bsp.xml",               # role of human_model_v3_5.xml (masses)
               "joint_map": "joint_map.json"},
    "profile": "profiles/healthy_adult_v4_2.json",
    "kinematic_model_id": "human_model_v4_2",
}

# One-sided knee damping past each side's anatomical straight knee (Knee_y R -4.7663 / L -5.6123 deg; e04 knee_stop_verify)
LIMIT_DAMPING = {
    "L_Knee_y": {"theta0_deg": -5.6123, "side": "lower", "damping_nms_per_rad": 14.3239, "ramp_deg": 0.5},
    "R_Knee_y": {"theta0_deg": -4.7663, "side": "lower", "damping_nms_per_rad": 14.3239, "ramp_deg": 0.5},
}


def passive_exponentials():
    from .passive_v4_2 import PASSIVE_EXPONENTIALS
    return deepcopy(PASSIVE_EXPONENTIALS)


def limit_damping():
    return deepcopy(LIMIT_DAMPING)


def asset_root():
    from pathlib import Path
    return Path(__file__).resolve().parent / "assets"


def robot_config():
    from protomotions.components.pose_lib import extract_kinematic_info
    from ..human_model_v4_0.model_config import robot_config as v40_config
    from ..common.integration import apply_metadata
    robot = v40_config()
    robot.human_model_profile = "human_model_v4_2"
    root = asset_root()
    robot.asset.asset_root = str(root)
    robot.asset.asset_file_name = "human_model_v4_2.xml"
    robot.asset.usd_asset_file_name = "human_model_v4_2_base.usda"   # integration.prepare_simulator selects the stack
    # Kinematic metadata of the v4.2 MJCF (same bodies / joints / order as v2; apply_metadata sets the profile limits).
    info = extract_kinematic_info(str(root / robot.asset.asset_file_name))
    if info.dof_names != robot.kinematic_info.dof_names or info.body_names != robot.kinematic_info.body_names:
        raise RuntimeError("human_model_v4.2 MJCF changed the DOF / body order")
    robot.kinematic_info = info
    # Legacy restore (PROTOMOTIONS_HUMAN_MODEL=legacy) puts back the MJCF limits and the MJCF effort limits: keep the
    # MJCF efforts saved by the first apply_metadata (SmplRobotConfig.__post_init__), with the v4.2 MJCF limits.
    _, _, mjcf_effort = robot._human_model_original_limits
    robot._human_model_original_limits = (info.dof_limits_lower.clone(), info.dof_limits_upper.clone(), dict(mjcf_effort))
    robot.human_model_parameters = dict(robot.human_model_parameters, passive_exponentials=passive_exponentials(),
                                        limit_damping=limit_damping())
    apply_metadata(robot)
    return robot
