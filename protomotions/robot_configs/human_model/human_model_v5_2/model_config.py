"""human_model_v5.2 CANDIDATE (2026-12-16, name requested by the user): plant changes K1-K6 layered on human_model_v5.1.

Same body, DOF order, PD table (profiles/pd_v5_2.json = copy of pd_v5_1.json), stand pose and asset builder as v5.1; changes:
  passive_v5_2.py  K1 plantarflexor + gastrocnemius refit, K2 J2 end-range cap at the outer anchor, K6 end-range terms (off,
                   anchors pending)
  profiles/healthy_adult_v5_2.json  K3 hip abduction cap 81.04 N m, K4 viscous damping, K5 ROM (written by build_assets.py)
  assets/human_model_v5_2.xml  K5 ankle dorsiflexion 40 deg / knee hyperextension 10 deg limits (derived from the v5.1 MJCF)
Not changed: PD target table (referent command), activation dynamics (implicit drive), foot contact.
Record: human-controller output/261216/e03_hm52_plant_update. The v5.1 / v5.0 text of human_model_v5_1/model_config.py applies
with the v5_2 file names.
"""
import json
import math
import os
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE_ID = "human_model_v5_2"
MODEL = {
    "model_id": "human_model_v5.2", "resource_directory": "human_model_v5_2",
    "profile_id": PROFILE_ID, "status": "candidate", "runnable": True,
    "assets": {"usd": "assets/human_model_v5_2.usda", "mjcf": "assets/human_model_v5_2.xml", "joint_map": "joint_map.json"},
    "profile": "profiles/healthy_adult_v5_2.json",
    "kinematic_model_id": PROFILE_ID,
}
CONTACT_CAPACITY = 16                     # contact points buffered per foot link (4 spheres + foot_core on an Ankle link)
# Engineering choice, not a human measurement (2026-12-09, e09 review_r1 item 2): the stand / reset pose holds the arms at 8 deg
# abduction, like the PD offset in pd_v5_0.json, so the wrist clears the thigh. The MJCF keyframe keeps 0.8 deg (its SHA is
# pinned by the motion pack).
STAND_SHOULDER_ABDUCTION_DEG = 8.0
OLD_BODY_ENV = ("HC_TRAIN_ARM_SHIFT_END", "HC_ARM_FIX")      # move Shoulder_x in the old T-pose zero


def stand_keyframe():
    """(root height m, root quaternion xyzw, {dof: rad}) of the MJCF keyframe "stand"."""
    import xml.etree.ElementTree as ET
    root = ET.parse(HERE / MODEL["assets"]["mjcf"]).getroot()
    q = [float(x) for x in root.find(".//key[@name='stand']").get("qpos").split()]
    # qpos order = bodies depth first, joints per body (the <actuator> list and the raw text order are toe-first)
    names = [j.get("name") for b in root.find("worldbody").iter("body") for j in b.findall("joint") if j.get("type") == "hinge"]
    if len(q) != 7 + len(names):
        raise ValueError("stand keyframe does not match the hinge list")
    return q[2], (q[4], q[5], q[6], q[3]), dict(zip(names, q[7:]))


def pd_table():
    return json.loads((HERE / "profiles/pd_v5_2.json").read_text())["joints"]


def human_model_parameters():
    from ..human_model_v4_0.model_config import series_elastic
    from .passive_v5_2 import ACTIVE_STRENGTH_SCALE, knee_plantarflexion_coupling, limit_damping, passive_exponentials
    out = dict(passive_exponentials=passive_exponentials(), limit_damping=limit_damping(),
               active_strength_scale=deepcopy(ACTIVE_STRENGTH_SCALE), series_elastic=series_elastic())
    coupling = knee_plantarflexion_coupling()
    if coupling is not None:
        out["knee_plantarflexion_coupling"] = coupling
    return out


def configure_gains(robot):
    from protomotions.robot_configs.base import ControlType
    robot.control.control_type = ControlType.PROPORTIONAL
    for name, row in pd_table().items():
        robot.control.control_info[name].stiffness = row["kp"]
        robot.control.control_info[name].damping = row["kd"]


def runtime_checks():
    """Called by integration.prepare_simulator before the plant is built."""
    from .build_assets import verify_manifest
    verify_manifest()
    bad = [k for k in OLD_BODY_ENV if os.environ.get(k)]
    if bad:
        raise ValueError(f"{bad} shift the old (T-pose zero) Shoulder_x targets; unset them for human_model_v5.2")


def robot_config():
    import torch
    from protomotions.components.pose_lib import ControlInfo
    from protomotions.robot_configs.base import ControlConfig, ControlType, RobotAssetConfig
    from protomotions.robot_configs.smpl import SmplRobotConfig
    from ..common.integration import apply_metadata
    height, quat, pose = stand_keyframe()
    pose["L_Shoulder_x"] = math.radians(STAND_SHOULDER_ABDUCTION_DEG)
    pose["R_Shoulder_x"] = -math.radians(STAND_SHOULDER_ABDUCTION_DEG)
    robot = SmplRobotConfig(
        human_model_profile=PROFILE_ID, human_model_usd_joint_mode="anatomical",
        human_model_parameters=human_model_parameters(),
        default_root_height=height, default_dof_pos=pose,
        control=ControlConfig(control_type=ControlType.PROPORTIONAL, override_control_info={
            ".*": ControlInfo(stiffness=500.0, damping=50.0, effort_limit=500.0, velocity_limit=100.0)}),
        asset=RobotAssetConfig(
            asset_root=str(HERE / "assets"), asset_file_name="human_model_v5_2.xml", usd_asset_file_name="human_model_v5_2.usda",
            usd_bodies_root_prim_path="/World/envs/env_.*/Robot/bodies/", self_collisions=True, max_linear_velocity=1000.0,
            max_angular_velocity=1000.0, angular_damping=0.0, linear_damping=0.0))
    robot.default_root_rot = torch.tensor(quat, dtype=torch.float32)          # xyzw, read by get_default_robot_reset_state
    table, names = pd_table(), robot.kinematic_info.dof_names
    robot.pd_action_table = {k: torch.deg2rad(torch.tensor([table[n][f"{k}_deg"] for n in names], dtype=torch.float32))
                             for k in ("offset", "scale")}                     # read by make_pd_action_config
    robot.contact_data_capacity = CONTACT_CAPACITY
    configure_gains(robot)
    apply_metadata(robot)
    return robot
