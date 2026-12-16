"""human_model_v5.3 (2026-12-16, name approved by the user): human_model_v5.2 + ONE plant change, K7 referent-command lag.

K7: the PD target seen by the drive is a low-passed copy of the policy command with a saturation pre-clip
(common/dynamics.HumanJointModel.filter_command): two cascaded first-order stages, time constant T each (command_lag_s = T,
command_lag_stages = 2), input c_sat = the command, or the target that just saturates the cap (including the kd qd term) where the
drive is clipped; on consecutive clipped substeps the stages move with that target, so a saturated command gives the cap
whatever the motion.
Drive target = stage 2 (implicit, graphed implicit, explicit and SEE paths); kp / kd act at once about it. Maximal isometric step:
cap (1 - (1 + t/T) e^(-t/T)). T (all DOFs) is in profiles/healthy_adult_v5_3.json "command_lag" (least-squares fit by
build_assets.py on five Salvaggio 2026 knee extension numbers; knee only calibrated, other joints ASSUMPTION).
On SEE joints (ankle) the pre-clip is taken at the engaged CE angle (HumanJointModel.pd_reference), so the tendon reaches the cap.
K8: command range reaches the strength cap: profiles/pd_v5_3.json = pd_v5_2.json with scale_deg raised (Ankle_y 74.4 -> 139,
Subtalar_x 50 -> 126, Toe_y 90 -> 129 deg, L and R; computed by build_assets.py from the model; offset / kp / kd unchanged) so that
every leg DOF can command its full active cap at the neutral posture. v5.2 checkpoints are not action-compatible on these DOFs.
K9: ankle series-elastic strength cap at this substep's CE velocity (semi-implicit secant in common/dynamics._see_substep,
closed form in series_elastic.channel_step) with the lengthening side floored at the isometric cap (_caps_at_ce); the v5.2 explicit
cap chattered (period 2) or ran away when the CE sat at its cap. Switch K9_SEE_CAP_SEMI_IMPLICIT (series_elastic config key
cap_semi_implicit; absent in v4.0-v5.2 = off, byte-identical).
Everything else (body, DOF order, offsets and gains, passive terms = passive_v5_2, stand pose, assets derived from the pinned v5.2
files apart from names / profile id / K7 block / K8 scales) is v5.2.
K7_COMMAND_LAG = False (model_config) and build_assets.K8_COMMAND_REACHES_CAP = False give the v5.2 plant (tests/common/test_human_model_v53.py).
Record: human-plant-v2 output/261216/e06_val_strengthen_hm53 (data/v53_decisions.json).
"""
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE_ID = "human_model_v5_3"
MODEL = {
    "model_id": "human_model_v5.3", "resource_directory": "human_model_v5_3",
    "profile_id": PROFILE_ID, "status": "candidate", "runnable": True,
    "assets": {"usd": "assets/human_model_v5_3.usda", "mjcf": "assets/human_model_v5_3.xml", "joint_map": "joint_map.json"},
    "profile": "profiles/healthy_adult_v5_3.json",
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
    return json.loads((HERE / "profiles/pd_v5_3.json").read_text())["joints"]


K7_COMMAND_LAG = True        # False: no command lag = the v5.2 plant
K9_SEE_CAP_SEMI_IMPLICIT = True   # False: ankle SEE strength cap at the previous substep's CE velocity (v4.0-v5.2)


def command_lag():
    """The K7 block of the profile (time constant, calibration numbers, evidence tag)."""
    return json.loads((HERE / MODEL["profile"]).read_text())["command_lag"]


def human_model_parameters():
    """v5.2 parameters (passive_v5_2, ankle SEE) + command_lag_s (K7)."""
    from ..human_model_v5_2.model_config import human_model_parameters as v52_parameters
    out = v52_parameters()
    if K7_COMMAND_LAG:
        out["command_lag_s"] = float(command_lag()["time_constant_s"])
    if K9_SEE_CAP_SEMI_IMPLICIT:
        out["series_elastic"]["cap_semi_implicit"] = True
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
        raise ValueError(f"{bad} shift the old (T-pose zero) Shoulder_x targets; unset them for human_model_v5.3")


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
            asset_root=str(HERE / "assets"), asset_file_name="human_model_v5_3.xml", usd_asset_file_name="human_model_v5_3.usda",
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
