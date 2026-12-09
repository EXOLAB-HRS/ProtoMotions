"""human_model_v5.0 package: files, USD = MJCF limits / filters, stand pose, strength, passive set, PD table, guards."""
import math

import pytest
import torch

from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
from protomotions.robot_configs.human_model.common.profile import load_profile
from protomotions.robot_configs.human_model.human_model_v5_0 import build_assets as BA
from protomotions.robot_configs.human_model.human_model_v5_0 import model_config as MC
from protomotions.robot_configs.human_model.human_model_v5_0 import passive_v5_0 as PV
from protomotions.robot_configs.human_model.registry import get_model


@pytest.fixture(scope="module")
def robot():
    from protomotions.robot_configs.factory import robot_config
    return robot_config("human_model_v5_0")


def joint_model(robot, dtype=torch.float64):
    p = {k: v for k, v in robot.human_model_parameters.items() if k != "series_elastic"}
    return HumanJointModel(load_profile("human_model_v5_0"), robot.kinematic_info.dof_names, "cpu", dtype, **p)


def test_files_and_registry():
    man = BA.verify_manifest()
    assert man["inputs"]["mjcf"]["sha256"] == BA.MJCF_SHA256 and len(man["body_pairs_filtered"]) == 31
    assert len(man["ground_only_shapes"]) == 14 and abs(man["total_mass_kg"] - 63.313949) < 1e-5
    for name in ("human_model_v5.0", "human_model_v5_0"):
        m = get_model(name)
        assert m.model_id == "human_model_v5.0" and all(m.asset_path(k).is_file() for k in ("usd", "mjcf", "joint_map"))


def test_runtime_usd_validation():
    pytest.importorskip("pxr")
    from protomotions.robot_configs.human_model.human_model_v2.assets.builder import validate_assets
    out = validate_assets(load_profile("human_model_v5_0"), usd=get_model("human_model_v5_0").asset_path("usd"),
                          joint_map=get_model("human_model_v5_0").asset_path("joint_map"))
    assert out["joints"] == 59


def test_stand_pose_and_dof_order(robot):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(BA.MJCF))
    key = m.key("stand").qpos
    names = robot.kinematic_info.dof_names
    assert names == [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == 3]
    want = torch.tensor(key[7:])                             # keyframe, except the 8 deg arm abduction (engineering choice)
    for side, sign in (("L", 1), ("R", -1)):
        want[names.index(f"{side}_Shoulder_x")] = sign * math.radians(MC.STAND_SHOULDER_ABDUCTION_DEG)
    assert torch.allclose(robot.default_dof_pos.double(), want, atol=1e-7)
    assert robot.default_root_height == pytest.approx(key[2])
    assert torch.allclose(robot.default_root_rot.double(), torch.tensor(key[[4, 5, 6, 3]]), atol=1e-7)
    deg = {n: math.degrees(float(robot.default_dof_pos[i])) for i, n in enumerate(names)}
    assert deg["L_Hip_y"] == pytest.approx(-5.9, abs=.01) and deg["R_Ankle_y"] == pytest.approx(-4.3, abs=.01)


def test_strength_peaks_and_mirror(robot):
    jm, names = joint_model(robot), robot.kinematic_info.dof_names
    ang = torch.deg2rad(torch.linspace(-80, 110, 3801, dtype=torch.float64))
    for side in "LR":
        for j, (neg, pos) in {"Hip_y": (127.73, 180.80), "Knee_y": (200.0, 88.87), "Ankle_y": (34.0, 150.0)}.items():
            i = names.index(f"{side}_{j}")
            q = torch.zeros(len(ang), 59, dtype=torch.float64)
            q[:, i] = ang
            a, b, _ = jm.strength_caps(q, q * 0)
            assert float(a[:, i].max()) == pytest.approx(neg, abs=.02) and float(b[:, i].max()) == pytest.approx(pos, abs=.02)
    qd = torch.zeros(2, 59, dtype=torch.float64)
    i = names.index("L_Hip_y")
    qd[:, i] = torch.tensor([-4.0, -2.09])                    # hip flexion speed: the curve continues past 2.09 rad/s
    q = torch.zeros(2, 59, dtype=torch.float64)
    caps = jm.strength_caps(q, qd)[0][:, i]
    assert caps[0] < 0.85 * caps[1]


def test_passive_set(robot):
    jm, names = joint_model(robot), robot.kinematic_info.dof_names
    q = torch.zeros(5, 59, dtype=torch.float64)
    i = names.index("R_Knee_y")
    q[:, i] = -torch.deg2rad(torch.tensor([0., 3., 5., 8.6, 10.], dtype=torch.float64))
    stop = [1.5 * math.exp(math.log(100 / 1.5) * h / 10) for h in (0, 3, 5, 8.6, 10)]
    k = jm.passive_component_names.index("R_knee_hyperextension_stop")
    z = q @ jm.a.T + jm.offset
    got = -(torch.exp(z[:, k]) * jm.energy_scale[k]) * jm.a[k, i]
    assert torch.allclose(got, torch.tensor(stop, dtype=torch.float64), rtol=1e-6)
    assert [round(float(x), 2) for x in jm.limit_damping_coeff(q)[:, i]] == [0.0, 0.0, 7.16, 14.32, 14.32]
    assert robot.human_model_parameters["passive_exponentials"] == PV.PASSIVE_EXPONENTIALS
    assert robot.human_model_parameters["series_elastic"]["joints"] == ["L_Ankle_y", "R_Ankle_y"]      # knee tendon off


def test_pd_action_table_and_gains(robot):
    from protomotions.envs.action.action_functions import make_pd_action_config, normalized_pd_fixed_gains_action
    from protomotions.robot_configs.human_model.human_model_v3.model_config import _configure_gains
    _configure_gains(robot)                                  # what the stage-A recipe calls: must keep the v5.0 table
    cfg = dict(make_pd_action_config(robot))
    cfg.pop("fn")
    target = normalized_pd_fixed_gains_action(torch.zeros(1, 59), **cfg)["processed_action"][0]
    table, names = MC.pd_table(), robot.kinematic_info.dof_names
    assert torch.allclose(torch.rad2deg(target), torch.tensor([table[n]["offset_deg"] for n in names]), atol=1e-4)
    gap = torch.rad2deg(target - robot.default_dof_pos).abs()
    thorax = [names.index(f"{s}_Thorax_x") for s in "LR"]                # 2 deg elevation target against the arm weight
    assert torch.allclose(gap[thorax], torch.tensor(2.0), atol=1e-4)
    gap[thorax] = 0
    assert float(gap.max()) < 0.01
    assert robot.control.control_info["L_Thorax_x"].stiffness == 100 and robot.control.control_info["R_Thorax_x"].damping == 10
    info = robot.control.control_info
    assert info["L_Elbow_y"].stiffness == pytest.approx(35.467, abs=.01) and info["L_Elbow_z"].stiffness == 0
    assert info["R_Wrist_z"].stiffness == pytest.approx(6.52) and info["Neck_y"].damping == pytest.approx(4.0)


def test_guards(monkeypatch, robot):
    MC.runtime_checks()
    monkeypatch.setenv("HC_TRAIN_ARM_SHIFT_END", "38,62")
    with pytest.raises(ValueError):
        MC.runtime_checks()


def test_v42_pack_is_refused(tmp_path, robot):
    from protomotions.robot_configs.human_model.common.integration import check_motion_pack
    from protomotions.robot_configs.human_model.human_model_v2.kinematic_models import kinematic_mjcf
    import hashlib
    for model, ok in (("human_model_v4_2", False), ("human_model_v5_0", True)):
        f = tmp_path / f"{model}.pt"
        torch.save({"human_model_metadata": dict(model_id=model, asset_sha256=hashlib.sha256(kinematic_mjcf(model).read_bytes()).hexdigest())}, f)
        if ok:
            assert check_motion_pack(robot, str(f)) is None
        else:
            with pytest.raises(ValueError):
                check_motion_pack(robot, str(f))


def test_no_filter_names_the_articulation_root():
    """PhysX applies a filter on the Pelvis link prim (articulation root) to the whole body, which switched off every
    thigh and Torso self-contact (GPU test 2026-12-09; human_model_v3.1 - v4.2 have it)."""
    text = get_model("human_model_v5_0").asset_path("usd").read_text()
    assert text.count("/collisions/Pelvis_geom0>") >= 10 and text.count("</smpl_humanoid/bodies/Pelvis>,") == 0
    pelvis = text.split('def Xform "Pelvis"')[1].split("{")[0]
    assert "PhysicsArticulationRootAPI" in pelvis and "FilteredPairs" not in pelvis


def test_tendon_substep_takes_fixed_pd_gains(robot):
    """Fixed PD keeps [DOF] gains: the ankle tendon substep must give the same result as with expanded [N, DOF] gains."""
    from types import SimpleNamespace
    from protomotions.robot_configs.human_model.common import series_elastic
    from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
    names = list(robot.kinematic_info.dof_names)
    out = []
    for expand in (False, True):
        see = series_elastic.build(robot.human_model_parameters["series_elastic"], names, 3, "cpu")
        torch.manual_seed(0)
        q, qd, cmd = (0.1 * torch.randn(3, 59) for _ in range(3))
        kp = torch.tensor([robot.control.control_info[n].stiffness for n in names], dtype=torch.float32)
        kd = 0.1 * kp
        if expand:
            kp, kd = kp.expand(3, 59).clone(), kd.expand(3, 59).clone()
        cap = torch.full((3, 59), 100.0)
        z = torch.zeros(3, 59)
        out.append(HumanJointModel._see_substep(SimpleNamespace(see=see), q, qd, cmd, kp, kd, None, None, None, cap, cap, cap, z, z, z, 1 / 240))
    for a, b in zip(*out):
        assert torch.equal(a, b)
