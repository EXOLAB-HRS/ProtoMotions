"""human_model_v4.2 (candidate, 2026-12-08): registry, assets, profile / MJCF / USD limit parity, config chain."""
import dataclasses
import json
import math
import re
from pathlib import Path

import pytest
import torch

from protomotions.robot_configs.human_model.common.profile import load_profile
from protomotions.robot_configs.human_model.registry import get_model

HM = Path(__file__).resolve().parents[2]
V42 = HM / "human_model_v4_2"


def _usd_limits(path):
    out, cur = {}, None
    for line in Path(path).read_text().splitlines():
        m = re.search(r'def PhysicsRevoluteJoint "([^"]+)"', line)
        if m:
            cur = m.group(1)
        m = re.match(r"\s*float physics:(lower|upper)Limit = (\S+)$", line)
        if m and cur:
            out.setdefault(cur, [None, None])[0 if m.group(1) == "lower" else 1] = float(m.group(2))
    return out


def test_registry_and_profile():
    for name in ("human_model_v4_2", "human_model_v4.2"):
        m = get_model(name)
        assert m.model_id == "human_model_v4.2" and m.runnable
        for kind in ("usd", "base_usd", "collision_usd", "mjcf", "mjcf_bsp", "joint_map"):
            assert m.asset_path(kind).is_file(), kind
    p = load_profile("human_model_v4_2")
    assert p["id"] == "human_model_v4_2" and len(p["joints"]) == 59
    v3 = load_profile("human_model_v3")
    changed = {n for n in p["joints"] if p["joints"][n]["rom_deg"] != v3["joints"][n]["rom_deg"]}
    assert changed == {f"{s}_{j}" for s in "LR" for j in ("Hip_y", "Knee_y", "Ankle_y", "Subtalar_x", "Thorax_x",
                                                           "Thorax_y", "Thorax_z", "Wrist_z")}
    assert p["joints"]["L_Knee_y"]["rom_deg"] == [-9.0, 139.8] and p["joints"]["R_Hip_y"]["rom_deg"] == [-132.1, 30.0]
    for n in p["joints"]:   # only rom_deg (+ its evidence key) differs from the v3 profile
        a, b = dict(p["joints"][n]), dict(v3["joints"][n])
        for r in (a, b):
            r.pop("rom_deg"); r["evidence"] = {k: v for k, v in r["evidence"].items() if k != "rom"}
        assert a == b, n


def test_limits_profile_usd_mjcf_agree():
    import mujoco
    p = load_profile("human_model_v4_2")["joints"]
    usd = _usd_limits(V42 / "assets/human_model_v4_2_base.usda")
    assert set(usd) == set(p)
    for name, (lo, hi) in usd.items():
        assert abs(lo - p[name]["rom_deg"][0]) < 1e-4 and abs(hi - p[name]["rom_deg"][1]) < 1e-4, name
    for xml in ("human_model_v4_2.xml", "human_model_v4_2_bsp.xml"):
        m = mujoco.MjModel.from_xml_path(str(V42 / "assets" / xml))
        for name, row in p.items():
            r = m.jnt_range[m.joint(name).id]
            assert abs(math.degrees(r[0]) - row["rom_deg"][0]) < 1e-6 and abs(math.degrees(r[1]) - row["rom_deg"][1]) < 1e-6
    for layer in ("human_model_v4_2_collision.usda", "human_model_v4_2.usda"):   # overlays author no limits
        assert "Limit" not in (V42 / "assets" / layer).read_text()


def test_overlays_are_byte_copies_with_only_sublayer_changed():
    pairs = [("human_model_v4_2_collision.usda", HM / "human_model_v3_1/assets/human_model_v3_1.usda",
              "@human_model_v4_2_base.usda@", "@../../human_model_v2/assets/human_model_v2.usda@"),
             ("human_model_v4_2.usda", HM / "human_model_v3_5/assets/human_model_v3_5.usda",
              "@human_model_v4_2_collision.usda@", "@../../human_model_v3_1/assets/human_model_v3_1.usda@")]
    for new, old, sub_new, sub_old in pairs:
        assert (V42 / "assets" / new).read_text().replace(sub_new, sub_old) == old.read_text()


def test_stack_resolves_inside_v42_only():
    from protomotions.robot_configs.human_model.common.asset_provenance import layer_stack
    layers = layer_stack(get_model("human_model_v4_2").asset_path("usd"))
    assert [l[0] for l in layers] == ["human_model_v4_2.usda", "human_model_v4_2_collision.usda", "human_model_v4_2_base.usda"]
    assert all(l[1].parent == V42 / "assets" for l in layers)


def test_usd_stack_table_keeps_old_files():
    from protomotions.robot_configs.human_model.common.integration import USD_STACKS, _stack_path
    v3 = USD_STACKS["human_model_v3"]
    assert _stack_path(v3["base"]).resolve() == HM / "human_model_v2/assets/human_model_v2.usda"
    assert _stack_path(v3["collision"]["human_model_v3.1"]).resolve() == HM / "human_model_v3_1/assets/human_model_v3_1.usda"
    assert _stack_path(v3["inertia"]["human_model_v3.5"]).resolve() == HM / "human_model_v3_5/assets/human_model_v3_5.usda"
    assert USD_STACKS["human_model_v2"]["collision"] == {} and v3["joint_map"] is None
    v42 = USD_STACKS["human_model_v4_2"]
    assert _stack_path(v42["inertia"]["human_model_v3.5"]) == V42 / "assets/human_model_v4_2.usda"


def test_foot_design_manifest_and_sole_proxy():
    from protomotions.robot_configs.human_model.human_model_v2.retarget_metrics import FOOT_NAMES, box_corners
    man = json.loads((V42 / "assets/build_manifest.json").read_text())
    assert man["foot_parameters"]["r_heel"] == 0.03 and man["foot_parameters"]["toe_box_raise"] == 0.025
    assert all(len(man["foot_design"][s]["spheres"]) == 6 for s in "LR")
    assert len(man["usd_limit_changes"]) == 16 and all(len(v["limit_changes"]) == 16 for v in man["mjcf"].values())
    a = box_corners(HM / "human_model_v2/assets/human_model_v2.xml", FOOT_NAMES)
    b = box_corners(V42 / "assets/human_model_v4_2.xml", FOOT_NAMES)
    assert torch.allclose(a, b, atol=1e-12)      # sphere foot: corner proxy = the replaced box (same sole)


def test_kinematic_mjcf_by_pack_model():
    from protomotions.robot_configs.human_model.human_model_v2.kinematic_models import kinematic_mjcf
    assert kinematic_mjcf() == HM / "human_model_v2/assets/human_model_v2.xml"
    assert kinematic_mjcf("human_model_v4_2") == V42 / "assets/human_model_v4_2.xml"
    with pytest.raises(ValueError):
        kinematic_mjcf("human_model_v3")


def test_robot_config_is_v40_except_profile_assets_passive_damping(monkeypatch):
    monkeypatch.setenv("HC_V40_SEE", "full")
    from protomotions.robot_configs.factory import robot_config
    from protomotions.robot_configs.human_model.human_model_v4_2 import model_config as mc
    from protomotions.robot_configs.human_model.human_model_v3_4.passive_v3_4 import PASSIVE_EXPONENTIALS as P34
    a, b = robot_config("human_model_v4.0"), robot_config("human_model_v4_2")
    assert b.human_model_profile == "human_model_v4_2" and b.human_model_collision_profile == "human_model_v3.1"
    pa, pb = a.human_model_parameters, b.human_model_parameters
    assert pb["passive_exponentials"][:len(P34)] == P34 and len(pb["passive_exponentials"]) == len(P34) + 2
    assert pb["limit_damping"] == mc.LIMIT_DAMPING
    assert {k: v for k, v in pb.items() if k not in ("passive_exponentials", "limit_damping")} == \
           {k: v for k, v in pa.items() if k != "passive_exponentials"}           # SEE, strength, inertia identical
    assert b.asset.asset_file_name == "human_model_v4_2.xml"
    prof = load_profile("human_model_v4_2")["joints"]
    for i, n in enumerate(b.kinematic_info.dof_names):
        assert abs(math.degrees(float(b.kinematic_info.dof_limits_lower[i])) - prof[n]["rom_deg"][0]) < 1e-4
        assert abs(math.degrees(float(b.kinematic_info.dof_limits_upper[i])) - prof[n]["rom_deg"][1]) < 1e-4
    ca = {n: dataclasses.asdict(c) for n, c in a.control.control_info.items()}
    cb = {n: dataclasses.asdict(c) for n, c in b.control.control_info.items()}
    assert ca == cb                                   # PD gains and effort limits (strength) unchanged
    fa, fb = dataclasses.asdict(a), dataclasses.asdict(b)
    for d in (fa, fb):
        for k in ("human_model_profile", "human_model_parameters", "kinematic_info", "control"):
            d.pop(k)
        for k in ("asset_root", "asset_file_name", "usd_asset_file_name"):
            d["asset"].pop(k)
    plain = lambda d: json.dumps(d, sort_keys=True, default=lambda x: x.tolist() if torch.is_tensor(x) else repr(x))
    assert plain(fa) == plain(fb)


def test_limit_damping_reaches_plant_model():
    from protomotions.robot_configs.factory import robot_config
    from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
    from protomotions.robot_configs.human_model.common.integration import selected_model_parameters
    r = robot_config("human_model_v4_2")
    m = HumanJointModel(load_profile("human_model_v4_2"), r.kinematic_info.dof_names, **selected_model_parameters(r))
    assert m.has_limit_damping is True
    i = m.names.index("R_Knee_y")
    q = torch.zeros(1, len(m.names)); qd = torch.zeros_like(q)
    q[0, i], qd[0, i] = math.radians(-7.0), -1.0
    assert float(m.damping_torque(qd, q)[0, i]) == pytest.approx(14.3239, rel=1e-4)
    q[0, i] = math.radians(-3.0)
    assert float(m.damping_torque(qd, q)[0, i]) == 0.0
    # knee hyperextension stop: 1 N m at the anatomical straight knee (R -4.7663 deg)
    q[0, i] = math.radians(-4.7663)
    stop = math.exp(-70.452408 * q[0, i].item() - 5.86076)
    assert stop == pytest.approx(1.0, rel=1e-3)


def test_sphere_load_log_assigns_points():
    from types import SimpleNamespace as NS
    from protomotions.envs.control import vic_steering as vs
    from protomotions.robot_configs.factory import robot_config
    r = robot_config("human_model_v4_2")
    log = vs.SphereLoadLog(r, sample_every=1, print_every=1)
    man = json.loads((V42 / "assets/build_manifest.json").read_text())["foot_design"]
    heel = next(x for x in man["L"]["spheres"] if x["name"] == "heel_med")
    names = list(r.kinematic_info.body_names)
    nb = len(names)
    pos = torch.zeros(1, nb, 3); rot = torch.zeros(1, nb, 4); rot[..., 3] = 1
    pos[0, names.index("L_Ankle")] = torch.tensor([1.0, 2.0, 0.1])
    point = torch.tensor(heel["pos"]) + torch.tensor([1.0, 2.0, 0.1]) - torch.tensor([0, 0, heel["r"]])

    class View:
        def get_contact_data(self, dt):
            return (torch.tensor([[100.0]]), point[None], None, None, torch.tensor([[1]]), torch.tensor([[0]]))

    sim = NS(get_bodies_state=lambda: NS(rigid_body_pos=pos, rigid_body_rot=rot))
    log.update(sim, {"L_Ankle": NS(contact_physx_view=View())}, 1 / 240)
    assert float(log.sum[log.labels.index("L_heel_med")]) == 100.0 and float(log.sum.sum()) == 100.0


def _fake_pack(path, model_id, asset):
    import hashlib
    meta = {} if model_id is None else dict(model_id=model_id, asset_sha256=hashlib.sha256(Path(asset).read_bytes()).hexdigest())
    torch.save({"gts": torch.zeros(1), **({"human_model_metadata": meta} if meta else {})}, path)
    return str(path)


def test_motion_pack_must_match_robot_model(tmp_path, monkeypatch):
    """Review 12-08: pack model_id == robot profile's kinematic model in every recipe (build_all_components)."""
    from protomotions.robot_configs.factory import robot_config
    from protomotions.robot_configs.human_model.common.integration import check_motion_pack
    monkeypatch.delenv("HC_V42_ALLOW_V2_PACK", raising=False)
    monkeypatch.delenv("HC_SMOKE_RUN", raising=False)
    v2 = _fake_pack(tmp_path / "v2.pt", "human_model_v2", HM / "human_model_v2/assets/human_model_v2.xml")
    v42 = _fake_pack(tmp_path / "v42.pt", "human_model_v4_2", V42 / "assets/human_model_v4_2.xml")
    bad = _fake_pack(tmp_path / "bad.pt", "human_model_v4_2", HM / "human_model_v2/assets/human_model_v2.xml")
    none = _fake_pack(tmp_path / "none.pt", None, None)
    r40, r42 = robot_config("human_model_v4.0"), robot_config("human_model_v4_2")
    assert check_motion_pack(r40, v2) is None and check_motion_pack(r40, none) is None
    assert check_motion_pack(r42, v42) is None
    for robot, pack in ((r40, v42), (r42, v2), (r42, none), (r42, bad)):
        with pytest.raises(ValueError):
            check_motion_pack(robot, pack)
    monkeypatch.setenv("HC_V42_ALLOW_V2_PACK", "1")          # bypass alone is not enough
    with pytest.raises(ValueError):
        check_motion_pack(r42, v2)
    monkeypatch.setenv("HC_SMOKE_RUN", "1")
    assert "SMOKE ONLY" in check_motion_pack(r42, v2)
    with pytest.raises(ValueError):                         # only v2 pack -> v4_2 robot is bypassable
        check_motion_pack(r40, v42)


def test_pack_bypass_recorded_in_motion_lib_config(tmp_path, monkeypatch):
    from protomotions.components.motion_lib import MotionLibConfig
    from protomotions.robot_configs.factory import robot_config
    from protomotions.robot_configs.human_model.common.integration import check_motion_pack
    monkeypatch.setenv("HC_V42_ALLOW_V2_PACK", "1")
    monkeypatch.setenv("HC_SMOKE_RUN", "1")
    cfg = MotionLibConfig(motion_file=_fake_pack(tmp_path / "v2.pt", "human_model_v2",
                                                 HM / "human_model_v2/assets/human_model_v2.xml"))
    assert cfg.pack_model_bypass is None
    cfg.pack_model_bypass = check_motion_pack(robot_config("human_model_v4_2"), cfg.motion_file)
    assert dataclasses.asdict(cfg)["pack_model_bypass"].startswith("SMOKE ONLY")


def test_legacy_restore_keeps_mjcf_effort():
    from protomotions.robot_configs.factory import robot_config
    a, b = robot_config("human_model_v4.0"), robot_config("human_model_v4_2")
    assert b._human_model_original_limits[2] == a._human_model_original_limits[2]
    i = b.kinematic_info.dof_names.index("R_Knee_y")
    assert math.degrees(float(b._human_model_original_limits[0][i])) == pytest.approx(-9.0, abs=1e-5)
