"""human_model_v5.2 candidate (2026-12-16): switches off = v5.1 parameters, same DOF / action interface, assets match the manifest,
K1-K5 numbers (record: human-controller output/261216/e03_hm52_plant_update)."""
import json
import math

import pytest
import torch

from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
from protomotions.robot_configs.human_model.common.profile import load_profile
from protomotions.robot_configs.human_model.human_model_v5_1 import model_config as M51, passive_v5_1 as P51
from protomotions.robot_configs.human_model.human_model_v5_2 import build_assets as B52, model_config as M52, passive_v5_2 as P52
from protomotions.robot_configs.human_model.registry import get_model

V51_PROFILE = B52.HERE / B52.INPUTS["profile_v51"]


def _model(mc, dtype=torch.float64):
    par = mc.human_model_parameters(); par.pop("series_elastic")
    prof = load_profile(mc.PROFILE_ID)
    return HumanJointModel(prof, list(prof["joints"]), "cpu", dtype, **par), list(prof["joints"])


def _q(names, **deg):
    q = torch.zeros(1, len(names), dtype=torch.float64)
    for k, v in deg.items():
        q[0, names.index(k)] = math.radians(v)
    return q


def test_passive_switches_off_give_v51(monkeypatch):
    for k in ("K1_PF_GAS_REFIT", "K2_J2_CAP", "K6_END_RANGE"):
        monkeypatch.setattr(P52, k, False)
    assert P52.passive_exponentials() == P51.passive_exponentials()
    assert P52.limit_damping() == P51.limit_damping()
    assert P52.knee_plantarflexion_coupling() == P51.knee_plantarflexion_coupling()
    assert P52.ACTIVE_STRENGTH_SCALE == P51.ACTIVE_STRENGTH_SCALE


def test_asset_switches_off_give_v51(monkeypatch):
    for k in ("K3_HIP_ABDUCTION_CAP", "K4_DAMPING", "K5_ROM", "K6_ZERO_BIAS_REST"):
        monkeypatch.setattr(B52, k, False)
    v51 = json.loads(V51_PROFILE.read_text())
    v52 = B52.derive_profile(v51)
    for k in v51:
        if k not in ("id", "description"):
            assert v52[k] == v51[k], k
    text = (B52.HERE / B52.INPUTS["mjcf_v51"]).read_text()
    assert B52.derive_mjcf(text) == text.replace('<mujoco model="human_model_v5_1', '<mujoco model="human_model_v5_2')


def test_interface_unchanged():
    r1, r2 = M51.robot_config(), M52.robot_config()
    assert r1.kinematic_info.dof_names == r2.kinematic_info.dof_names
    assert r1.kinematic_info.body_names == r2.kinematic_info.body_names
    for k in ("offset", "scale"):
        assert torch.equal(r1.pd_action_table[k], r2.pd_action_table[k])
    assert M51.pd_table() == M52.pd_table()
    assert torch.equal(torch.as_tensor(r1.default_dof_pos), torch.as_tensor(r2.default_dof_pos))
    assert r1.default_root_height == r2.default_root_height
    assert get_model("human_model_v5.2").profile_id == "human_model_v5_2"
    assert get_model("human_model_v5_2").status == "candidate"


def test_manifest():
    man = B52.verify_manifest()
    assert man["derived_from"]["sha256"] == B52.PINNED["mjcf_v51"]
    v51 = json.loads((M51.HERE / "assets/build_manifest.json").read_text())
    assert v51["outputs"]["mjcf"]["sha256"] == B52.PINNED["mjcf_v51"]
    assert v51["inputs"]["profile"]["sha256"] == B52.PINNED["profile_v51"]


def test_k1_values():
    t = {x["name"]: x for x in P52.passive_exponentials()}
    for s in "LR":
        assert t[f"{s}_plantarflexor"]["energy_scale_j"] == 0.23634758407524126
        g = t[f"{s}_gastrocnemius"]
        assert g["energy_scale_j"] == 0.9206152727702591
        assert g["coeff_per_rad"] == {f"{s}_Knee_y": -3.1360850649660286, f"{s}_Ankle_y": -5.098203525406778}
        assert g["offset"] == 0.0


@pytest.mark.parametrize("side", "LR")
def test_k2_torque_at_hard_limit_is_outer_anchor(side):
    m, names = _model(M52)
    prof = load_profile("human_model_v5_2")["joints"]
    comps = m.passive_component_names
    for (coord, end), (_, _, th_out, t_out) in P51.J2_ANCHORS.items():
        dof = f"{side}_{P51._DOF[coord]}"
        s = P51._SIGN[(side, P51._DOF[coord])]
        lo, hi = prof[dof]["rom_deg"]
        raw_out = s * th_out
        limit = hi if raw_out > 0 else lo
        assert abs(limit) > abs(raw_out)                                # every hard limit lies past its outer anchor
        k = comps.index(f"{side}_{coord}_{end}_end")
        for raw in (raw_out, limit):
            q = _q(names, **{dof: raw})
            z = q @ m.a.T + m.offset
            f = torch.exp(torch.minimum(z, m.z_max))[0, k]
            assert abs(float(f) - t_out) < 1e-9                         # |tau| of this term = outer-anchor torque
    # whole-joint torque for the frontal / transverse hip and subtalar (no other term on these DOFs)
    for coord, end in (("hip_adduction", "upper"), ("hip_adduction", "lower"), ("subtalar", "upper")):
        dof = f"{side}_{P51._DOF[coord]}"; s = P51._SIGN[(side, P51._DOF[coord])]
        th_out, t_out = P51.J2_ANCHORS[(coord, end)][2:]
        lo, hi = prof[dof]["rom_deg"]
        limit = hi if s * th_out > 0 else lo
        tau = float(m.elastic_torque(_q(names, **{dof: limit}))[0, names.index(dof)])
        assert abs(abs(tau) - t_out) < 0.05 and tau * limit < 0          # restoring, 11.36 N m at the adduction limit (+ opposite end term)
    m1, _ = _model(M51)
    tau51 = float(m1.elastic_torque(_q(names, **{f"{side}_Hip_x": 30 if side == "R" else -30}))[0, names.index(f"{side}_Hip_x")])
    assert abs(tau51) > 20                                               # v5.1: 25.9 N m at the hard limit


def test_k3_hip_abduction_cap():
    prof = load_profile("human_model_v5_2")["joints"]
    assert prof["R_Hip_x"]["active_nm"] == pytest.approx([1.28 * 63.31, 1.18 * 63.31], abs=1e-9)
    assert prof["L_Hip_x"]["active_nm"] == pytest.approx([1.18 * 63.31, 1.28 * 63.31], abs=1e-9)
    assert round(prof["R_Hip_x"]["active_nm"][0], 2) == 81.04


def test_k4_damping():
    prof = load_profile("human_model_v5_2")["joints"]
    v51 = json.loads(V51_PROFILE.read_text())["joints"]
    want = {"Knee_y": 0.4, "Ankle_y": 0.34, "Subtalar_x": 0.15, "Hip_y": 0.4, "Hip_x": 0.4, "Hip_z": 0.4, "Shoulder_y": 0.2,
            "Shoulder_x": 0.2, "Shoulder_z": 0.2, "Elbow_y": 0.1, "Toe_y": 0.0}
    for d, b in want.items():
        for s in "LR":
            assert prof[f"{s}_{d}"]["damping_nms_per_rad"] == b
    for d in ("Neck_y", "Neck_x", "Neck_z", "Head_y", "Head_x", "Head_z"):
        assert prof[d]["damping_nms_per_rad"] == 0.2
    for n in v51:                                                        # trunk, wrist, others unchanged
        if not any(n.endswith(d) for d in want) and not n.startswith(("Neck", "Head")):
            assert prof[n]["damping_nms_per_rad"] == v51[n]["damping_nms_per_rad"], n
    m, names = _model(M52)
    qd = torch.zeros(1, len(names), dtype=torch.float64); qd[0, names.index("R_Knee_y")] = 1.0
    assert float(m.damping_torque(qd)[0, names.index("R_Knee_y")]) == pytest.approx(-0.4)


def test_k5_limits():
    prof = load_profile("human_model_v5_2")["joints"]
    for s in "LR":
        assert prof[f"{s}_Ankle_y"]["rom_deg"] == [-40.0, 58.35]
        assert prof[f"{s}_Knee_y"]["rom_deg"] == [-10.0, 139.8]
        assert prof[f"{s}_Hip_y"]["rom_deg"] == [-142.5, 30.0]
    _, _, pose = M52.stand_keyframe()
    r = M52.robot_config()
    default = dict(zip(r.kinematic_info.dof_names, torch.as_tensor(r.default_dof_pos).tolist()))
    pd = M52.pd_table()
    for n, row in prof.items():
        lo, hi = row["rom_deg"]
        assert lo <= math.degrees(pose[n]) <= hi, n
        assert lo <= math.degrees(default[n]) <= hi, n
        assert lo <= pd[n]["offset_deg"] <= hi, n


def test_k6_builder():
    anchors = {("Torso_y", "upper"): (10.0, 0.5, 20.0, 5.0), ("Shoulder_x", "lower"): (-60.0, 0.5, -100.0, 4.0)}
    terms = {t["name"]: t for t in P52.k6_terms(anchors)}
    assert set(terms) == {"Torso_y_upper_end", "L_Shoulder_x_lower_end", "R_Shoulder_x_lower_end"}
    for name, dof, raw, t_out in (("Torso_y_upper_end", "Torso_y", 20.0, 5.0), ("R_Shoulder_x_lower_end", "R_Shoulder_x", -100.0, 4.0),
                                  ("L_Shoulder_x_lower_end", "L_Shoulder_x", 100.0, 4.0)):
        t = terms[name]; a = t["coeff_per_rad"][dof]
        assert t["exp_argument_max"] == pytest.approx(math.log(t_out))
        assert a * math.radians(raw) + t["offset"] == pytest.approx(math.log(t_out))
        assert math.copysign(1, a) == math.copysign(1, raw)                # restoring: torque -sign(a) exp(z) points back


def test_k6_values():
    assert P52.K6_END_RANGE is True
    m, names = _model(M52)
    prof = load_profile("human_model_v5_2")["joints"]

    def k_tan(dof, deg):                                   # passive tangent stiffness on one DOF, other DOFs at 0
        q = _q(names, **{dof: deg})
        return float(m.passive_impedance(q, torch.zeros_like(q))["stiffness_nm_per_rad"][0, names.index(dof), names.index(dof)])
    for dof in ("Torso_y", "Spine_y", "Chest_y"):           # McGill (Watt 2022): 3 x total stiffness at total / 3 angle
        assert k_tan(dof, 2 / 3) == pytest.approx(3 * 0.29 * 180 / math.pi, rel=1e-6)
        assert k_tan(dof, 16 / 3 - 1e-6) == pytest.approx(3 * 1.34 * 180 / math.pi, rel=1e-5)
        assert k_tan(dof, -22 / 3 + 1e-6) == pytest.approx(3 * 0.86 * 180 / math.pi, rel=1e-5)
        assert k_tan(dof, -2 / 3) > prof[dof]["stiffness_nm_per_rad"][0] * 1.1                    # spring + 10 % term + flexion tail
    for s in "LR":                                          # ASSUMPTION stop: 0.1 x resisting cap at the limit
        lo, hi = prof[f"{s}_Elbow_y"]["rom_deg"]
        tau = float(m.elastic_torque(_q(names, **{f"{s}_Elbow_y": hi}))[0, names.index(f"{s}_Elbow_y")])
        assert tau == pytest.approx(-0.1 * prof[f"{s}_Elbow_y"]["active_nm"][0], rel=1e-9)
        lim = prof[f"{s}_Shoulder_x"]["rom_deg"][0 if s == "R" else 1]          # abduction end, mirrored on L
        tau = float(m.elastic_torque(_q(names, **{f"{s}_Shoulder_x": lim}))[0, names.index(f"{s}_Shoulder_x")])
        assert abs(tau) == pytest.approx(6.58, rel=1e-9) and tau * lim < 0
    assert not any(n.startswith(("Thorax", "L_Thorax", "R_Thorax", "L_Wrist", "R_Wrist", "L_Toe", "R_Toe", "L_Elbow_x", "R_Elbow_x"))
                   for t in P52.k6_terms() for n in t["coeff_per_rad"])


def test_k6_zero_bias_at_q0():
    m, names = _model(M52)
    tau = m.elastic_torque(torch.zeros(1, len(names), dtype=torch.float64))[0]
    k6 = {next(iter(t["coeff_per_rad"])) for t in P52.k6_terms()}
    prof = load_profile("human_model_v5_2")["joints"]
    for n in names:
        if n in k6 or n.startswith(("Torso", "Spine", "Chest", "Neck", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow")):
            spring = max(prof[n]["stiffness_nm_per_rad"]) > 0
            # spring DOFs: rest shifted, exact; no-spring DOFs: only the far exponential tails of the two end stops remain
            assert abs(float(tau[names.index(n)])) < (1e-9 if spring else 1e-8), n
    assert prof["Torso_y"]["rest_deg"] == pytest.approx(0.6163, abs=1e-4)
