"""Upper-body CANDIDATE on joint_plant_v5.4 (2026-12-20, human_model_v5_4/upper_cand_261220.py), switch HC_HUMAN_UPPER_CAND.

Off (default): model_config.MODEL, profile, assets and passive terms are joint_plant_v5.4 byte for byte. On: U1 trunk lateral / axial
McGill terms, U2 Shoulder_x abduction limit 120 -> 132 deg, U3 shoulder abduction cap 71.25 -> 50.59 N m.
The switch is read at import of model_config (it selects files), so "on" is tested by reloading the module or in a subprocess.
Record: human-plant-v2 output/261220/e08_upper_plant_candidate."""
import importlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
from protomotions.robot_configs.human_model.common.profile import validate_profile
from protomotions.robot_configs.human_model.human_model_v5_2 import passive_v5_2 as P52
from protomotions.robot_configs.human_model.human_model_v5_4 import upper_cand_261220 as UC

HM = Path(UC.__file__).resolve().parent
ROOT = HM.parents[3]
PY = sys.executable
V54_MODEL = {"model_id": "human_model_v5.4", "resource_directory": "human_model_v5_4", "profile_id": "human_model_v5_4", "status": "candidate",
             "runnable": True, "assets": {"usd": "../human_model_v5_3/assets/human_model_v5_3.usda", "mjcf": "../human_model_v5_3/assets/human_model_v5_3.xml",
                                          "joint_map": "../human_model_v5_3/joint_map.json"},
             "profile": "profiles/healthy_adult_v5_4.json", "kinematic_model_id": "human_model_v5_4"}
TRUNK = ("Torso_x", "Spine_x", "Chest_x", "Torso_z", "Spine_z", "Chest_z")


def _run(code, on):
    env = dict(os.environ)
    env.pop(UC.ENV, None)
    if on:
        env[UC.ENV] = "1"
    r = subprocess.run([PY, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.fixture
def mc_on(monkeypatch):
    from protomotions.robot_configs.human_model.human_model_v5_4 import model_config as M
    monkeypatch.setenv(UC.ENV, "1")
    importlib.reload(M)
    try:
        yield M
    finally:
        monkeypatch.delenv(UC.ENV)
        importlib.reload(M)


def _model(prof, par):
    par = dict(par); par.pop("series_elastic", None)
    return HumanJointModel(prof, list(prof["joints"]), "cpu", torch.float64, **par)


def _cand_profile():
    return json.loads((HM / UC.NAMES["profile"]).read_text())


# ---------------------------------------------------------------------------------------------------------- switch off
def test_switch_default_off_and_model_unchanged(monkeypatch):
    monkeypatch.delenv(UC.ENV, raising=False)
    from protomotions.robot_configs.human_model.human_model_v5_4 import model_config as M
    M = importlib.reload(M)
    assert not UC.enabled() and M.UPPER_CAND is False and M.MODEL == V54_MODEL
    assert M.human_model_parameters()["passive_exponentials"] == P52.passive_exponentials()
    assert "CANDIDATE" not in M.diagnostic_note()
    for v in ("0", "off", "false", ""):
        monkeypatch.setenv(UC.ENV, v)
        assert not UC.enabled()


def test_switch_off_registry_profile_and_assets_are_v54():
    out = _run("import json\nfrom protomotions.robot_configs.human_model.registry import get_model, profile_path\n"
               "m = get_model('human_model_v5_4')\n"
               "print(json.dumps([str(profile_path('human_model_v5_4')), str(m.asset_path('usd')), str(m.asset_path('mjcf'))]))", on=False)
    p, usd, mjcf = json.loads(out.strip().splitlines()[-1])
    assert p.endswith("human_model_v5_4/profiles/healthy_adult_v5_4.json") and usd.endswith("human_model_v5_3.usda") and mjcf.endswith("human_model_v5_3.xml")


def test_build_assets_check_off_and_on():
    for on, n in ((False, 2), (True, 6)):
        env = {k: v for k, v in os.environ.items() if k != UC.ENV}
        if on:
            env[UC.ENV] = "1"
        r = subprocess.run([PY, "-m", "protomotions.robot_configs.human_model.human_model_v5_4.build_assets", "--check"], cwd=ROOT, capture_output=True, text=True,
                           env=env, timeout=600)
        assert r.returncode == 0 and f"check ok: {n} outputs byte-identical" in r.stdout, r.stdout + r.stderr[-2000:]


def test_pinned_files_unchanged_by_candidate():
    from protomotions.robot_configs.human_model.human_model_v5_0 import build_assets as B50
    for p, s in UC.PINNED.values():
        assert B50.sha(HM / p) == s
    man = UC.verify_manifest()
    assert set(man["outputs"]) == {"mjcf", "usd", "profile"}


# ---------------------------------------------------------------------------------------------------------- construction
def test_generalised_mcgill_fit_reproduces_v52_sagittal():
    a, _ = UC.mcgill_anchors(P52.TRUNK_SAGITTAL, P52.MCGILL_LUMBAR, P52._v51_profile_joints(), tag="MCGILL_WATT2022_LUMBAR")
    assert a == P52.mcgill_trunk_anchors()[0]


def test_mjcf_and_usd_differ_from_v53_only_in_the_two_limits():
    old = (HM / UC.PINNED["mjcf_v53"][0]).read_text().splitlines(); new = (HM / UC.NAMES["mjcf"]).read_text().splitlines()
    diff = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(old) == len(new) and len(diff) == 3
    assert any('name="R_Shoulder_x"' in b and 'range="-132 45"' in b for _, b in diff) and any('name="L_Shoulder_x"' in b and 'range="-45 132"' in b for _, b in diff)
    old = (HM / UC.PINNED["usd_v53"][0]).read_text().splitlines(); new = (HM / UC.NAMES["usd"]).read_text().splitlines()
    diff = [(a.strip(), b.strip()) for a, b in zip(old, new) if a != b]
    assert len(old) == len(new) and sorted(diff) == sorted([("float physics:upperLimit = 120", "float physics:upperLimit = 132"),
                                                             ("float physics:lowerLimit = -120", "float physics:lowerLimit = -132")])


def test_usd_equals_v50_builder_when_pxr_available():
    pytest.importorskip("pxr")
    assert UC.usd_matches_builder(HM / UC.NAMES["mjcf"], (HM / UC.NAMES["usd"]).read_text())


def test_candidate_profile_differs_from_v54_only_where_intended():
    old = json.loads((HM / "profiles/healthy_adult_v5_4.json").read_text()); new = _cand_profile()
    validate_profile(new)
    assert new["id"] == old["id"] and set(new) - set(old) == {"upper_candidate_261220"} and set(new["sources"]) - set(old["sources"]) == set(UC.SOURCES)
    changed = sorted(n for n in old["joints"] if old["joints"][n] != new["joints"][n])
    assert changed == sorted(("R_Shoulder_x", "L_Shoulder_x") + TRUNK)
    for n in TRUNK:
        o, c = old["joints"][n], new["joints"][n]
        assert {k for k in o if o[k] != c[k]} <= {"rest_deg", "evidence", "note"} and c["rest_deg"] == 0.0 and abs(o["rest_deg"]) < 1e-11
    r, l = new["joints"]["R_Shoulder_x"], new["joints"]["L_Shoulder_x"]
    assert r["rom_deg"] == [-132.0, 45.0] and l["rom_deg"] == [-45.0, 132.0]
    assert r["active_nm"] == [UC.ABDUCTION_CAP_CAND, 65.8] and l["active_nm"] == [65.8, UC.ABDUCTION_CAP_CAND]
    assert old["joints"]["R_Shoulder_x"]["active_nm"][0] == pytest.approx(80.8 * 63.31 / 71.8, abs=1e-12)


def test_u2_targets_and_reach():
    blk = _cand_profile()["upper_candidate_261220"]["U2_shoulder_abduction_limit"]
    assert blk["gill_rows"]["all_ages"]["mean_plus_2sd"] == pytest.approx(191.0406, abs=1e-3) and blk["target_deg"] == 180.0
    assert blk["reach_before_deg"]["abduction_reach_deg"] == pytest.approx(168.0, abs=1e-6)
    assert blk["reach_after_deg"]["abduction_reach_deg"] == pytest.approx(180.0, abs=1e-6)
    assert blk["reach_before_deg"]["flexion_sum_deg"] >= 180.0 and blk["reach_before_deg"]["flexion_reach_deg"] == pytest.approx(180.0, abs=1e-6)   # flexion already passes: unchanged
    er = blk["reach_before_deg"]["external_rotation_reach_deg"]
    assert er == pytest.approx(105.0, abs=1e-6) and er >= blk["external_rotation_target_deg"]


def test_u3_value():
    # Harbo 2012 Table 1 isometric abduction regression at 63.31 kg, 1.7157 m, age M 24 / F 25 y, sexes 50 / 50
    m = -30.8 - 0.24 * 24 + 36 * 1.7157 + 0.49 * 63.31; f = -28.2 - 0.21 * 25 + 35 * 1.7157 + 0.29 * 63.31
    assert UC.ABDUCTION_CAP_CAND == pytest.approx(0.5 * (m + f), abs=1e-12) == pytest.approx(50.59325, abs=1e-9)


# ---------------------------------------------------------------------------------------------------------- switch on
def test_switch_on_selects_candidate_files_and_terms(mc_on):
    M = mc_on
    assert M.UPPER_CAND and M.MODEL["profile"] == UC.NAMES["profile"] and M.MODEL["assets"]["mjcf"] == UC.NAMES["mjcf"]
    assert M.MODEL["assets"]["joint_map"] == V54_MODEL["assets"]["joint_map"] and "CANDIDATE" in M.diagnostic_note()
    terms = M.human_model_parameters()["passive_exponentials"]; base = P52.passive_exponentials()
    assert [t["name"] for t in terms] == [t["name"] for t in base]
    changed = {t["name"] for t, b in zip(terms, base) if t != b}
    assert changed == {f"{d}_{e}_end" for d in TRUNK for e in ("upper", "lower")} | {f"{s}_Shoulder_x_{e}_end" for s in "LR" for e in ("upper", "lower")}
    assert all(t["source"] == UC.TAG_U1 for t in terms if t["name"].split("_")[0] in ("Torso", "Spine", "Chest") and t["name"][:7] in [d[:7] for d in TRUNK])
    M.runtime_checks()


def test_switch_on_registry_loads_candidate_profile():
    out = _run("from protomotions.robot_configs.human_model.common.profile import load_profile\n"
               "from protomotions.robot_configs.human_model.registry import get_model\n"
               "p = load_profile('human_model_v5_4'); m = get_model('human_model_v5_4')\n"
               "print('upper_candidate_261220' in p, p['joints']['R_Shoulder_x']['rom_deg'], m.asset_path('usd').name)", on=True)
    assert out.strip().splitlines()[-1] == "True [-132.0, 45.0] human_model_v5_4_uppercand.usda"


def _el(m, names, setting):
    q = torch.zeros(1, len(names), dtype=torch.float64)
    for k, v in setting.items():
        q[0, names.index(k)] = math.radians(v)
    with torch.no_grad():
        return m.elastic_torque(q)[0]


def test_switch_on_zero_torque_at_rest_symmetry_monotonic(mc_on):
    prof = _cand_profile(); m = _model(prof, mc_on.human_model_parameters()); names = list(prof["joints"])
    tau0 = _el(m, names, {})
    for n in TRUNK + ("R_Shoulder_x", "L_Shoulder_x"):
        assert abs(float(tau0[names.index(n)])) < 1e-9, n
    for d in TRUNK:                          # mirror ends: tau(-q) = -tau(q); restoring and strictly monotonic over the ROM
        lo, hi = prof["joints"][d]["rom_deg"]; a = np.linspace(lo, hi, 401)
        t = np.array([float(_el(m, names, {d: x})[names.index(d)]) for x in a])
        assert np.allclose(t, -t[::-1], atol=1e-9) and np.all(np.diff(t) < 0)
    a = np.linspace(-132, 45, 709)           # shoulder: L (mirrored x) = - R, non-increasing
    tr = np.array([float(_el(m, names, {"R_Shoulder_x": x})[names.index("R_Shoulder_x")]) for x in a])
    tl = np.array([float(_el(m, names, {"L_Shoulder_x": -x})[names.index("L_Shoulder_x")]) for x in a])
    assert np.allclose(tl, -tr, atol=1e-12) and np.all(np.diff(tr) <= 1e-12)
    assert float(m.negative[names.index("R_Shoulder_x")]) == pytest.approx(50.59325) and float(m.positive[names.index("L_Shoulder_x")]) == pytest.approx(50.59325)


@pytest.mark.parametrize("axis,points", [("x", ((2.0, 0.32), (20.0, 2.16))), ("z", ((2.0, 0.13), (24.0, 0.64)))])
def test_switch_on_mcgill_stiffness_met(mc_on, axis, points):
    """Total stiffness of the 3 segments in series at a total angle = segment tangent / 3 at total / 3 (identical segments)."""
    prof = _cand_profile(); m = _model(prof, mc_on.human_model_parameters()); names = list(prof["joints"])
    d = UC.TRUNK_AXES[axis][0]; i = names.index(d); h = 1e-4
    for sgn in (1, -1):
        for total, k_target in points:
            th = sgn * total / 3
            # one-sided difference from the inside: the exponent is capped exactly at the outer point (v5.2 K2), a kink there
            k_seg = -sgn * (float(_el(m, names, {d: th})[i]) - float(_el(m, names, {d: th - sgn * h})[i])) / math.radians(h)
            k_total_deg = k_seg / 3 * math.pi / 180
            if axis == "z" and total == 2.0:    # spring alone (0.157 N m/deg total) exceeds McGill 0.13: term = 10 % of the spring there
                k_spring = prof["joints"][d]["stiffness_nm_per_rad"][0] / 3 * math.pi / 180
                assert 1.1 * k_spring <= k_total_deg <= 1.2 * k_spring and k_total_deg > k_target
            else:
                assert k_total_deg == pytest.approx(k_target, rel=1e-3), (axis, sgn, total)


def test_switch_on_stability_recorded():
    st = _cand_profile()["upper_candidate_261220"]["stability"]
    assert st["dt_s"] == pytest.approx(1 / 240) and st["worst_k_dt2_over_armature"] <= 2.0 and st["worst_b_dt_over_I_eff"] < 0.5
    assert set(st["per_dof"]) == set(UC.STABILITY_DOFS)
