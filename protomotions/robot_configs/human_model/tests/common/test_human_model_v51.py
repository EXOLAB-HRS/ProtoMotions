"""human_model_v5.1 candidate (2026-12-12): switches off = v5.0 parameters, same DOF / action interface, assets match the manifest."""
import json
import math

import pytest
import torch

from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
from protomotions.robot_configs.human_model.human_model_v5_0 import model_config as M50, passive_v5_0 as P50
from protomotions.robot_configs.human_model.human_model_v5_1 import build_assets as B51, model_config as M51, passive_v5_1 as P51
from protomotions.robot_configs.human_model.common.profile import load_profile
from protomotions.robot_configs.human_model.registry import get_model


def _model(mc, dtype=torch.float64):
    par = mc.human_model_parameters(); par.pop("series_elastic")
    prof = load_profile(mc.PROFILE_ID)
    return HumanJointModel(prof, list(prof["joints"]), "cpu", dtype, **par), list(prof["joints"])


def test_switches_off_give_v50(monkeypatch):
    for k in ("J1_GAS_TERM", "J1_KNEE_PF_COUPLING", "J2_END_RANGE", "J3_HAMSTRING_EDGE"):
        monkeypatch.setattr(P51, k, False)
    assert P51.passive_exponentials() == P50.passive_exponentials()
    assert P51.knee_plantarflexion_coupling() is None


def test_interface_unchanged():
    r0, r1 = M50.robot_config(), M51.robot_config()
    assert r0.kinematic_info.dof_names == r1.kinematic_info.dof_names
    assert r0.kinematic_info.body_names == r1.kinematic_info.body_names
    for k in ("offset", "scale"):
        assert torch.equal(r0.pd_action_table[k], r1.pd_action_table[k])
    assert get_model("human_model_v5.1").profile_id == "human_model_v5_1"


def test_manifest_and_limits():
    B51.verify_manifest()
    prof = load_profile("human_model_v5_1")
    assert prof["joints"]["R_Ankle_y"]["rom_deg"] == [-30.0, 58.35]


def test_changes_numbers():
    m, names = _model(M51)
    q = torch.zeros(1, len(names), dtype=torch.float64)
    q[0, names.index("R_Hip_y")] = -math.radians(95); q[0, names.index("R_Knee_y")] = math.radians(10)
    assert -50 < -float(m.elastic_torque(q)[0, names.index("R_Hip_y")]) < -40        # J3: v5.0 gives -202 N m
    kn = torch.zeros(2, len(names), dtype=torch.float64); kn[1, names.index("R_Knee_y")] = math.pi / 2
    _, pos, _ = m.strength_caps(kn, torch.zeros_like(kn))
    i = names.index("R_Ankle_y")
    assert abs(float(pos[1, i] / pos[0, i]) - 0.69) < 1e-9                             # J1: -31 % knee 0 -> 90 deg
    m0, _ = _model(M50)
    q50 = torch.zeros(1, len(names), dtype=torch.float64); q50[0, names.index("R_Knee_y")] = math.radians(50)
    assert torch.allclose(m.strength_caps(q50, torch.zeros_like(q50))[1][0, i], m0.strength_caps(q50, torch.zeros_like(q50))[1][0, i])
