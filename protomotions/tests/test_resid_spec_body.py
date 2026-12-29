# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Residual spec body_hand (2026-12-30): which outputs it opens, by name."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "examples/experiments/steering/gv2t_launch"))
import resid_spec as R  # noqa: E402

VIC = ["L_Hip_y", "L_Knee_y", "L_Ankle_y", "R_Hip_y", "R_Knee_y", "R_Ankle_y", "L_Hip_x", "R_Hip_x", "L_Subtalar_x", "R_Subtalar_x"]
LEG = ("Hip_y", "Hip_x", "Hip_z", "Knee_y", "Ankle_y", "Subtalar_x", "Toe_y")
ARM = tuple(f"{b}_{a}" for b in ("Thorax", "Shoulder", "Elbow", "Wrist", "Hand") for a in "xyz")
DOFS = [f"L_{j}" for j in LEG] + [f"R_{j}" for j in LEG] + [f"{b}_{a}" for b in ("Torso", "Spine", "Chest", "Neck", "Head") for a in "xyz"] + [f"{s}_{j}" for s in "LR" for j in ARM]


def _rows(monkeypatch, spec):
    monkeypatch.setattr(R, "output_names", lambda e, r: [f"target {j}" for j in DOFS] + [f"stiffness {j}" for j in VIC] + [f"torque {j}" for j in VIC])
    return R.table(None, None, spec, 79)


def test_body_hand_opens_all_but_girdle_and_fingers(monkeypatch):
    new, old = _rows(monkeypatch, "body_hand"), _rows(monkeypatch, "hipkneeankle_upper_rot_hand")
    assert set(old) < set(new) and all(w == 1.0 for _, _, w in new) and len(new) == 67 and len(old) == 45
    shut = {f"target {s}_{b}_{a}" for s in "LR" for b in ("Thorax", "Hand") for a in "xyz"}
    names = {f"target {j}" for j in DOFS} | {f"{k} {j}" for k in ("stiffness", "torque") for j in VIC}
    assert names - {n for _, n, _ in new} == shut
