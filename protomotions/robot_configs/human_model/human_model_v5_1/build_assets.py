"""Write the human_model_v5.1 CANDIDATE assets (MJCF, USD, joint map) from the human_model_v5.0 MJCF.

assets/human_model_v5_1.xml = the reviewed v5.0 MJCF (SHA pinned in ..human_model_v5_0.build_assets) with two text changes:
  J4  ankle dorsiflexion hard limit 25 -> 30 deg (raw Ankle_y lower bound -25 -> -30 on both sides; DF = -Ankle_y).
      Evidence: Lencioni 2019 stair descent 22-33 deg (261210 e01 part A: Subject2 IK 28.6 deg, Subject46 34.6-41.9 deg).
      The plant team's CDC 2011 passive ROM 13.25 deg is a clinical passive range and disagrees; kept in the record.
  J6  foot armature: joints whose armature is > 20 % of the joint-space inertia at the stand keyframe get
      armature = body inertia / 4 (two significant digits, rounded down): Subtalar_x 0.02 -> 0.0012 kg m^2 only.
      Ankle_y stays 0.02: common/series_elastic.check_explicit_stability needs >= 0.0113 for the ankle tendon at 240 Hz
      (damping term 1.35 / (I 240) <= 0.5); the rule value 0.0019 fails it and keeps a 0.43 deg limit cycle in the smoke.
      Toe_y stays 0.02: at the rule value 6e-05 the MuJoCo smoke (PD target 2 x limit) went 14 deg past the -70 deg limit
      (v5.0: 0.2 deg). Smoke: output/261212/e01_hm51_joint_update data/j6_stability_smoke.csv.
Everything else (bodies, joints, geoms, keyframe, collision filters, USD writer) is the v5.0 builder, imported unchanged.

  /home/ghlee/scratch/smpl2hm_venv/bin/python -m protomotions.robot_configs.human_model.human_model_v5_1.build_assets [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from ..human_model_v5_0 import build_assets as B50

HERE = Path(__file__).resolve().parent
MJCF = HERE / "assets/human_model_v5_1.xml"
NAMES = {"mjcf": "assets/human_model_v5_1.xml", "usd": "assets/human_model_v5_1.usda", "joint_map": "joint_map.json",
         "manifest": "assets/build_manifest.json"}
INPUTS = {"mjcf_v50": "../human_model_v5_0/assets/human_model_v5_0.xml", "profile": "profiles/healthy_adult_v5_1.json",
          "pd_table": "profiles/pd_v5_1.json"}

J4_ANKLE_DF_LIMIT = True
ANKLE_DF_LIMIT_DEG = (25.0, 30.0)                      # v5.0 -> v5.1
J6_FOOT_ARMATURE = True
FOOT_ARMATURE = {"Subtalar_x": 0.0012}                 # kg m^2; Ankle_y (SEE guard) and Toe_y (limit overshoot) kept at 0.02


def derive_mjcf(text: str) -> str:
    """v5.0 MJCF text -> v5.1 MJCF text; every substitution must hit exactly the expected lines."""
    def sub(pattern, repl, count):
        nonlocal text
        text, n = re.subn(pattern, repl, text)
        if n != count:
            raise RuntimeError(f"{pattern!r}: {n} matches, expected {count}")
    if J4_ANKLE_DF_LIMIT:
        old, new = ANKLE_DF_LIMIT_DEG
        sub(rf'(<joint name="[LR]_Ankle_y" [^>]*range=")-{old:g} ', rf'\g<1>-{new:g} ', 2)
    if J6_FOOT_ARMATURE:
        for dof, value in FOOT_ARMATURE.items():
            sub(rf'(<joint name="[LR]_{dof}" [^>]*armature=")0\.02(")', rf'\g<1>{value:g}\g<2>', 2)
    return text.replace("<mujoco model=\"human_model_v5_0", "<mujoco model=\"human_model_v5_1")


def build(out_dir: Path) -> dict:
    if B50.sha(B50.MJCF) != B50.MJCF_SHA256:
        raise RuntimeError(f"{B50.MJCF} is not the reviewed v5.0 r3 file")
    out = {k: out_dir / v for k, v in NAMES.items()}
    out["mjcf"].parent.mkdir(parents=True, exist_ok=True)
    out["mjcf"].write_text(derive_mjcf(B50.MJCF.read_text()))
    facts = B50.model_facts(out["mjcf"])
    prof = json.loads((HERE / INPUTS["profile"]).read_text())["joints"]
    import numpy as np
    for b in facts["bodies"]:
        for j in b["joints"]:
            if not np.allclose(prof[j["name"]]["rom_deg"], j["range_deg"], atol=1e-9):
                raise RuntimeError(f"profile / MJCF limit mismatch: {j['name']}")
    rows = B50.build_usd(facts, out["usd"])
    for r in rows:
        r["source"] = "human_model_v5_1.xml"
    out["joint_map"].write_text(json.dumps(dict(model_id="human_model_v5_1", dof_count=len(rows), lower_dofs=14, joints=rows), indent=1) + "\n")
    man = dict(model_id="human_model_v5.1", status="candidate", total_mass_kg=sum(b["mass"] for b in facts["bodies"]),
               derived_from=dict(path=INPUTS["mjcf_v50"], sha256=B50.MJCF_SHA256),
               changes=dict(J4_ankle_df_limit_deg=list(ANKLE_DF_LIMIT_DEG) if J4_ANKLE_DF_LIMIT else None,
                            J6_foot_armature=FOOT_ARMATURE if J6_FOOT_ARMATURE else None),
               body_pairs_filtered=[list(p) for p in B50.BODY_PAIRS],
               ground_only_shapes=[g["name"] for b in facts["bodies"] for g in b["geoms"] if g["ground_only"]],
               inputs={k: dict(path=v, sha256=B50.sha(HERE / v)) for k, v in INPUTS.items()},
               outputs={k: dict(path=NAMES[k], sha256=B50.sha(out[k])) for k in ("mjcf", "usd", "joint_map")})
    out["manifest"].write_text(json.dumps(man, indent=1) + "\n")
    return man


def verify_manifest() -> dict:
    """Run-time check (no pxr / mujoco): every v5.1 file is the one the builder saw or wrote."""
    man = json.loads((HERE / NAMES["manifest"]).read_text())
    for row in list(man["inputs"].values()) + list(man["outputs"].values()):
        if B50.sha(HERE / row["path"]) != row["sha256"]:
            raise ValueError(f"human_model_v5.1 file differs from build_manifest.json: {row['path']} (rerun build_assets)")
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="rebuild in a temp dir and compare with the committed files")
    if not ap.parse_args().check:
        print(json.dumps(build(HERE)["outputs"], indent=1))
        return
    with tempfile.TemporaryDirectory() as td:
        build(Path(td))
        bad = [v for v in NAMES.values() if (Path(td) / v).read_bytes() != (HERE / v).read_bytes()]
    print("MISMATCH " + str(bad) if bad else f"check ok: {len(NAMES)} outputs byte-identical")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
