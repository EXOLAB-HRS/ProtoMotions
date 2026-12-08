"""Build the human_model_v4.2 assets from the v2 / v3.1 / v3.5 sources (originals are only read).

human_model_v4.2 body = the v4.0 plant body (v2 geometry, v3.1 collision filtering, v3.5 de Leva mass properties) with
  1. the sphere-contact foot (foot_design.py: 6 spheres per foot, ankle / toe boxes raised, toe box rear cut to the MTP
     origin; reviewed design output/261208/e02_sphere_foot_candidate), and
  2. the human-range joint limits of profiles/healthy_adult_v4_2.json (rom_deg; reviewed ROM audit
     output/261208/e04_rom_audit_v42: 16 limit values on 8 DOF types x L/R).
The profile JSON is the single source of the limit values and foot_design.py of the foot geometry; this script writes
every file below from them, so a later tweak is one constant + one rerun.

Writes (assets/ unless noted):
  human_model_v4_2_base.usda       full copy of human_model_v2.usda + spheres / raised boxes + v4.2 limits (role of v2)
  human_model_v4_2_collision.usda  byte copy of human_model_v3_1.usda (filtered-pair overlay); ONLY its subLayers path
                                   changed to human_model_v4_2_base.usda                         (role of v3.1)
  human_model_v4_2.usda            byte copy of human_model_v3_5.usda (de Leva mass overlay); ONLY its subLayers path
                                   changed to human_model_v4_2_collision.usda = the ROOT layer the plant loads (v3.5)
  human_model_v4_2.xml             human_model_v2.xml + same foot + limits: kinematic MJCF (robot asset_file_name, motion
                                   packs, retargeting), role of human_model_v2.xml
  human_model_v4_2_bsp.xml         human_model_v3_5.xml + same foot + limits: MuJoCo twin of the composed USD stack
  ../joint_map.json                human_model_v2/joint_map.json with model_id human_model_v4_2 (joint frames unchanged)
  build_manifest.json              foot parameters, design, limit changes, source and output SHA-256
Overlays are copied as text (not re-exported) so their authored values stay byte-identical to v3.1 / v3.5.

Run with an interpreter that has pxr and mujoco (the reviewed e02/e04 copies used usd-core 26.8):
  /home/ghlee/scratch/smpl2hm_venv/bin/python -m protomotions.robot_configs.human_model.human_model_v4_2.build_assets [--check]
--check rebuilds into a temporary directory and fails unless every output is byte-identical to the committed one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import foot_design as FD

HERE = Path(__file__).resolve().parent
HM = HERE.parent
PROFILE = HERE / "profiles/healthy_adult_v4_2.json"
SOURCES = {
    "v2_usd": HM / "human_model_v2/assets/human_model_v2.usda",
    "v31_usd": HM / "human_model_v3_1/assets/human_model_v3_1.usda",
    "v35_usd": HM / "human_model_v3_5/assets/human_model_v3_5.usda",
    "v2_xml": HM / "human_model_v2/assets/human_model_v2.xml",
    "v35_xml": HM / "human_model_v3_5/assets/human_model_v3_5.xml",
    "v2_joint_map": HM / "human_model_v2/joint_map.json",
}
# Pinned: the reviewed e02 / e04 work was built on exactly these bytes (12-06 heel-fixed v2 USD).
SOURCE_SHA256 = {
    "v2_usd": "bff8e48b8bd234949fa877deda0e4c1e66313affc8fca6e44d847e5b272af233",
    "v31_usd": "958e7f6ab76d61ebfe2cdc331409b767e07da32f1ba6558522f729859e5c7e51",
    "v35_usd": "ec01f54654a543be187f374fc89452be3a98532d3f71bfe5932017ab9c4210b9",
    "v2_xml": "95ae220ab944e319f226476016fdda0f487aeb4c078f4f9aad4db4cb6ad8b722",
    "v35_xml": "8c3f2b34e6e90d3b69c2ffe2e29afad539615e7bea56fb900ce641aaf5cbe9f3",
}
NAMES = {
    "base_usd": "assets/human_model_v4_2_base.usda",
    "collision_usd": "assets/human_model_v4_2_collision.usda",
    "usd": "assets/human_model_v4_2.usda",
    "mjcf": "assets/human_model_v4_2.xml",
    "mjcf_bsp": "assets/human_model_v4_2_bsp.xml",
    "joint_map": "joint_map.json",
    "manifest": "assets/build_manifest.json",
}
SUBLAYER = {"collision_usd": ("../../human_model_v2/assets/human_model_v2.usda", "human_model_v4_2_base.usda"),
            "usd": ("../../human_model_v3_1/assets/human_model_v3_1.usda", "human_model_v4_2_collision.usda")}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def foot_parameters() -> dict:
    return dict(r_heel=FD.R_HEEL, r_met=FD.R_MET, r_toe=FD.R_TOE, obliq=FD.OBLIQ, met_mode=FD.MET_MODE,
                ankle_box_raise=FD.ANKLE_BOX_RAISE, toe_box_raise=FD.TOE_BOX_RAISE, toe_box_trim_rear=FD.TOE_BOX_TRIM_REAR)


def foot_design(xml_path) -> dict:
    p = foot_parameters()
    return FD.design(xml_path, r_heel=p["r_heel"], r_met=p["r_met"], r_toe=p["r_toe"], obliq=p["obliq"], raise_box=True,
                     met_mode=p["met_mode"], toe_box_raise=p["toe_box_raise"], toe_box_trim_rear=p["toe_box_trim_rear"],
                     ankle_box_raise=p["ankle_box_raise"])


def profile_limits() -> dict[str, tuple[float, float]]:
    prof = json.loads(PROFILE.read_text())
    return {n: (float(r["rom_deg"][0]), float(r["rom_deg"][1])) for n, r in prof["joints"].items()}


def _fmt(v: float) -> str:
    return f"{v:g}"


def _usd_limits(text: str, limits) -> tuple[str, list]:
    """Rewrite physics:lower/upperLimit of every PhysicsRevoluteJoint whose value differs from `limits` (text edit, as
    e04 apply_limits.py, so all other bytes stay)."""
    lines, cur, changes = text.splitlines(keepends=True), None, []
    for i, line in enumerate(lines):
        m = re.search(r'def PhysicsRevoluteJoint "([^"]+)"', line)
        if m:
            cur = m.group(1)
        m = re.match(r"(\s*float physics:)(lower|upper)(Limit = )(\S+)(\s*)$", line)
        if m and cur in limits:
            new, old = limits[cur][0 if m.group(2) == "lower" else 1], float(m.group(4))
            if abs(new - old) > 1e-4:          # USD stores float32 (11.666667 for 35/3): rewrite real changes only
                lines[i] = f"{m.group(1)}{m.group(2)}{m.group(3)}{_fmt(new)}{m.group(5)}"
                changes.append((cur, m.group(2), old, new))
    return "".join(lines), changes


def _mjcf_limits(text: str, limits) -> tuple[str, list]:
    lines, changes = text.splitlines(keepends=True), []
    for i, line in enumerate(lines):
        def rep(m):
            seg = m.group(0)
            name = re.search(r'name="([^"]+)"', seg)
            rm = re.search(r'range="([^"]+)"', seg)
            if name is None or rm is None or name.group(1) not in limits:
                return seg
            lo, hi = limits[name.group(1)]
            olo, ohi = map(float, rm.group(1).split())
            if abs(lo - olo) < 1e-9 and abs(hi - ohi) < 1e-9:
                return seg
            changes.append((name.group(1), (olo, ohi), (lo, hi)))
            return seg.replace(rm.group(0), f'range="{_fmt(lo)} {_fmt(hi)}"')
        lines[i] = re.sub(r"<joint\b[^>]*>", rep, line)
    return "".join(lines), changes


def build_base_usd(src: Path, dst: Path, des: dict, limits) -> list:
    """e02 build_candidate.build_usd (spheres in each foot body's "collisions" group, raised / trimmed boxes) + limits."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    tmp = dst.with_suffix(".spheres.usda")
    if tmp.exists():
        tmp.unlink()
    lay = Sdf.Layer.CreateNew(str(tmp))
    lay.TransferContent(Sdf.Layer.FindOrOpen(str(src)))
    st = Usd.Stage.Open(lay)
    for s, d in des.items():
        for part in ("Ankle", "Toe"):
            grp = st.GetPrimAtPath(f"/smpl_humanoid/bodies/{s}_{part}").GetChild("collisions")
            gt = np.zeros(3)
            if grp.GetAttribute("xformOp:translate"):
                gt = np.array(grp.GetAttribute("xformOp:translate").Get())
            cube = [c for c in grp.GetChildren() if c.GetTypeName() == "Cube"][0]
            b = d["boxes"][part]
            t = np.array(cube.GetAttribute("xformOp:transform").Get().ExtractTranslation())
            assert np.allclose(t + gt, b["orig_pos"], atol=1e-6), (s, part, t + gt, b["orig_pos"])   # USD box == MJCF box
            h, p = np.array(b["half"]), np.array(b["pos"]) - gt
            cube.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(h[0], 0, 0, 0, 0, h[1], 0, 0, 0, 0, h[2], 0, p[0], p[1], p[2], 1))
            cube.GetAttribute("extent").Set([Gf.Vec3f(*(-h)), Gf.Vec3f(*h)])
            for sp in [x for x in d["spheres"] if x["body"] == f"{s}_{part}"]:
                prim = UsdGeom.Sphere.Define(st, grp.GetPath().AppendChild(sp["name"]))
                prim.CreateRadiusAttr(sp["r"])
                prim.CreateExtentAttr([Gf.Vec3f(-sp["r"]), Gf.Vec3f(sp["r"])])
                prim.CreatePurposeAttr("guide")
                prim.AddTranslateOp().Set(Gf.Vec3d(*(np.array(sp["pos"]) - gt)))
                UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
    lay.Save()
    text, changes = _usd_limits(tmp.read_text(), limits)
    tmp.unlink()
    dst.write_text(text)
    return changes


def build_overlay(src: Path, dst: Path, old_sub: str, new_sub: str) -> None:
    text = src.read_text()
    old = f"@{old_sub}@"
    if text.count(old) != 1 or len(re.findall(r"@[^@\s]+@", text)) != 1:
        raise ValueError(f"{src}: expected exactly one asset path {old}")
    dst.write_text(text.replace(old, f"@{new_sub}@"))


def build_mjcf(src: Path, dst: Path, des: dict, limits) -> dict:
    """e02 build_candidate.build_mjcf (toe inertial made explicit, boxes, sphere geoms after the box) + limits."""
    import mujoco
    m0 = mujoco.MjModel.from_xml_path(str(src))
    tree = ET.parse(src)
    bodies = {b.get("name"): b for b in tree.getroot().iter("body")}
    for s, d in des.items():
        for part in ("Ankle", "Toe"):
            body = bodies[f"{s}_{part}"]
            if body.find("inertial") is None:                      # v2.xml toe mass comes from the box -> freeze it
                bid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, f"{s}_{part}")
                assert np.allclose(m0.body_iquat[bid], [1, 0, 0, 0])
                body.insert(0, ET.Element("inertial", pos=" ".join(repr(float(x)) for x in m0.body_ipos[bid]),
                                          mass=repr(float(m0.body_mass[bid])),
                                          diaginertia=" ".join(repr(float(x)) for x in m0.body_inertia[bid])))
            g = [g for g in body.findall("geom") if g.get("type") == "box"][0]
            b = d["boxes"][part]
            assert np.allclose(np.fromstring(g.get("pos"), sep=" "), b["orig_pos"], atol=1e-9)
            g.set("pos", " ".join(repr(float(x)) for x in b["pos"]))
            g.set("size", " ".join(repr(float(x)) for x in b["half"]))
            idx = list(body).index(g)
            for k, sp in enumerate([x for x in d["spheres"] if x["body"] == f"{s}_{part}"]):
                body.insert(idx + 1 + k, ET.Element(
                    "geom", name=f"{s}_{sp['name']}", type="sphere", size=repr(sp["r"]),
                    pos=" ".join(repr(float(x)) for x in sp["pos"]), density="0", contype="7", conaffinity="1",
                    condim="3", margin="0.001", rgba="0.2 0.5 0.8 1"))
    tmp = dst.with_suffix(".spheres.xml")
    tree.write(tmp)
    text, changes = _mjcf_limits(tmp.read_text(), limits)
    tmp.unlink()
    dst.write_text(text)
    m1 = mujoco.MjModel.from_xml_path(str(dst))
    dm = float(np.abs(m1.body_mass - m0.body_mass).max())
    di = float(np.abs(m1.body_inertia - m0.body_inertia).max())
    assert dm < 1e-9 and di < 1e-12, (dm, di)                     # foot geoms carry no mass
    return dict(max_body_mass_diff_kg=dm, max_body_inertia_diff=di, ngeom=[int(m0.ngeom), int(m1.ngeom)],
                limit_changes=[dict(joint=n, old=list(o), new=list(v)) for n, o, v in changes])


def build(out_dir: Path) -> dict:
    for k, want in SOURCE_SHA256.items():
        if sha(SOURCES[k]) != want:
            raise RuntimeError(f"human_model_v4.2 source {SOURCES[k]} changed (sha {sha(SOURCES[k])[:12]} != {want[:12]})")
    limits = profile_limits()
    des = foot_design(SOURCES["v2_xml"])
    if json.dumps(des) != json.dumps(foot_design(SOURCES["v35_xml"])):
        raise RuntimeError("v2 and v3.5 MJCF foot boxes differ")
    out = {k: out_dir / v for k, v in NAMES.items()}
    out["mjcf"].parent.mkdir(parents=True, exist_ok=True)
    usd_changes = build_base_usd(SOURCES["v2_usd"], out["base_usd"], des, limits)
    build_overlay(SOURCES["v31_usd"], out["collision_usd"], *SUBLAYER["collision_usd"])
    build_overlay(SOURCES["v35_usd"], out["usd"], *SUBLAYER["usd"])
    mj = {"mjcf": build_mjcf(SOURCES["v2_xml"], out["mjcf"], des, limits),
          "mjcf_bsp": build_mjcf(SOURCES["v35_xml"], out["mjcf_bsp"], des, limits)}
    jm = json.loads(SOURCES["v2_joint_map"].read_text())
    jm["model_id"] = "human_model_v4_2"
    jm["derived_from"] = dict(path="human_model_v2/joint_map.json", sha256=sha(SOURCES["v2_joint_map"]),
                              note="joint frames, axes and neutral positions unchanged in v4.2 (foot geoms and limits only)")
    out["joint_map"].write_text(json.dumps(jm, indent=2) + "\n")
    manifest = dict(
        model_id="human_model_v4.2", status="candidate",
        foot_parameters=foot_parameters(), foot_design=des,
        limits_source=dict(path="profiles/healthy_adult_v4_2.json", sha256=sha(PROFILE)),
        usd_limit_changes=[dict(joint=n, side=s, old=o, new=v) for n, s, o, v in usd_changes],
        mjcf=mj,
        sources={k: dict(path=str(p.relative_to(HM)), sha256=sha(p)) for k, p in SOURCES.items()},
        outputs={k: dict(path=NAMES[k], sha256=sha(p)) for k, p in out.items() if k != "manifest"},
    )
    out["manifest"].write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="rebuild in a temp dir and compare with the committed files")
    a = ap.parse_args()
    if not a.check:
        m = build(HERE)
        print(json.dumps(dict(outputs=m["outputs"], usd_limit_changes=len(m["usd_limit_changes"]),
                              mjcf_limit_changes={k: len(v["limit_changes"]) for k, v in m["mjcf"].items()}), indent=1))
        return
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        build(td)
        bad = [v for v in NAMES.values() if (td / v).read_bytes() != (HERE / v).read_bytes()]
        if bad:
            print("MISMATCH", bad)
            sys.exit(1)
        print("check ok: all", len(NAMES), "outputs byte-identical to the committed files")


if __name__ == "__main__":
    main()
