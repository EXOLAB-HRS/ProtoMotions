"""Write the human_model_v5.0 USD from its MJCF (the only writer of assets/human_model_v5_0.usda and joint_map.json).

Source of the body: assets/human_model_v5_0.xml = byte copy of the reviewed human_model_v5_0_r3.xml (SHA pinned below):
masses, centres of mass, inertias, joint origins, axes, limits, collision shapes. Nothing is computed from shape density.

v5.0 is one self-contained layer (no v2 / v3.x sublayers, because every body, joint and shape changed):
  bodies   26 links with explicit mass / CoM / principal inertia; multi-DOF joints are serial hinges through massless
           "_joint_frame_<body>_<i>" links (1e-6 kg, 1e-9 kg m^2), as in human_model_v2 / v4.2.
  colliders one prim per MJCF geom, named like the geom ("L_heel_med"; unnamed geoms "<body>_geom<i>").
  filters  (a) link pairs: BODY_PAIRS (31 = usd_collision_spec_r3.json); the Pelvis end is its collider shape, never the
           Pelvis link prim, which is the articulation root and would filter the whole body;
           (b) ground-only shapes (MJCF contype 2 / conaffinity 0: 6 spheres + toe_box per foot): Toe links hold only such
               shapes, so they are filtered link-wise against every other link; the four spheres of an Ankle link sit next
               to foot_core (which must hit the other leg), so they carry a shape-wise filter against every other link.
  contact / rest offsets (0.02 / 0 m) are set at spawn by the simulator config, as for every older model.

  /home/ghlee/scratch/smpl2hm_venv/bin/python -m protomotions.robot_configs.human_model.human_model_v5_0.build_assets [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MJCF = HERE / "assets/human_model_v5_0.xml"
MJCF_SHA256 = "2fa83d815e6d849db2edac25da1d64f73e018a21e07b844f23ad54aea7282684"
NAMES = {"usd": "assets/human_model_v5_0.usda", "joint_map": "joint_map.json", "manifest": "assets/build_manifest.json"}
INPUTS = {"mjcf": "assets/human_model_v5_0.xml", "profile": "profiles/healthy_adult_v5_0.json", "pd_table": "profiles/pd_v5_0.json"}
FRAME_MASS, FRAME_INERTIA = 1e-6, 1e-9
_ONE = [("Chest", "Head"), ("Chest", "Neck"), ("Chest", "Spine"), ("Chest", "Torso"), ("Head", "Neck"), ("Pelvis", "Torso"),
        ("Spine", "Torso"), ("L_Knee", "R_Toe"), ("L_Toe", "R_Knee")]
_SIDE = [("Chest", "{s}_Shoulder"), ("Chest", "{s}_Thorax"), ("{s}_Ankle", "{s}_Knee"), ("{s}_Ankle", "{s}_Toe"),
         ("{s}_Elbow", "{s}_Shoulder"), ("{s}_Elbow", "{s}_Wrist"), ("{s}_Hand", "{s}_Wrist"), ("{s}_Hip", "{s}_Knee"),
         ("{s}_Hip", "Pelvis"), ("{s}_Knee", "{s}_Toe"), ("{s}_Shoulder", "{s}_Thorax")]
BODY_PAIRS = sorted(tuple(sorted(p)) for p in _ONE + [(a.format(s=s), b.format(s=s)) for s in "LR" for a, b in _SIDE])


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model_facts(xml=MJCF) -> dict:
    """Bodies, hinges and geoms of the MJCF in MuJoCo order (SI units, q = 0 frames, all link frames parallel to world)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml))
    if not (np.allclose(m.body_quat, [1, 0, 0, 0]) and np.allclose(m.jnt_pos, 0)):
        raise ValueError("v5.0 builder expects parallel link frames and joints at the link origins")
    name = lambda t, i: mujoco.mj_id2name(m, t, i)
    B, J, G = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_GEOM
    bodies, world = [], {0: np.zeros(3)}
    for b in range(1, m.nbody):
        world[b] = world[m.body_parentid[b]] + m.body_pos[b]
        hinges = [j for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]) if m.jnt_type[j] == 3]
        geoms = []
        for k, g in enumerate(range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])):
            geoms.append(dict(name=name(G, g) or f"{name(B, b)}_geom{k}", type={2: "sphere", 3: "capsule", 6: "box"}[int(m.geom_type[g])],
                              size=m.geom_size[g].copy(), pos=m.geom_pos[g].copy(), quat=m.geom_quat[g].copy(),
                              ground_only=int(m.geom_contype[g]) == 2 and int(m.geom_conaffinity[g]) == 0))
        bodies.append(dict(name=name(B, b), parent=name(B, m.body_parentid[b]), pos=m.body_pos[b].copy(), world=world[b],
                           mass=float(m.body_mass[b]), com=m.body_ipos[b].copy(), inertia=m.body_inertia[b].copy(),
                           iquat=m.body_iquat[b].copy(), geoms=geoms,
                           joints=[dict(name=name(J, j), axis=m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j]),
                                        range_deg=np.degrees(m.jnt_range[j])) for j in hinges]))
    return dict(bodies=bodies)


def build_usd(facts, dst: Path) -> list:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/smpl_humanoid")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/smpl_humanoid/bodies")
    UsdGeom.Scope.Define(stage, "/smpl_humanoid/joints")
    P = "/smpl_humanoid/bodies/"
    f3, qf = (lambda v: Gf.Vec3f(*map(float, v))), (lambda q: Gf.Quatf(*map(float, q)))

    def link(name, world, mass, com, inertia, quat):
        x = UsdGeom.Xform.Define(stage, P + name)
        x.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float, world))))
        UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
        a = UsdPhysics.MassAPI.Apply(x.GetPrim())
        a.CreateMassAttr(float(mass)); a.CreateCenterOfMassAttr(f3(com))
        a.CreateDiagonalInertiaAttr(f3(inertia)); a.CreatePrincipalAxesAttr(qf(quat))
        return x.GetPrim()

    def shape(parent, g, collide):
        path = f"{parent}/{g['name']}"
        if g["type"] == "box":
            s = UsdGeom.Cube.Define(stage, path); s.CreateSizeAttr(2.0); h = g["size"][:3]; scale = h; ext = [1, 1, 1]
        elif g["type"] == "sphere":
            s = UsdGeom.Sphere.Define(stage, path); r = float(g["size"][0]); s.CreateRadiusAttr(r); scale = [1, 1, 1]; ext = [r] * 3
        else:
            s = UsdGeom.Capsule.Define(stage, path); r, hl = map(float, g["size"][:2])
            s.CreateRadiusAttr(r); s.CreateHeightAttr(2 * hl); s.CreateAxisAttr("Z"); scale = [1, 1, 1]; ext = [r, r, hl + r]
        s.CreateExtentAttr([f3([-e for e in ext]), f3(ext)])
        s.AddTranslateOp().Set(Gf.Vec3d(*map(float, g["pos"])))
        s.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*map(float, g["quat"])))
        if g["type"] == "box":
            s.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, scale)))
        if collide:
            s.CreatePurposeAttr("guide")
            UsdPhysics.CollisionAPI.Apply(s.GetPrim())
        return s.GetPrim()

    rows, pos = [], {b["name"]: b["world"] for b in facts["bodies"]}
    for b in facts["bodies"]:
        prim = link(b["name"], b["world"], b["mass"], b["com"], b["inertia"], b["iquat"])
        if b["parent"] == "world":
            UsdPhysics.ArticulationRootAPI.Apply(prim)
        if b["geoms"]:
            for grp in ("collisions", "visuals"):
                UsdGeom.Scope.Define(stage, f"{P}{b['name']}/{grp}")
                for g in b["geoms"]:
                    shape(f"{P}{b['name']}/{grp}", g, grp == "collisions")
    for b in facts["bodies"]:
        if not b["joints"]:
            continue
        chain = [b["parent"]] + [f"_joint_frame_{b['name']}_{i}" for i in range(len(b["joints"]) - 1)] + [b["name"]]
        for f in chain[1:-1]:
            pos[f] = b["world"]
            link(f, b["world"], FRAME_MASS, [0, 0, 0], [FRAME_INERTIA] * 3, [1, 0, 0, 0])
        for i, j in enumerate(b["joints"]):
            h = UsdPhysics.RevoluteJoint.Define(stage, f"/smpl_humanoid/joints/{j['name']}")
            off = b["pos"] if i == 0 else np.zeros(3)
            rot = Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*map(float, j["axis"]))).GetQuat())
            h.CreateAxisAttr("X")
            h.CreateBody0Rel().SetTargets([P + chain[i]]); h.CreateBody1Rel().SetTargets([P + chain[i + 1]])
            h.CreateLocalPos0Attr(f3(off)); h.CreateLocalPos1Attr(Gf.Vec3f(0))
            h.CreateLocalRot0Attr(rot); h.CreateLocalRot1Attr(rot)
            h.CreateLowerLimitAttr(float(j["range_deg"][0])); h.CreateUpperLimitAttr(float(j["range_deg"][1]))
            d = UsdPhysics.DriveAPI.Apply(h.GetPrim(), "angular")
            d.CreateTypeAttr("force"); d.CreateStiffnessAttr(0.0); d.CreateDampingAttr(0.0)
            rows.append(dict(name=j["name"], parent=chain[i], child=chain[i + 1], axis_local=[float(x) for x in j["axis"]],
                             offset_parent=[float(x) for x in off], source="human_model_v5_0.xml"))

    # ---- collision filters
    # PhysX reads a filter on the articulation-root prim (Pelvis) as "the whole articulation": a Pelvis - L_Hip link pair
    # switched off every self-contact of L_Hip (GPU test 2026-12-09). Filters therefore name the Pelvis collider shape.
    shaped = [b["name"] for b in facts["bodies"] if b["geoms"]]
    base = facts["bodies"][0]
    if len(base["geoms"]) != 1:
        raise ValueError("expected one Pelvis shape")
    ref = {n: P + n for n in shaped}
    ref[base["name"]] = f"{P}{base['name']}/collisions/{base['geoms'][0]['name']}"
    targets = {}
    for a, c in BODY_PAIRS:
        targets.setdefault(ref[a], set()).add(ref[c])
    for b in facts["bodies"]:
        ground = [g for g in b["geoms"] if g["ground_only"]]
        others = {ref[o] for o in shaped if o != b["name"]}
        if ground and len(ground) == len(b["geoms"]):
            targets.setdefault(P + b["name"], set()).update(others)
        else:
            for g in ground:
                targets[f"{P}{b['name']}/collisions/{g['name']}"] = others
    for path in sorted(targets):
        UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path)).CreateFilteredPairsRel().SetTargets(
            [Sdf.Path(t) for t in sorted(targets[path])])
    dst.write_text(stage.GetRootLayer().ExportToString())
    return rows


def build(out_dir: Path) -> dict:
    if sha(MJCF) != MJCF_SHA256:
        raise RuntimeError(f"{MJCF} is not the reviewed r3 file")
    facts = model_facts()
    prof = json.loads((HERE / INPUTS["profile"]).read_text())["joints"]
    for b in facts["bodies"]:
        for j in b["joints"]:
            if not np.allclose(prof[j["name"]]["rom_deg"], j["range_deg"], atol=1e-9):
                raise RuntimeError(f"profile / MJCF limit mismatch: {j['name']}")
    out = {k: out_dir / v for k, v in NAMES.items()}
    out["usd"].parent.mkdir(parents=True, exist_ok=True)
    rows = build_usd(facts, out["usd"])
    out["joint_map"].write_text(json.dumps(dict(model_id="human_model_v5_0", dof_count=len(rows), lower_dofs=14, joints=rows), indent=1) + "\n")
    man = dict(model_id="human_model_v5.0", status="candidate", total_mass_kg=sum(b["mass"] for b in facts["bodies"]),
               body_pairs_filtered=[list(p) for p in BODY_PAIRS],
               ground_only_shapes=[g["name"] for b in facts["bodies"] for g in b["geoms"] if g["ground_only"]],
               inputs={k: dict(path=v, sha256=sha(HERE / v)) for k, v in INPUTS.items()},
               outputs={k: dict(path=NAMES[k], sha256=sha(out[k])) for k in ("usd", "joint_map")})
    out["manifest"].write_text(json.dumps(man, indent=1) + "\n")
    return man


def verify_manifest() -> dict:
    """Run-time check (no pxr / mujoco): every v5.0 file is the one the builder saw or wrote."""
    man = json.loads((HERE / NAMES["manifest"]).read_text())
    for row in list(man["inputs"].values()) + list(man["outputs"].values()):
        if sha(HERE / row["path"]) != row["sha256"]:
            raise ValueError(f"human_model_v5.0 file differs from build_manifest.json: {row['path']} (rerun build_assets)")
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
