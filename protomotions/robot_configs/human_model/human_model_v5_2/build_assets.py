"""Write the human_model_v5.2 CANDIDATE assets (MJCF, USD, joint map, profile) from the human_model_v5.1 MJCF and profile.

assets/human_model_v5_2.xml = the v5.1 MJCF (SHA pinned below = v5.1 build_manifest outputs.mjcf) with the K5 text changes;
profiles/healthy_adult_v5_2.json = the v5.1 profile (SHA pinned) with K3, K4, K5. Each change has its own switch; with every
switch False both files equal the v5.1 ones (apart from the model name / profile id and description). Record and reasons:
human-controller output/261216/e03_hm52_plant_update (data/v52_decisions.json).

K3  hip abduction cap 98.8 -> 81.04 N m = Daun & Kibele 2019 human mean 1.28 N m/kg x 63.31 kg (adduction stays
    1.18 x 63.31 = 74.7058). Why: standard human = population mean; WBDS 1.4 m/s mean + 2 SD walking headroom 1.067 >= 1
    (joint_val F1 gate), mean demand 1.42 (261212 e01 data/j5_frontal_hip_headroom.csv). R_Hip_x: + = adduction, so the
    abduction cap is active_nm[0]; L_Hip_x mirrored: active_nm[1] (as 261212 e01 scripts/make_profile_v51.py).
K4  viscous damping (N m s/rad, both sides): Knee_y 0.4 (Wartenberg supine pendulum calibration: relaxation index and cycles
    inside human +- 2 SD, e03 data/wartenberg_sweep.json), Ankle_y 0.34 and Subtalar_x 0.15 (Lee, Krebs & Hogan 2014 IEEE
    TNSRE, relaxed seated, n 10), Hip_y / x / z 0.4, Shoulder_y / x / z 0.2, Elbow_y 0.1, Neck_* / Head_* 0.2 (ASSUMPTION: no
    human value found; leg value for the hip, half for the arm / neck, quarter for the elbow), Toe_y 0. Trunk (2.48-3.14) and
    wrist (0.279) unchanged. Explicit damping at 240 Hz: b dt / I_eff < 0.5 for every changed DOF (e03 data, stability table).
K5  ROM: ankle dorsiflexion hard limit 30 -> 40 deg (raw Ankle_y lower bound -30 -> -40; weight-bearing lunge 38.8 +- 5.2 deg,
    Konor 2012 n 20; stair descent 33.7-35.0 deg would be clipped about half the time at 30), knee hyperextension 12 -> 10 deg
    (raw Knee_y lower bound -12 -> -10; Gait2392 10 deg, recurvatum threshold 5-10 deg). The knee stop term (passive_v5_0)
    gives 100 N m at 10 deg, so the wall now comes before the 200 N m solver cap (v5.1: cap at 11.7 deg, wall 12 deg); the
    knee limit damping (3 -> 7 deg ramp) stays inside. Hip extension unchanged (30 deg). The clinical passive ROM (CDC knee
    1.3 deg) is matched by the passive torque, not by the wall.
K6 rest (K6_KEEP_V51_REST_TORQUE): for the trunk segments the linear-spring rest_deg is shifted so that spring + K6 terms give
    the same elastic torque at q = 0 as v5.1 (closed form; the spring stays linear, so the plant stays conservative). Only the
    K6-added bias is cancelled; the v5.1 spring bias (rest -3.45 deg, -1.87 N m at q = 0 on Torso/Spine/Chest_y) is kept because
    the v5.1 posture / trunk-tilt runs depend on it (coordinator decision 2026-12-16, one change per version): y rest -3.45 ->
    about -2.83 deg. Neck / Head / Shoulder / Elbow have no spring; their K6 tails give < 1e-8 N m at 0.
Unchanged v5.1 MJCF items: bodies, joints, geoms, keyframe, armature (J6), collision filters, USD writer (v5.0 builder).

  /home/ghlee/scratch/smpl2hm_venv/bin/python -m protomotions.robot_configs.human_model.human_model_v5_2.build_assets [--check]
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
MJCF = HERE / "assets/human_model_v5_2.xml"
NAMES = {"mjcf": "assets/human_model_v5_2.xml", "usd": "assets/human_model_v5_2.usda", "joint_map": "joint_map.json",
         "profile": "profiles/healthy_adult_v5_2.json", "manifest": "assets/build_manifest.json"}
INPUTS = {"mjcf_v51": "../human_model_v5_1/assets/human_model_v5_1.xml",
          "profile_v51": "../human_model_v5_1/profiles/healthy_adult_v5_1.json", "pd_table": "profiles/pd_v5_2.json"}
PINNED = {"mjcf_v51": "7b1a1ba9f3ddb51d9c0b16b5b4f8c785c38a99b92171f4e6f0779997ad69779f",       # v5.1 manifest outputs.mjcf
          "profile_v51": "f18a40395164946c0cf7a6105a274d23607de4059ea69b4224f07253734b2c67"}    # v5.1 manifest inputs.profile

K3_HIP_ABDUCTION_CAP = True
BODY_MASS_KG = 63.31
DAUN_NM_PER_KG = {"adduction": 1.18, "abduction": 1.28}
HIP_ABDUCTION_CAP_NM = (98.8, DAUN_NM_PER_KG["abduction"] * BODY_MASS_KG)          # v5.1 -> v5.2 (81.0368)

K4_DAMPING = True
DAMPING_NMS_PER_RAD = {      # DOF (both sides where sided) -> (N m s/rad, evidence tag)
    "Knee_y": (0.4, "WARTENBERG_HMV52_CAL"), "Ankle_y": (0.34, "LEE2014_ANKLE_IMPEDANCE"),
    "Subtalar_x": (0.15, "LEE2014_ANKLE_IMPEDANCE"),
    "Hip_y": (0.4, "ASSUMPTION"), "Hip_x": (0.4, "ASSUMPTION"), "Hip_z": (0.4, "ASSUMPTION"),
    "Shoulder_y": (0.2, "ASSUMPTION"), "Shoulder_x": (0.2, "ASSUMPTION"), "Shoulder_z": (0.2, "ASSUMPTION"),
    "Elbow_y": (0.1, "ASSUMPTION"),
    "Neck_y": (0.2, "ASSUMPTION"), "Neck_x": (0.2, "ASSUMPTION"), "Neck_z": (0.2, "ASSUMPTION"),
    "Head_y": (0.2, "ASSUMPTION"), "Head_x": (0.2, "ASSUMPTION"), "Head_z": (0.2, "ASSUMPTION"),
    "Toe_y": (0.0, "UNMEASURED"),
}

K5_ROM = True
ROM_LOWER_DEG = {"Ankle_y": (-30.0, -40.0, "KONOR2012_HMV52_K5"),     # raw lower bound v5.1 -> v5.2 (dorsiflexion = -Ankle_y)
                 "Knee_y": (-12.0, -10.0, "GAIT2392_HMV52_K5")}       # hyperextension = -Knee_y

K6_KEEP_V51_REST_TORQUE = True    # trunk segments: spring rest_deg shifted so spring + K6 terms give the v5.1 torque at q = 0


def k6_net_torque_at_zero():
    """{DOF: sum of the K6 term torques at q = 0} (single-DOF terms, so the other DOFs do not matter)."""
    import math
    from . import passive_v5_2 as P52
    out = {}
    if not P52.K6_END_RANGE:
        return out
    for t in P52.k6_terms():
        (dof, a), = t["coeff_per_rad"].items()
        z = min(t["offset"], t.get("exp_argument_max", math.inf))
        out[dof] = out.get(dof, 0.0) - t["energy_scale_j"] * math.exp(z) * a
    return out


def rest_keeping_v51_torque_deg(row, k6_net):
    """New rest (deg): spring torque at q = 0 (= k rest, k = k_negative if rest > 0 else k_positive) equals the v5.1 spring
    torque there minus the K6 terms' torque, so the total elastic torque at q = 0 is the v5.1 value (closed form)."""
    import math
    k_neg, k_pos = row["stiffness_nm_per_rad"]
    r0 = math.radians(row["rest_deg"])
    target = (k_neg if r0 > 0 else k_pos) * r0 - k6_net
    for k, ok in ((k_neg, lambda r: r > 0), (k_pos, lambda r: r <= 0)):
        if k > 0:
            r = target / k
            if ok(r):
                return math.degrees(r)
    raise RuntimeError("no spring branch keeps the v5.1 torque at q = 0")


SOURCES_V52 = {
    "DAUN2019_HMV52_K3": {
        "url": "https://doi.org/10.1371/journal.pone.0213361",
        "cohort": "Healthy women 19-29 y (AG25, n = 30); side-lying, hip 0 deg, knee extended; hand-held dynamometer make test",
        "location": "Isometric hip adduction 1.18 +- 0.21, abduction 1.28 +- 0.26 N m/kg; x 63.31 kg, human mean (v5.2 K3: the v5.1 "
                    "headroom raise to 98.8 N m removed; WBDS 1.4 m/s mean + 2 SD headroom 1.067, 261212 e01 data/j5_frontal_hip_headroom.csv)"},
    "WARTENBERG_HMV52_CAL": {
        "url": None, "cohort": "Healthy knee pendulum norms (Joghtaei 2015 n 15; no-spasticity relaxation index 1.4 +- 0.2, n 26)",
        "location": "Knee damping 0.4 N m s/rad calibrated on the v5.x supine Wartenberg pendulum: relaxation index and cycles inside human "
                    "+- 2 SD (output/261216/e03_hm52_plant_update data/wartenberg_sweep.json, lit_damping.json). Model calibration, not a "
                    "direct measurement"},
    "LEE2014_ANKLE_IMPEDANCE": {
        "url": "https://doi.org/10.1109/TNSRE.2014.2313838",
        "cohort": "Lee, Krebs & Hogan 2014 IEEE TNSRE; healthy young adults 21-37 y, 5 M / 5 F, relaxed, seated (knee flexed)",
        "location": "Relaxed viscosity dorsi/plantarflexion 0.34 (SE 0.02), inversion/eversion 0.15 (SE 0.03) N m s/rad "
                    "(e03 data/lit_damping.json; values read via secondary summaries)"},
    "KONOR2012_HMV52_K5": {
        "url": "https://pubmed.ncbi.nlm.nih.gov/22666642/",
        "cohort": "Konor et al. 2012 Int J Sports Phys Ther 7:279; healthy 20-34 y, n 20, weight-bearing lunge",
        "location": "Dorsiflexion 38.8 +- 5.2 (inclinometer) / 43.2 +- 5.8 deg (goniometer) -> hard limit 40 deg; stair descent "
                    "33.7-35.0 +- 5.1-6.6 deg (PMC9219291) (e03 data/lit_rom.json)"},
    "GAIT2392_HMV52_K5": {
        "url": "https://simtk.org/projects/opensim",
        "cohort": "OpenSim Gait2392 knee range; genu recurvatum threshold 5-10 deg",
        "location": "Knee hyperextension hard limit 10 deg; the clinical passive angle (CDC 1.3 +- 2.5 deg) is matched by the knee stop "
                    "term, not by the wall (e03 data/v52_decisions.json K5_rom)"},
}


def _dofs(prof, dof):
    return [n for n in (f"L_{dof}", f"R_{dof}", dof) if n in prof["joints"]]


def derive_profile(prof: dict) -> dict:
    """v5.1 profile dict -> v5.2 profile dict (new dict)."""
    import math  # noqa: F401
    prof = json.loads(json.dumps(prof))
    J = prof["joints"]
    prof["id"] = "human_model_v5_2"
    prof["description"] = ("human_model_v5.2 CANDIDATE (2026-12-16): v5.1 profile with K3 hip abduction cap (human mean), K4 viscous "
                           "damping, K5 ankle dorsiflexion 40 / knee hyperextension 10 deg limits (output/261216/e03_hm52_plant_update). "
                           + prof["description"])
    used = set()
    if K3_HIP_ABDUCTION_CAP:
        old, new = HIP_ABDUCTION_CAP_NM
        for s, k in (("R", 0), ("L", 1)):                # R_Hip_x + = adduction; L mirrored
            row = J[f"{s}_Hip_x"]
            if row["active_nm"][k] != old or abs(row["active_nm"][1 - k] - DAUN_NM_PER_KG["adduction"] * BODY_MASS_KG) > 1e-9:
                raise RuntimeError(f"{s}_Hip_x active_nm {row['active_nm']} is not the v5.1 [abduction, adduction] pair")
            row["active_nm"][k] = new
            row["evidence"]["active"] = "DAUN2019_HMV52_K3"; used.add("DAUN2019_HMV52_K3")
    if K4_DAMPING:
        for dof, (b, tag) in DAMPING_NMS_PER_RAD.items():
            names = _dofs(prof, dof)
            if not names:
                raise RuntimeError(f"no DOF {dof}")
            for n in names:
                J[n]["damping_nms_per_rad"] = b
                J[n]["evidence"]["damping"] = tag; used.add(tag)
    if K5_ROM:
        for dof, (old, new, tag) in ROM_LOWER_DEG.items():
            for n in _dofs(prof, dof):
                if J[n]["rom_deg"][0] != old:
                    raise RuntimeError(f"{n} lower bound {J[n]['rom_deg'][0]} != v5.1 {old}")
                J[n]["rom_deg"][0] = new
                J[n]["evidence"]["rom"] = tag; used.add(tag)
    if K6_KEEP_V51_REST_TORQUE:
        for dof, net in k6_net_torque_at_zero().items():
            row = J[dof]
            if dof.split("_")[0] in ("Torso", "Spine", "Chest") and max(row["stiffness_nm_per_rad"]) > 0:
                old = row["rest_deg"]
                row["rest_deg"] = rest_keeping_v51_torque_deg(row, net)
                row["note"] += f"; v5.2 K6 rest {old:g} -> {row['rest_deg']:.6f} deg (elastic torque at q = 0 kept at the v5.1 value)"
    for k in sorted(used & set(SOURCES_V52)):
        prof["sources"][k] = SOURCES_V52[k]
    return prof


def derive_mjcf(text: str) -> str:
    """v5.1 MJCF text -> v5.2 MJCF text; every substitution must hit exactly the expected lines (same style as v5.1 J4)."""
    def sub(pattern, repl, count):
        nonlocal text
        text, n = re.subn(pattern, repl, text)
        if n != count:
            raise RuntimeError(f"{pattern!r}: {n} matches, expected {count}")
    if K5_ROM:
        for dof, (old, new, _) in ROM_LOWER_DEG.items():
            sub(rf'(<joint name="[LR]_{dof}" [^>]*range="){old:g} ', rf'\g<1>{new:g} ', 2)
    return text.replace("<mujoco model=\"human_model_v5_1", "<mujoco model=\"human_model_v5_2")


def build(out_dir: Path) -> dict:
    for k, v in PINNED.items():
        if B50.sha(HERE / INPUTS[k]) != v:
            raise RuntimeError(f"{INPUTS[k]} is not the reviewed v5.1 file")
    out = {k: out_dir / v for k, v in NAMES.items()}
    for p in out.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    out["mjcf"].write_text(derive_mjcf((HERE / INPUTS["mjcf_v51"]).read_text()))
    prof_all = derive_profile(json.loads((HERE / INPUTS["profile_v51"]).read_text()))
    out["profile"].write_text(json.dumps(prof_all, indent=1) + "\n")
    facts = B50.model_facts(out["mjcf"])
    prof = prof_all["joints"]
    import numpy as np
    for b in facts["bodies"]:
        for j in b["joints"]:
            if not np.allclose(prof[j["name"]]["rom_deg"], j["range_deg"], atol=1e-9):
                raise RuntimeError(f"profile / MJCF limit mismatch: {j['name']}")
    rows = B50.build_usd(facts, out["usd"])
    for r in rows:
        r["source"] = "human_model_v5_2.xml"
    out["joint_map"].write_text(json.dumps(dict(model_id="human_model_v5_2", dof_count=len(rows), lower_dofs=14, joints=rows), indent=1) + "\n")
    man = dict(model_id="human_model_v5.2", status="candidate", total_mass_kg=sum(b["mass"] for b in facts["bodies"]),
               derived_from=dict(path=INPUTS["mjcf_v51"], sha256=PINNED["mjcf_v51"]),
               changes=dict(K3_hip_abduction_cap_nm=list(HIP_ABDUCTION_CAP_NM) if K3_HIP_ABDUCTION_CAP else None,
                            K4_damping_nms_per_rad={k: v[0] for k, v in DAMPING_NMS_PER_RAD.items()} if K4_DAMPING else None,
                            K5_rom_lower_deg={k: list(v[:2]) for k, v in ROM_LOWER_DEG.items()} if K5_ROM else None,
                            K6_rest_keep_v51_torque_deg={n: [json.loads((HERE / INPUTS["profile_v51"]).read_text())["joints"][n]["rest_deg"], r["rest_deg"]]
                                                   for n, r in prof_all["joints"].items() if "v5.2 K6 rest" in r.get("note", "")} or None),
               body_pairs_filtered=[list(p) for p in B50.BODY_PAIRS],
               ground_only_shapes=[g["name"] for b in facts["bodies"] for g in b["geoms"] if g["ground_only"]],
               inputs={k: dict(path=v, sha256=B50.sha(HERE / v)) for k, v in INPUTS.items()},
               outputs={k: dict(path=NAMES[k], sha256=B50.sha(out[k])) for k in ("mjcf", "usd", "joint_map", "profile")})
    out["manifest"].write_text(json.dumps(man, indent=1) + "\n")
    return man


def verify_manifest() -> dict:
    """Run-time check (no pxr / mujoco): every v5.2 file is the one the builder saw or wrote."""
    man = json.loads((HERE / NAMES["manifest"]).read_text())
    for row in list(man["inputs"].values()) + list(man["outputs"].values()):
        if B50.sha(HERE / row["path"]) != row["sha256"]:
            raise ValueError(f"human_model_v5.2 file differs from build_manifest.json: {row['path']} (rerun build_assets)")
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
