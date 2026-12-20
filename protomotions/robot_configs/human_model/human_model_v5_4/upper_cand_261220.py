"""Upper-body CANDIDATE on joint_plant_v5.4 (2026-12-20; NOT a new version: the number needs the user's approval).

Switch: environment HC_HUMAN_UPPER_CAND = "1" / "true" / "on" (default off). It is read ONCE, when human_model_v5_4.model_config is
imported (model_config.UPPER_CAND), because it selects files (profile, MJCF, USD, joint map) through model_config.MODEL, which
the registry reads at import. With it off nothing changes: model_config.MODEL, the profile, the assets and the passive terms are
the joint_plant_v5.4 ones byte for byte (tests/common/test_human_model_v54_upper_cand.py). A run with it on is a CANDIDATE plant,
not joint_plant_v5.4. Record: human-plant-v2 output/261220/e08_upper_plant_candidate (data/upper_decisions.json).

U1  trunk lateral bend (Torso_x / Spine_x / Chest_x) and axial rotation (Torso_z / Spine_z / Chest_z): the v5.2 K6
    ASSUMPTION_HMV52_END_STOP terms are replaced by McGill 1994 whole-lumbar passive stiffness, read from Watt et al. 2022 (Med Biol
    Eng Comput 60:2133, meta-analysis) Table 3 (lateral bend right, n 37: 0.32 N m/deg at 2 deg, 2.16 at 20 deg) and Table 4
    (axial rotation clockwise, n 37: 0.13 at 2 deg, 0.64 at 24 deg). Same construction as the v5.2 K6 sagittal McGill terms
    (passive_v5_2.mcgill_trunk_anchors, generalised here and checked to reproduce it): one exponential per segment and end on
    top of the linear spring, the 3 segments in series share the total angle equally (segment stiffness = 3 x total), spring +
    term + the opposite term's tangent meet both points; where the spring alone exceeds the low point (axial: 9.0 > 7.4 N m/rad
    total) the term is 10 % of the spring there; exponent capped at the outer McGill point (v5.2 K2). ASSUMPTION: left bend =
    right bend and counter-clockwise = clockwise (only one side measured), so the two ends are mirror images and the elastic
    torque at q = 0 is exactly 0 (rest_deg of the x / z springs set to 0 by the v5.2 K6 rest rule).
U2  shoulder hard limit, abduction only: Gill et al. 2020 (BMC Musculoskelet Disord 21:676) Table 2 ACTIVE standing abduction,
    inclinometer on the humerus (= thoracohumeral elevation: girdle + glenohumeral). Model reach = R_Thorax_x + R_Shoulder_x
    (MuJoCo forward kinematics, humerus vs the chest vertical) = 48 + 120 = 168 deg < target 180 deg = min(anatomical maximum
    180 deg [arm vertical overhead: the elevation angle is measured from the hanging arm, 180 = humerus parallel to the trunk
    long axis; more needs trunk side bend, which the trunk DOFs give], mean + 2 SD = 191.0 (all ages, equal-sex) / 184.8 (25-29 y)).
    Widened on Shoulder_x (R lower -120 -> -132, L upper 120 -> 132), not on Thorax_x: the PD action table is kept (action
    compatibility) and its Thorax_x command range ends at -54.8 deg while Shoulder_x spans -188..172 deg. Which DOF carries the
    extra 12 deg is an ASSUMPTION (no verified scapulohumeral-rhythm data). Flexion (reach 180 through Thorax_y -15 + Shoulder_y
    -170.4 >= 180) and external rotation (Thorax_z -15 + Shoulder_z -90 = 105 >= mean + 2 SD 94.6 / 100.2 deg) already pass:
    unchanged. The K6 ASSUMPTION end stops of Shoulder_x are recomputed with the candidate row (same rule, v5.2 K6 (b)).
U3  shoulder abduction strength (R_Shoulder_x active_nm[0], L mirrored active_nm[1]): Harbo et al. 2012 (Eur J Appl Physiol
    112:267; PDF human-plant-v2 database_paper/12_s00421-011-1975-3.pdf, read 2026-12-20) isometric abduction at the neutral
    position, Biodex, seated, dominant arm, gravity corrected. Table 1 regression (peak torque = intercept + b_age age + b_height
    height + b_mass mass): M (n 78) -30.8 - 0.24 age + 36 height + 0.49 mass, F (n 69) -28.2 - 0.21 age + 35 height + 0.29 mass,
    read at the profile's strength_reference_size (63.31 kg, 1.7157 m) and the mean age of the youngest group (Table 5 footnote: M
    24, F 25 y), the two sexes averaged 50 / 50 -> 50.59 N m. This is the size rule joint_val_v3 already uses for Harbo
    (reference/additions_261217b.json size_normalisation). Table 3 means (M 61.1 +- 14.1, F 38.0 +- 8.66 N m) are reported, not
    used. Replaces Morin 2023 80.8 N m x 63.31 / 71.8 = 71.25 N m (body_mass_proxy). Adduction (Danneskiold-Samsoe 2009, 65.8 N m)
    has no isometric Harbo value: unchanged, still a PROXY.
Not changed (data abstract-level, not verified or absent; table in the e08 record): elbow passive stiffness (Wiegner & Watts 1986,
abstract), neck / head / shoulder / elbow end stops, all upper-body damping, thorax strength 20 N m, shoulder flexion / extension /
rotation strength, elbow and shoulder flexion limits (= CDC clinical passive means; the passive torque curve there is unmeasured).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

ENV = "HC_HUMAN_UPPER_CAND"
HERE = Path(__file__).resolve().parent
CAND_DIR = "candidates/upper_261220"
NAMES = {"mjcf": f"{CAND_DIR}/human_model_v5_4_uppercand.xml", "usd": f"{CAND_DIR}/human_model_v5_4_uppercand.usda",
         "profile": f"{CAND_DIR}/healthy_adult_v5_4_uppercand.json", "manifest": f"{CAND_DIR}/build_manifest.json"}
JOINT_MAP = "../human_model_v5_3/joint_map.json"     # joint frames / axes only, no limits: the v5.3 file is used as it is
STATUS = "candidate 2026-12-20 (HC_HUMAN_UPPER_CAND=1), not joint_plant_v5.4"
RECORD = "human-plant-v2 output/261220/e08_upper_plant_candidate (data/upper_decisions.json)"


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "true", "on")


# ---------------------------------------------------------------------------------------------------------------- sources
SOURCES = {
    "MCGILL1994_WATT2022_LATERAL_AXIAL": {
        "url": "https://doi.org/10.1007/s11517-022-02609-w",
        "cohort": "McGill, Seguin & Bennett 1994 (Spine 19:696), 37 (15 F / 22 M), about 21 y, passive EMG-silent whole-lumbar torso "
                  "stiffness (torque-angle derivative); read from Watt, Callaway & Williams 2022 meta-analysis (the original not read)",
        "location": "Watt 2022 Table 3 lateral bend right 0.32 / 0.75 / 2.16 N m/deg at 2 / 10 / 20 deg; Table 4 axial rotation clockwise "
                    "0.13 / 0.26 / 0.64 N m/deg at 2 / 12 / 24 deg (upper_body_refs e05 data/upper_refs.json, verified full_text). "
                    "U1: 2 deg and the outermost point fitted; 10 / 12 deg points are checks"},
    "GILL2020_HMV54_U2": {
        "url": "https://doi.org/10.1186/s12891-020-03665-9",
        "cohort": "North West Adelaide Health Study stage 2, n 2404 (M 1237, F 1167), >= 20 y, no shoulder pain; ACTIVE standing ROM, "
                  "Plurimeter-V inclinometer on the humerus",
        "location": "Table 2 abduction right: M 151.5 +- 20.1, F 149.7 +- 20.3 deg (all ages); 25-29 y M 154.1 +- 13.6 (n 170), F 157.3 "
                    "+- 15.3 (n 119). Hard limit = what people reach (mean + 2 SD) capped at the 180 deg geometric maximum; see U2"},
    "HARBO2012_HMV54_U3": {
        "url": "https://doi.org/10.1007/s00421-011-1975-3",
        "cohort": "Harbo, Brincks & Andersen 2012, 178 healthy non-athletic Danes 15-83 y; Biodex System 3 PRO, seated, strapped, "
                  "dominant arm, gravity corrected, 3 x 5 s MVC",
        "location": "Table 1 isometric shoulder abduction regression M (n 78) -30.8 - 0.24 age + 36 h + 0.49 m, F (n 69) -28.2 - 0.21 age + "
                    "35 h + 0.29 m; RSD (Table 3) 12.3 / 6.95 N m; at 63.31 kg, 1.7157 m, age 24 / 25 y (Table 5 footnote), 50 / 50 -> 50.59 N m. "
                    "Table 3 means M 61.1 +- 14.1, F 38.0 +- 8.66 N m. PDF human-plant-v2 database_paper/12_s00421-011-1975-3.pdf"},
}
TAG_U1, TAG_U2, TAG_U3 = "MCGILL1994_WATT2022_LATERAL_AXIAL", "GILL2020_HMV54_U2", "HARBO2012_HMV54_U3"

# ---------------------------------------------------------------------------------------------------------------- U1
# (total angle deg, total tangent stiffness N m/deg): low / outer point per end. Mirror ends (ASSUMPTION: one side measured).
MCGILL_LATERAL = ((2.0, 0.32), (20.0, 2.16))         # Watt 2022 Table 3 (McGill 1994 lateral bend right)
MCGILL_AXIAL = ((2.0, 0.13), (24.0, 0.64))           # Watt 2022 Table 4 (McGill 1994 axial rotation clockwise)
MCGILL_CHECK = {"x": (10.0, 0.75), "z": (12.0, 0.26)}  # middle points of the same tables (not fitted; reported)
TRUNK_AXES = {"x": ("Torso_x", "Spine_x", "Chest_x"), "z": ("Torso_z", "Spine_z", "Chest_z")}
U1_TABLE = {"x": {"upper": MCGILL_LATERAL, "lower": MCGILL_LATERAL}, "z": {"upper": MCGILL_AXIAL, "lower": MCGILL_AXIAL}}


def mcgill_anchors(dofs, table, joints, n_segments=3, low_share=0.10, iterations=50, tag=TAG_U1):
    """Generalised passive_v5_2.mcgill_trunk_anchors (same algebra; test: with the sagittal table it returns the v5.2 anchors).
    table = {"upper": ((a1, k1), (a2, k2)), "lower": ...}: total angle deg, total stiffness N m/deg; raw sign of the end."""
    out, facts = {}, {}
    for dof in dofs:
        row = joints[dof]
        fit = {}

        def opposite_k(end, th_deg):
            other = "lower" if end == "upper" else "upper"
            if other not in fit:
                return 0.0
            th_in, t_in, b = fit[other]
            x = math.radians(th_deg - th_in) * (1 if other == "upper" else -1)
            return b * t_in * math.exp(b * x)
        for _ in range(iterations):
            for end, ((a1, k1), (a2, k2)) in table.items():
                k_spring = row["stiffness_nm_per_rad"][1 if end == "upper" else 0]
                sg = 1 if end == "upper" else -1
                th1, th2 = a1 / n_segments, a2 / n_segments
                K1, K2 = (n_segments * k * 180 / math.pi for k in (k1, k2))
                kt1 = K1 - k_spring - opposite_k(end, sg * th1)
                low_rule = kt1 <= low_share * k_spring
                if low_rule:
                    kt1 = low_share * k_spring
                kt2 = K2 - k_spring - opposite_k(end, sg * th2)
                b = math.log(kt2 / kt1) / math.radians(th2 - th1)
                fit[end] = (sg * th1, kt1 / b, b)
                out[(dof, end)] = (sg * th1, kt1 / b, sg * th2, kt2 / b, tag)
                facts[(dof, end)] = dict(spring_nm_per_rad=k_spring, target_low_nm_per_rad=K1, target_high_nm_per_rad=K2,
                                         term_low_nm_per_rad=kt1, term_high_nm_per_rad=kt2, b_per_rad=b,
                                         low_point_rule=("spring alone exceeds the low point: term = 10 % of the spring there"
                                                         if low_rule else "spring + both terms match both points"))
    return out, facts


# ---------------------------------------------------------------------------------------------------------------- U2
GILL_ABDUCTION = {"all_ages": {"M": (151.5, 20.1, 1237), "F": (149.7, 20.3, 1167)},       # Table 2 right; n = cohort per sex
                  "age_25_29": {"M": (154.1, 13.6, 170), "F": (157.3, 15.3, 119)}}
GILL_FLEXION = {"all_ages": {"M": (161.5, 18.7, 1237), "F": (158.5, 19.1, 1167)}, "age_25_29": {"M": (165.2, 9.8, 170), "F": (166.0, 13.1, 119)}}
GILL_EXT_ROT = {"all_ages": {"M": (56.8, 17.6, 1237), "F": (60.9, 17.9, 1167)}, "age_25_29": {"M": (64.5, 17.7, 170), "F": (72.5, 12.5, 119)}}
Z_REACH = 2.0                          # mean + 2 SD: what nearly every person reaches (joint_val Z_MAX)
ELEVATION_MAX_DEG = 180.0              # geometric: humerus parallel to the trunk long axis overhead
SHOULDER_X_V54 = (-120.0, 45.0)        # R raw; - = abduction (L mirrored)
SHOULDER_X_CAND = (-132.0, 45.0)
THORAX_X_LOWER_V54 = -48.0             # R raw girdle elevation


def pooled_equal_sex(g):
    """Mean and SD of a 50/50 mixture of the two sexes (joint_val rules.pooled)."""
    (mm, sm, _), (mf, sf, _) = g["M"], g["F"]
    mu = 0.5 * (mm + mf)
    return mu, math.sqrt(0.5 * (sm ** 2 + sf ** 2) + (0.5 * (mm - mf)) ** 2)


def reach_target_deg(table, cap=ELEVATION_MAX_DEG):
    """min(cap, max over the age rows of the equal-sex mean + 2 SD)."""
    rows = {k: pooled_equal_sex(v) for k, v in table.items()}
    best = max(m + Z_REACH * s for m, s in rows.values())
    return (min(cap, best) if cap is not None else best), {k: dict(mean=m, sd=s, mean_plus_2sd=m + Z_REACH * s) for k, (m, s) in rows.items()}


# ---------------------------------------------------------------------------------------------------------------- U3
HARBO_ABDUCTION = {"M": (61.1, 14.1, 79), "F": (38.0, 8.66, 69)}      # Table 3 mean, SD, n (reported only)
# Table 1, isometric shoulder abduction: (n, intercept, b_age /y, b_height /m, b_mass /kg); Table 3 RSD (N m); Table 5 footnote age
HARBO_ABDUCTION_REGRESSION = {"M": dict(n=78, intercept=-30.8, age=-0.24, height=36.0, mass=0.49, rsd=12.3, age_used=24.0),
                              "F": dict(n=69, intercept=-28.2, age=-0.21, height=35.0, mass=0.29, rsd=6.95, age_used=25.0)}
STRENGTH_REFERENCE_SIZE = (63.31, 1.7157)    # profile strength_reference_size (kg, m); checked in derive_profile
ABDUCTION_CAP_V54 = 80.8 * 63.31 / 71.8      # Morin 2023 80.8 N m x body-mass ratio (v4.2 note: body_mass_proxy)


def harbo_predict(c, mass_kg, height_m):
    return c["intercept"] + c["age"] * c["age_used"] + c["height"] * height_m + c["mass"] * mass_kg


ABDUCTION_CAP_CAND = 0.5 * sum(harbo_predict(c, *STRENGTH_REFERENCE_SIZE) for c in HARBO_ABDUCTION_REGRESSION.values())     # 50.59 N m


# ---------------------------------------------------------------------------------------------------------------- profile
def derive_profile(prof: dict) -> dict:
    """joint_plant_v5.4 profile dict -> candidate profile dict (new dict). Same id (the plant is loaded by the v5.4 name)."""
    from ..human_model_v5_2 import passive_v5_2 as P52
    from ..human_model_v5_2.build_assets import rest_keeping_v51_torque_deg
    prof = json.loads(json.dumps(prof))
    J = prof["joints"]
    prof["description"] = (f"CANDIDATE upper body U1-U3 ({STATUS}; {RECORD}). " + prof["description"])
    if tuple(prof["strength_reference_size"]) != STRENGTH_REFERENCE_SIZE:
        raise RuntimeError("strength_reference_size differs from the one U3 was read at")
    # U2
    for s, k in (("R", 0), ("L", 1)):
        row = J[f"{s}_Shoulder_x"]
        old = SHOULDER_X_V54 if s == "R" else (-SHOULDER_X_V54[1], -SHOULDER_X_V54[0])
        new = SHOULDER_X_CAND if s == "R" else (-SHOULDER_X_CAND[1], -SHOULDER_X_CAND[0])
        if tuple(row["rom_deg"]) != old:
            raise RuntimeError(f"{s}_Shoulder_x rom {row['rom_deg']} is not the v5.4 {old}")
        row["rom_deg"] = list(new)
        row["evidence"]["rom"] = TAG_U2
        # U3: abduction = toward the abduction end (R negative -> active_nm[0]; L positive -> active_nm[1])
        if abs(row["active_nm"][k] - ABDUCTION_CAP_V54) > 1e-9:
            raise RuntimeError(f"{s}_Shoulder_x abduction cap {row['active_nm'][k]} is not the v5.4 Morin value")
        row["active_nm"][k] = ABDUCTION_CAP_CAND
        row["evidence"]["active"] = TAG_U3       # abduction only; the adduction cap stays the Danneskiold-Samsoe 2009 PROXY (note)
        row["note"] += (f"; upper candidate 2026-12-20: ROM {list(old)} -> {list(new)} (U2 Gill 2020), abduction cap "
                        f"{ABDUCTION_CAP_V54:.4f} -> {ABDUCTION_CAP_CAND:.4f} N m (U3 Harbo 2012 regression at the reference size); adduction 65.8 N m unchanged, still a "
                        "PROXY (Danneskiold-Samsoe 2009), evidence key names the abduction source")
    # U1: rest of the x / z springs by the v5.2 K6 rule (elastic torque at q = 0 kept at the v5.1 value 0)
    net = k6_net_at_zero(passive_terms_from(P52.passive_exponentials(), prof))
    for axis, dofs in TRUNK_AXES.items():
        for d in dofs:
            row = J[d]
            old = row["rest_deg"]
            row["rest_deg"] = rest_keeping_v51_torque_deg(dict(row, rest_deg=0.0), net.get(d, 0.0))
            row["evidence"]["stiffness"] = TAG_U1
            row["note"] += f"; upper candidate 2026-12-20 U1: McGill end terms replace the K6 end stop, rest {old:g} -> {row['rest_deg']:g} deg"
    for k, v in SOURCES.items():
        prof["sources"][k] = v
    prof["upper_candidate_261220"] = decisions_block(prof)
    return prof


# ---------------------------------------------------------------------------------------------------------------- passive terms
def _base_rows():
    """Rows of the v5.1 profile (what passive_v5_2.K6 anchors are computed from)."""
    from ..human_model_v5_2 import passive_v5_2 as P52
    return P52._v51_profile_joints()


def candidate_anchors(prof_joints=None):
    """{(dof, end): anchors} of the replaced terms: U1 trunk x / z (McGill) and U2 Shoulder_x end stops (v5.2 K6 (b) rule on the
    candidate row)."""
    from ..human_model_v5_2 import passive_v5_2 as P52
    base = _base_rows()
    out, facts = {}, {}
    for axis, dofs in TRUNK_AXES.items():
        a, f = mcgill_anchors(dofs, U1_TABLE[axis], base)
        out.update(a); facts.update(f)
    rows = dict(base)
    r = dict(rows["R_Shoulder_x"]); r["rom_deg"] = list(SHOULDER_X_CAND)
    r["active_nm"] = [ABDUCTION_CAP_CAND, r["active_nm"][1]]
    if prof_joints is not None:                          # the candidate profile row must equal this
        if list(prof_joints["R_Shoulder_x"]["rom_deg"]) != r["rom_deg"] or list(prof_joints["R_Shoulder_x"]["active_nm"]) != r["active_nm"]:
            raise RuntimeError("candidate profile R_Shoulder_x differs from the U2 / U3 values")
    rows["R_Shoulder_x"] = r
    saved = P52.ASSUMPTION_STOP_DOFS
    try:
        P52.ASSUMPTION_STOP_DOFS = ("Shoulder_x",)
        a, notes = P52.assumption_stop_anchors(rows)
    finally:
        P52.ASSUMPTION_STOP_DOFS = saved
    out.update(a)
    return out, facts


def passive_terms_from(base_terms, prof=None):
    """Replace, in a v5.4 passive term list, the K6 terms of the candidate DOFs by the candidate terms (same names, same order)."""
    from ..human_model_v5_2 import passive_v5_2 as P52
    anchors, _ = candidate_anchors(prof["joints"] if prof is not None else None)
    new = {}
    for (dof, end) in anchors:
        sides = [""] if dof.split("_")[0] in P52._CENTRAL else ["L", "R"]
        for s in sides:
            t = P52.k6_term(s, dof, end, anchors)
            new[t["name"]] = t
    out, seen = [], set()
    for t in base_terms:
        if t["name"] in new:
            out.append(new[t["name"]]); seen.add(t["name"])
        else:
            out.append(t)
    if seen != set(new):
        raise RuntimeError(f"candidate terms without a v5.4 term to replace: {sorted(set(new) - seen)}")
    return out


def k6_net_at_zero(terms):
    """{DOF: sum of the single-DOF term torques at q = 0} (the K6 rest rule reads the trunk x / z entries)."""
    out = {}
    for t in terms:
        if len(t["coeff_per_rad"]) != 1:
            continue
        (dof, a), = t["coeff_per_rad"].items()
        z = min(t["offset"], t.get("exp_argument_max", math.inf))
        out[dof] = out.get(dof, 0.0) - t["energy_scale_j"] * math.exp(z) * a
    return out


def passive_exponentials(base_terms):
    return passive_terms_from(base_terms)


# ---------------------------------------------------------------------------------------------------------------- MJCF
def derive_mjcf(text: str) -> str:
    import re
    lo, hi = SHOULDER_X_V54; nlo, nhi = SHOULDER_X_CAND
    for side, (a, b), (c, d) in (("R", (lo, hi), (nlo, nhi)), ("L", (-hi, -lo), (-nhi, -nlo))):
        text, n = re.subn(rf'(<joint name="{side}_Shoulder_x" [^>]*range="){a:g} {b:g}"', rf'\g<1>{c:g} {d:g}"', text)
        if n != 1:
            raise RuntimeError(f"{side}_Shoulder_x range: {n} matches")
    return text.replace('<mujoco model="human_model_v5_3_candidate"', '<mujoco model="human_model_v5_4_uppercand"')


def derive_usd(text: str) -> str:
    """v5.3 USDA text -> candidate text: only physics:lowerLimit of R_Shoulder_x and physics:upperLimit of L_Shoulder_x."""
    import re
    lo, hi = SHOULDER_X_V54; nlo, nhi = SHOULDER_X_CAND
    for side, key, old, new in (("R", "lowerLimit", lo, nlo), ("L", "upperLimit", -lo, -nlo)):
        pat = rf'(def PhysicsRevoluteJoint "{side}_Shoulder_x" \([^{{}}]*\{{[^{{}}]*float physics:{key} = ){old:g}\n'
        text, n = re.subn(pat, rf'\g<1>{new:g}\n', text)
        if n != 1:
            raise RuntimeError(f"{side}_Shoulder_x {key}: {n} matches")
    return text


def usd_matches_builder(mjcf_path, usd_text) -> bool:
    """True if the v5.0 USD writer (build_assets.build_usd, needs pxr) on the candidate MJCF gives exactly usd_text."""
    import tempfile
    from ..human_model_v5_0 import build_assets as B50
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.usda"
        B50.build_usd(B50.model_facts(Path(mjcf_path)), p)
        return p.read_text() == usd_text


def elevation_reach_deg(mjcf_path, setting):
    """Angle (deg) between the right humerus (shoulder -> elbow joint anchors) and the chest's downward vertical, pelvis welded
    upright, every other hinge at 0."""
    import re
    import mujoco
    import numpy as np
    x = re.sub(r'<joint type="free" name="Pelvis"[^>]*/>', "", Path(mjcf_path).read_text())
    x = re.sub(r"<keyframe>.*?</keyframe>", "", x, flags=re.S)
    m = mujoco.MjModel.from_xml_string(x); d = mujoco.MjData(m); d.qpos[:] = 0
    for k, v in setting.items():
        d.qpos[m.jnt_qposadr[m.joint(k).id]] = math.radians(v)
    mujoco.mj_forward(m, d)
    hum = d.xanchor[m.joint("R_Elbow_y").id] - d.xanchor[m.joint("R_Shoulder_y").id]
    hl = d.xmat[m.body("Chest").id].reshape(3, 3).T @ (hum / np.linalg.norm(hum))
    return float(np.degrees(np.arccos(np.clip(-hl[2], -1, 1))))


def external_rotation_reach_deg(mjcf_path, setting):
    """Elbow flexed 90 deg, arm hanging: angle (deg) of the right forearm from straight ahead toward lateral (- chest y)."""
    import re
    import mujoco
    import numpy as np
    x = re.sub(r'<joint type="free" name="Pelvis"[^>]*/>', "", Path(mjcf_path).read_text())
    x = re.sub(r"<keyframe>.*?</keyframe>", "", x, flags=re.S)
    m = mujoco.MjModel.from_xml_string(x); d = mujoco.MjData(m); d.qpos[:] = 0
    for k, v in dict(setting, R_Elbow_y=-90.0).items():
        d.qpos[m.jnt_qposadr[m.joint(k).id]] = math.radians(v)
    mujoco.mj_forward(m, d)
    fa = d.xmat[m.body("Chest").id].reshape(3, 3).T @ (d.xanchor[m.joint("R_Wrist_z").id] - d.xanchor[m.joint("R_Elbow_y").id])
    return float(np.degrees(np.arctan2(-fa[1], fa[0])))


def reach_facts(mjcf_path, prof_joints):
    J = prof_joints
    abd = elevation_reach_deg(mjcf_path, {"R_Thorax_x": J["R_Thorax_x"]["rom_deg"][0], "R_Shoulder_x": J["R_Shoulder_x"]["rom_deg"][0]})
    # flexion: girdle at its flexion limit, shoulder as far as needed to reach 180 deg (or its limit); past 180 the elevation angle
    # falls again (360 - sum), so the summed angle is reported as well
    ty = J["R_Thorax_y"]["rom_deg"][0]
    flex = elevation_reach_deg(mjcf_path, {"R_Thorax_y": ty, "R_Shoulder_y": max(J["R_Shoulder_y"]["rom_deg"][0], -(ELEVATION_MAX_DEG + ty))})
    flex_sum = -ty - J["R_Shoulder_y"]["rom_deg"][0]
    er = external_rotation_reach_deg(mjcf_path, {"R_Thorax_z": J["R_Thorax_z"]["rom_deg"][0], "R_Shoulder_z": J["R_Shoulder_z"]["rom_deg"][0]})
    return dict(abduction_reach_deg=abd, flexion_reach_deg=flex, flexion_sum_deg=flex_sum, external_rotation_reach_deg=er)


# ---------------------------------------------------------------------------------------------------------------- record
def decisions_block(prof):
    t_abd, abd_rows = reach_target_deg(GILL_ABDUCTION)
    t_flex, flex_rows = reach_target_deg(GILL_FLEXION)
    t_er, er_rows = reach_target_deg(GILL_EXT_ROT, cap=None)
    return {
        "status": STATUS, "switch": f"{ENV}=1 (read at import of human_model_v5_4.model_config)", "record": RECORD,
        "U1_trunk_lateral_axial": {"table_n_m_per_deg": {"lateral_bend_x": MCGILL_LATERAL, "axial_rotation_z": MCGILL_AXIAL},
                                   "checks_not_fitted": MCGILL_CHECK, "segments": 3, "evidence": TAG_U1,
                                   "replaces": "ASSUMPTION_HMV52_END_STOP on Torso / Spine / Chest x and z"},
        "U2_shoulder_abduction_limit": {"R_Shoulder_x_rom_deg": [list(SHOULDER_X_V54), list(SHOULDER_X_CAND)],
                                        "target_deg": t_abd, "gill_rows": abd_rows, "cap_deg": ELEVATION_MAX_DEG,
                                        "flexion_target_deg": t_flex, "flexion_rows": flex_rows,
                                        "external_rotation_target_deg": t_er, "external_rotation_rows": er_rows, "evidence": TAG_U2},
        "U3_shoulder_abduction_cap": {"R_Shoulder_x_active_nm0": [ABDUCTION_CAP_V54, ABDUCTION_CAP_CAND], "harbo": HARBO_ABDUCTION,
                                      "regression": HARBO_ABDUCTION_REGRESSION, "reference_size_kg_m": STRENGTH_REFERENCE_SIZE,
                                      "per_sex_prediction_nm": {s: harbo_predict(c, *STRENGTH_REFERENCE_SIZE) for s, c in HARBO_ABDUCTION_REGRESSION.items()},
                                      "scaling": "Harbo 2012 Table 1 regression at the profile reference size and the youngest-group mean age, "
                                                 "sexes 50 / 50 (joint_val_v3 size rule for Harbo)",
                                      "evidence": TAG_U3},
    }


# ---------------------------------------------------------------------------------------------------------------- build
PINNED = {"mjcf_v53": ("../human_model_v5_3/assets/human_model_v5_3.xml", "2f2afe04619d7d0afcd8687595bd9b2c88862161556904c679c2bddb84af34ab"),
          "usd_v53": ("../human_model_v5_3/assets/human_model_v5_3.usda", "358075bfaa2dd63e9dc97b539fc90383436c7104677329b4e52cdcf441e86228"),
          "joint_map_v53": (JOINT_MAP, "2ee0a6f0bc3ab2b5cf9d6b4e94e81a7dc11241af8b1f5a441744b4d6dfe6387d"),
          "profile_v54": ("profiles/healthy_adult_v5_4.json", "8ccd78249deb5729707b70f71a085d44ffc1c22248b8b657a9041ff157f77bf6")}
TRAINING_SUBSTEP_S = 1.0 / 240.0
STABILITY_K = 2.0          # explicit spring: k dt^2 / I <= 2 (= series_elastic.check_explicit_stability k <= 0.5 I (2 fps)^2)
STABILITY_B = 0.5          # explicit damping: b dt / I < 0.5 (v5.2 K4, v5.4 K10)
STABILITY_DOFS = ("Torso_x", "Spine_x", "Chest_x", "Torso_z", "Spine_z", "Chest_z", "R_Shoulder_x", "L_Shoulder_x")


def _tangent_max(terms, joints, dof):
    """Largest tangent stiffness (N m/rad) of spring + exponential terms of one DOF over its range (0.01 deg grid)."""
    import numpy as np
    lo, hi = joints[dof]["rom_deg"]
    q = np.radians(np.linspace(lo, hi, int(round((hi - lo) / 0.01)) + 1))
    k = np.where(q > math.radians(joints[dof]["rest_deg"]), joints[dof]["stiffness_nm_per_rad"][1], joints[dof]["stiffness_nm_per_rad"][0]).astype(float)
    for t in terms:
        if set(t["coeff_per_rad"]) != {dof}:
            continue
        a = t["coeff_per_rad"][dof]; z = a * q + t["offset"]; zmax = t.get("exp_argument_max", math.inf)
        k = k + np.where(z < zmax, t["energy_scale_j"] * a * a * np.exp(np.minimum(z, zmax)), 0.0)
    return float(k.max())


def stability_block(mjcf_path, prof, terms):
    """k_max dt^2 / I_eff and b dt / I_eff for the changed DOFs; I_eff = MuJoCo mj_fullM diagonal at the stand keyframe (armature
    included), as v5.4 K10 / v5.2 K4. Also the lower bound I = armature alone (series_elastic.check_explicit_stability)."""
    import mujoco
    import numpy as np
    mj = mujoco.MjModel.from_xml_path(str(mjcf_path)); d = mujoco.MjData(mj)
    mujoco.mj_resetDataKeyframe(mj, d, mj.key("stand").id); mujoco.mj_forward(mj, d)
    M = np.zeros((mj.nv, mj.nv))
    try:
        mujoco.mj_fullM(mj, d, M)              # mujoco API of teacher_venv
    except TypeError:
        mujoco.mj_fullM(mj, M, d.qM)           # older API (smpl2hm_venv)
    dt = TRAINING_SUBSTEP_S; rows = {}
    for n in STABILITY_DOFS:
        i = mj.jnt_dofadr[mj.joint(n).id]; I = float(M[i, i]); arm = float(mj.dof_armature[i])
        k = _tangent_max(terms, prof["joints"], n); b = float(prof["joints"][n]["damping_nms_per_rad"])
        rows[n] = dict(I_eff_kgm2=I, armature_kgm2=arm, k_max_nm_per_rad=k, damping_nms_per_rad=b,
                       k_dt2_over_I_eff=k * dt * dt / I, b_dt_over_I_eff=b * dt / I, k_dt2_over_armature=k * dt * dt / arm, b_dt_over_armature=b * dt / arm)
    # gate: the changed stiffness against the armature alone (lower bound of I) and the damping (unchanged by the candidate)
    # against I_eff, as v5.2 K4 / v5.4 K10 (the trunk damping 2.48-3.14 N m s/rad of v5.0 exceeds 0.5 on the armature alone)
    if any(r["k_dt2_over_armature"] > STABILITY_K or r["b_dt_over_I_eff"] >= STABILITY_B for r in rows.values()):
        raise RuntimeError(f"upper candidate explicit passive terms unstable at {dt} s: {rows}")
    return dict(dt_s=dt, k_limit=STABILITY_K, b_limit=STABILITY_B, per_dof=rows,
                worst_k_dt2_over_armature=max(r["k_dt2_over_armature"] for r in rows.values()),
                worst_k_dt2_over_I_eff=max(r["k_dt2_over_I_eff"] for r in rows.values()),
                worst_b_dt_over_I_eff=max(r["b_dt_over_I_eff"] for r in rows.values()),
                method="k_max = largest tangent of spring + exponential terms over the ROM (0.01 deg grid); I_eff = mj_fullM diagonal at "
                       "the stand keyframe; gate: k dt^2 / armature <= 2 (armature = lower bound of I) and b dt / I_eff < 0.5 (damping "
                       "unchanged by the candidate)")


def build(base_dir: Path, out_dir: Path) -> dict:
    """Write the candidate MJCF / USD / profile / manifest under out_dir / CAND_DIR from the pinned v5.3 MJCF / USD and v5.4 profile
    in base_dir (the human_model_v5_4 folder). Needs mujoco only: the USD is the v5.3 text with the two Shoulder_x limits changed
    (derive_usd); usd_matches_builder() checks it against the v5.0 USD writer (pxr) on the candidate MJCF."""
    import numpy as np
    from ..human_model_v5_0 import build_assets as B50
    from ..human_model_v5_2 import passive_v5_2 as P52
    for k, (p, s) in PINNED.items():
        if B50.sha(base_dir / p) != s:
            raise RuntimeError(f"{p} is not the reviewed joint_plant_v5.4 file")
    out = {k: out_dir / v for k, v in NAMES.items()}
    for p in out.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    out["mjcf"].write_text(derive_mjcf((base_dir / PINNED["mjcf_v53"][0]).read_text()))
    prof = derive_profile(json.loads((base_dir / PINNED["profile_v54"][0]).read_text()))
    terms = passive_terms_from(P52.passive_exponentials(), prof)
    reach = reach_facts(out["mjcf"], prof["joints"])
    if reach["abduction_reach_deg"] < ELEVATION_MAX_DEG - 1e-6:
        raise RuntimeError(f"U2: abduction reach {reach['abduction_reach_deg']} < {ELEVATION_MAX_DEG}")
    prof["upper_candidate_261220"]["U2_shoulder_abduction_limit"]["reach_after_deg"] = reach
    prof["upper_candidate_261220"]["U2_shoulder_abduction_limit"]["reach_before_deg"] = reach_facts(base_dir / PINNED["mjcf_v53"][0],
                                                                                                     json.loads((base_dir / PINNED["profile_v54"][0]).read_text())["joints"])
    prof["upper_candidate_261220"]["stability"] = stability_block(out["mjcf"], prof, terms)
    out["profile"].write_text(json.dumps(prof, indent=1) + "\n")
    facts = B50.model_facts(out["mjcf"])
    for bd in facts["bodies"]:
        for j in bd["joints"]:
            if not np.allclose(prof["joints"][j["name"]]["rom_deg"], j["range_deg"], atol=1e-9):
                raise RuntimeError(f"profile / MJCF limit mismatch: {j['name']}")
    out["usd"].write_text(derive_usd((base_dir / PINNED["usd_v53"][0]).read_text()))
    man = dict(model_id="human_model_v5.4 + upper candidate 2026-12-20", status=STATUS, record=RECORD,
               total_mass_kg=sum(b["mass"] for b in facts["bodies"]),
               changes=dict(U1_trunk_terms=sorted(t["name"] for t in terms if t.get("source") == TAG_U1),
                            U2_R_Shoulder_x_rom_deg=[list(SHOULDER_X_V54), list(SHOULDER_X_CAND)],
                            U3_abduction_cap_nm=[ABDUCTION_CAP_V54, ABDUCTION_CAP_CAND]),
               inputs={k: dict(path=p, sha256=B50.sha(base_dir / p)) for k, (p, _) in PINNED.items()},
               outputs={k: dict(path=NAMES[k], sha256=B50.sha(out[k])) for k in ("mjcf", "usd", "profile")})
    out["manifest"].write_text(json.dumps(man, indent=1) + "\n")
    return man


def verify_manifest(base_dir: Path = HERE) -> dict:
    """Run-time check (no pxr / mujoco): every candidate file and its inputs are the ones the builder saw or wrote."""
    from ..human_model_v5_0 import build_assets as B50
    man = json.loads((base_dir / NAMES["manifest"]).read_text())
    for row in list(man["inputs"].values()) + list(man["outputs"].values()):
        if B50.sha(base_dir / row["path"]) != row["sha256"]:
            raise ValueError(f"upper candidate file differs from {NAMES['manifest']}: {row['path']} (rerun build_assets with {ENV}=1)")
    return man
