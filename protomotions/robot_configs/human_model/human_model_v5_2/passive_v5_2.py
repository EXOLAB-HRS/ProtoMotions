"""human_model_v5.2 CANDIDATE (2026-12-16, name requested by the user) passive terms, layered on human_model_v5.1.

Starts from human_model_v5.1 (passive_v5_1.py, imported unchanged). Each change has its own switch; with every switch False the
parameters equal v5.1 (tests/common/test_human_model_v52.py). Record: human-controller output/261216/e03_hm52_plant_update
(data/v52_decisions.json = decisions and reasons, data/k1_refit.json = K1 fit). Changes in this file:

K1  plantarflexor + gastrocnemius refit: PF energy, GAS energy and both GAS exponents (v5.1 fixed them at the v3.3 values
    -4.5 / -4.7 per rad) refitted on the Silder 2007 knee + ankle curves (e03 scripts/k1_refit_gas.py). Why: v5.1 ankle RMSE
    1.234 N m > 1.00 (joint_val M1); refit 0.590 N m, knee 1.547 N m (<= 1.83), swing knee stiffness 2.5 / 2.1 N m/rad at
    knee 30 / 60 deg (human 0.5-3.5). Raw DOFs; both sides the same coefficients (as v5.1). Heel walking is a one-subject
    task: reported, not fitted.
K2  J2 end-range cap: every v5.1 J2 term (passive_v5_1.end_range_term) gets exp_argument_max = its exponent at the outer
    (msk_v1.0) anchor, so |tau| stays at the outer-anchor torque beyond it (e.g. hip adduction 11.36 N m at 25 deg and up to
    the 30 deg hard limit). Same mechanism as v5.1 J3 (hamstring edge). Why: the v5.1 restoring torque at the hard limit was
    2-3x msk (hip adduction 25.9, abduction 21.6 N m) from exponential extrapolation past the last msk point.
K6  end-range passive terms for joints without any (coordinator values 2026-12-16; table e03 data/k6_anchors.csv):
    (a) trunk sagittal Torso_y / Spine_y / Chest_y (raw + = flexion: axis +y, forward +x): one exponential per segment and
        direction ON TOP of the linear spring (31.1 N m/rad), fitted so spring + term tangent stiffness matches McGill
        whole-lumbar stiffness (via Watt 2022 meta-analysis, n 37): flexion 0.29 / 1.34 N m/deg at 2 / 16 deg, extension
        0.17 / 0.86 N m/deg at 2 / 22 deg total. ASSUMPTION: the 3 segments share the angle equally (segment angle = total / 3)
        and act in series (segment stiffness = 3 x total). Extension: the spring alone (31.1) already exceeds the low point
        (29.2 N m/rad), so the term is anchored at 10 % of the spring at the low point and matches the high point. The
        opposite-direction term's small tangent is included in the match (mcgill_trunk_anchors). Angles from
        the anatomical zero (raw 0), not from the spring rest (-3.45 deg). Exponent capped at the outer McGill point (K2).
    (b) ASSUMPTION_HMV52_END_STOP (no human number): trunk lateral / axial (x / z), Neck and Head (all axes), Shoulder y / x / z,
        Elbow_y: per end inner = (0.85 x limit, 0.1 N m), outer = (limit, 0.10 x the active cap resisting that end:
        upper end -> active_nm[0], lower end -> active_nm[1]); inner moved to (walking extreme + 5 deg) when 0.85 x limit lies
        inside the walking range (shoulder flexion / extension +- 30 deg, elbow flexion 15-45 deg). Axes locked within +- 1 deg
        (Elbow_x / z, Hand_*) are skipped; Thorax and Wrist are not in the list. MTP unchanged (Toe 2025 spring).
Profile / MJCF changes (K3 hip abduction cap, K4 viscous damping, K5 ankle dorsiflexion / knee hyperextension limits) are in
build_assets.py. Not changed in v5.2: PD target table (a referent command, kept beyond ROM), activation dynamics (training uses
the PhysX implicit drive, which the explicit-path activation filter cannot act on), foot contact (the CoP lag is the policy's low
early-stance ankle moment, a teacher reward item).
"""
import math
from copy import deepcopy

from ..human_model_v5_1 import passive_v5_1 as P51

K1_PF_GAS_REFIT = True
K2_J2_CAP = True
K6_END_RANGE = True

# ---- K1: e03 data/k1_refit.json v52_fit.x = [PF energy J, GAS energy J, GAS knee coeff /rad, GAS ankle coeff /rad]
PF_ENERGY_J_V52 = 0.23634758407524126                 # v5.1 0.29079862124921907
GAS_ENERGY_J_V52 = 0.9206152727702591                 # v5.1 0.8690437668049965
GAS_COEFF_V52 = {"Knee_y": -3.1360850649660286,       # v5.1 -4.5
                 "Ankle_y": -5.098203525406778}       # v5.1 -4.7 (raw Ankle_y, + = plantarflexion)

# ---- K6: (DOF without side, end) -> (inner deg, inner N m, outer deg, outer N m, source). Angles are RAW DOF degrees of the
# right-side DOF (central DOFs: the DOF itself); "upper" = positive raw end, "lower" = negative raw end. Left-side x / z axes
# are mirrored (L raw = -R raw: profile ROM of L_*_x / L_*_z = mirrored R ROM), y axes are not.
K6_MIRRORED_AXES = ("x", "z")
_CENTRAL = ("Torso", "Spine", "Chest", "Neck", "Head")
TRUNK_SAGITTAL = ("Torso_y", "Spine_y", "Chest_y")
N_TRUNK_SEGMENTS = 3
# McGill via Watt 2022: (total angle deg, total tangent stiffness N m/deg) low / high point per direction; raw sign of the end
MCGILL_LUMBAR = {"upper": ((2.0, 0.29), (16.0, 1.34)),     # flexion = + raw
                 "lower": ((2.0, 0.17), (22.0, 0.86))}     # extension = - raw
LOW_POINT_TERM_SHARE = 0.10                                 # term / spring tangent stiffness at the low point when the spring
                                                            # alone already exceeds the low-point target
ASSUMPTION_STOP_DOFS = ("Torso_x", "Torso_z", "Spine_x", "Spine_z", "Chest_x", "Chest_z", "Neck_y", "Neck_x", "Neck_z",
                        "Head_y", "Head_x", "Head_z", "Shoulder_y", "Shoulder_x", "Shoulder_z", "Elbow_y")
STOP_INNER_FRACTION, STOP_INNER_NM, STOP_OUTER_CAP_SHARE, LOCKED_DEG = 0.85, 0.1, 0.10, 1.0
WALKING_RANGE_DEG = {"Shoulder_y": (-30.0, 30.0),          # raw R; shoulder flexion = -Shoulder_y, arm swing ~+-30 deg
                     "Elbow_y": (-45.0, -15.0)}            # raw R; elbow flexion = -Elbow_y, 15-45 deg in walking
WALKING_MARGIN_DEG = 5.0


def _v51_profile_joints():
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "human_model_v5_1/profiles/healthy_adult_v5_1.json"
    return json.loads(p.read_text())["joints"]      # ROM / active caps of the K6 DOFs are the same in v5.2 (K3 / K5 elsewhere)


def mcgill_trunk_anchors(joints=None, iterations=50):
    """{(dof, end): anchors} for the trunk sagittal segments, plus fit facts {(dof, end): dict} for the record.

    The targets are met by spring + this term + the small tangent of the opposite-direction term at the same angle (fixed-point
    iteration over the two directions; converges in a few steps because the opposite term is < 4 % of the target there)."""
    joints = joints or _v51_profile_joints()
    out, facts = {}, {}
    for dof in TRUNK_SAGITTAL:
        row = joints[dof]
        fit = {}                                        # end -> (th_in deg signed, t_in, b)

        def opposite_k(end, th_deg):
            other = "lower" if end == "upper" else "upper"
            if other not in fit:
                return 0.0
            th_in, t_in, b = fit[other]
            x = math.radians(th_deg - th_in) * (1 if other == "upper" else -1)
            return b * t_in * math.exp(b * x)
        for _ in range(iterations):
            for end, ((a1, k1), (a2, k2)) in MCGILL_LUMBAR.items():
                k_spring = row["stiffness_nm_per_rad"][1 if end == "upper" else 0]
                sg = 1 if end == "upper" else -1
                th1, th2 = a1 / N_TRUNK_SEGMENTS, a2 / N_TRUNK_SEGMENTS                          # segment deg
                K1, K2 = (N_TRUNK_SEGMENTS * k * 180 / math.pi for k in (k1, k2))               # segment N m/rad
                kt1 = K1 - k_spring - opposite_k(end, sg * th1)
                low_rule = kt1 <= LOW_POINT_TERM_SHARE * k_spring
                if low_rule:
                    kt1 = LOW_POINT_TERM_SHARE * k_spring
                kt2 = K2 - k_spring - opposite_k(end, sg * th2)
                b = math.log(kt2 / kt1) / math.radians(th2 - th1)
                fit[end] = (sg * th1, kt1 / b, b)
                out[(dof, end)] = (sg * th1, kt1 / b, sg * th2, kt2 / b, "MCGILL_WATT2022_LUMBAR")
                facts[(dof, end)] = dict(spring_nm_per_rad=k_spring, target_low_nm_per_rad=K1, target_high_nm_per_rad=K2,
                                         term_low_nm_per_rad=kt1, term_high_nm_per_rad=kt2, b_per_rad=b,
                                         low_point_rule=("spring alone exceeds the low point: term = 10 % of the spring there"
                                                         if low_rule else "spring + both terms match both points"))
    return out, facts


def assumption_stop_anchors(joints=None):
    """{(dof, end): anchors} for the ASSUMPTION end stops, plus notes {(dof, end): str} (walking-range moves)."""
    joints = joints or _v51_profile_joints()
    out, notes = {}, {}
    for dof in ASSUMPTION_STOP_DOFS:
        row = joints[dof] if dof in joints else joints[f"R_{dof}"]
        lo, hi = row["rom_deg"]
        for end, lim, cap in (("upper", hi, row["active_nm"][0]), ("lower", lo, row["active_nm"][1])):
            if abs(lim) <= LOCKED_DEG:
                continue
            inner = STOP_INNER_FRACTION * lim
            note = ""
            if dof in WALKING_RANGE_DEG:
                w_lo, w_hi = WALKING_RANGE_DEG[dof]
                if w_lo <= inner <= w_hi:
                    moved = w_hi + WALKING_MARGIN_DEG if end == "upper" else w_lo - WALKING_MARGIN_DEG
                    note = f"0.85 x limit {inner:.2f} deg inside walking range {w_lo:g}..{w_hi:g}; moved to {moved:g}"
                    inner = moved
                    if not abs(inner) < abs(lim):
                        raise ValueError(f"{dof} {end}: moved inner {inner} is not inside the limit {lim}")
            out[(dof, end)] = (inner, STOP_INNER_NM, lim, STOP_OUTER_CAP_SHARE * cap, "ASSUMPTION_HMV52_END_STOP")
            notes[(dof, end)] = note
    return out, notes


K6_ANCHORS = {**mcgill_trunk_anchors()[0], **assumption_stop_anchors()[0]}


def _cap_at_outer(term, raw_outer_rad, t_out):
    """exp_argument_max = exponent at the outer anchor (= ln t_out because energy_scale |coeff| = 1)."""
    (dof, a), = term["coeff_per_rad"].items()
    z = a * raw_outer_rad + term["offset"]
    if abs(z - math.log(t_out)) > 1e-9:
        raise RuntimeError(f"{term['name']}: exponent at the outer anchor {z} != ln {t_out}")
    term["exp_argument_max"] = z
    return term


def j2_caps():
    """{term name: exp_argument_max} for the v5.1 J2 terms (both sides)."""
    out = {}
    for s in "LR":
        for (coord, end), (_, _, th_out, t_out) in P51.J2_ANCHORS.items():
            t = P51.end_range_term(s, coord, end)
            sign = P51._SIGN[(s, P51._DOF[coord])]
            out[t["name"]] = _cap_at_outer(t, sign * math.radians(th_out), t_out)["exp_argument_max"]
    return out


def k6_term(side, dof, end, anchors=None):
    """End stop on one DOF in the J2 form; side "L" / "R" or "" for central DOFs."""
    th_in, t_in, th_out, t_out, *src = (K6_ANCHORS if anchors is None else anchors)[(dof, end)]
    if not (0 < t_in < t_out) or not ((th_out > th_in) if end == "upper" else (th_out < th_in)):
        raise ValueError(f"K6 anchors {(dof, end)}: need 0 < t_in < t_out and the outer angle past the inner one")
    b = math.log(t_out / t_in) / abs(math.radians(th_out - th_in))
    s = -1 if (side == "L" and dof.split("_")[-1] in K6_MIRRORED_AXES) else 1      # theta (R frame) = s q
    if end == "upper":
        coeff, offset = b * s, math.log(t_in) - b * math.radians(th_in)
    else:
        coeff, offset = -b * s, math.log(t_in) + b * math.radians(th_in)
    full = f"{side}_{dof}" if side else dof
    term = {"name": f"{full}_{end}_end", "coeff_per_rad": {full: coeff}, "offset": offset, "energy_scale_j": 1.0 / b,
            "source": src[0] if src else "HMV52_K6_END_RANGE"}
    if K2_J2_CAP:
        _cap_at_outer(term, s * math.radians(th_out), t_out)
    return term


def k6_terms(anchors=None):
    anchors = K6_ANCHORS if anchors is None else anchors
    out = []
    for (dof, end) in anchors:
        sides = [""] if dof.split("_")[0] in _CENTRAL else ["L", "R"]
        out += [k6_term(s, dof, end, anchors) for s in sides]
    return out


def passive_exponentials():
    terms = P51.passive_exponentials()
    caps = j2_caps() if K2_J2_CAP else {}
    for t in terms:
        side = t["name"][0]
        if K1_PF_GAS_REFIT and t["name"].endswith("_plantarflexor"):
            t["energy_scale_j"] = PF_ENERGY_J_V52
            t["source"] = "SILDER2007_HMV52_K1_REFIT"
        if K1_PF_GAS_REFIT and t["name"].endswith("_gastrocnemius"):
            t["energy_scale_j"] = GAS_ENERGY_J_V52
            t["coeff_per_rad"] = {f"{side}_{k}": v for k, v in GAS_COEFF_V52.items()}
            t["source"] = "SILDER2007_HMV52_K1_GAS"
        if t["name"] in caps:
            t["exp_argument_max"] = caps[t["name"]]
    if K6_END_RANGE:
        terms += k6_terms()
    return terms


def limit_damping():
    """v5.1 = v5.0 knee limit damping (faded in from 3 to 7 deg hyperextension): inside the K5 10 deg limit, unchanged."""
    return P51.limit_damping()


def knee_plantarflexion_coupling():
    return P51.knee_plantarflexion_coupling()


ACTIVE_STRENGTH_SCALE = deepcopy(P51.ACTIVE_STRENGTH_SCALE)
