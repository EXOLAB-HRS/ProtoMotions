"""human_model_v5.1 CANDIDATE (2026-12-12, joint-level fixes only; name pending user approval) passive / strength terms.

Starts from human_model_v5.0 (passive_v5_0.py, imported unchanged) and adds the joint-level fixes of the 261210 plant review
(human-controller output/261210/e01_hm50_plant_review, part C). Each change has its own switch below; with every switch False
the parameters equal v5.0 (checked in tests/common/test_human_model_v51.py). Record and numbers:
human-controller output/261212/e01_hm51_joint_update (README CHANGELOG, scripts/j_fit_inputs.py, data/j2_anchors.csv).

Angles: v5.0 raw DOFs at the D2 anatomical zero (= OpenSim zero). raw = SIGN x OpenSim (dof_map_v50.csv): hip flexion,
adduction, rotation, ankle dorsiflexion and subtalar inversion are mirrored per side as listed in _SIGN.

J1  gastrocnemius passive term E exp(-4.5 knee - 4.7 ankle_raw) (v3.3 exponents) with the plantarflexor amplitude refitted
    together (non-negative least squares on the 8 Silder 2007 ankle + knee curves; 261210 dyno/scripts/d3_gas_term_candidate.py,
    rerun 261212: PF 0.3129 -> 0.2908 J, GAS 0.8690 J), and the knee-plantarflexion strength coupling
    PF cap x exp(-beta (knee - 50 deg)), knee held in [0, 90] deg, beta = -ln(0.69) / (pi/2) = 0.2362 /rad:
    -31 % from knee 0 to 90 deg (Kovacs 2024 Biol Open 13:bio061810, concentric PF peak 28-33 %, reference package
    sources_validation.json); reference knee 50 deg = the Anderson 2007 ankle test posture (reference package
    max_torque_anderson2007.json other_joint_posture_note), so the calibrated v5.0 cap is unchanged at knee 50 deg.
J2  passive end-range terms where v5.0 had none (hip adduction / abduction, hip internal / external rotation, subtalar
    inversion / eversion, ankle plantarflexion end): tau = T_in exp(b (|theta| - |theta_in|)) through two anchors per end,
    inner = 0.5 N m at the 1.4 m/s WBDS mean extreme (subtalar: 0.1 N m at 10 deg, ENGINEERING), outer = msk_v1.0
    passive torque (subtalar: 1 N m at the msk 20 deg limit). Anchors: J2_ANCHORS (deg, N m).
J3  hamstring term: exponent held at its value at the edge of the Silder 2007 measured domain (hip flexion 80 deg with the
    knee at 15 deg, the most stretched Silder pose): the energy continues along its tangent (constant torque, 35.8 N m at the
    hip) instead of growing exponentially (v5.0: 202 N m at hip 95 / knee 10). Same mechanism as the global force cap,
    per component ("exp_argument_max", common/dynamics.py). No Silder point lies past the edge, so the Silder fit is unchanged.
J5  hip adduction / abduction caps: human (female) 1.18 / 1.28 N m/kg x 63.31 kg; abduction raised so that the walking
    headroom at 1.4 m/s mean + 2 SD is 1.3 (output/261212/e01_hm51_joint_update data/j5_frontal_hip_headroom.csv).
    Values live in profiles/healthy_adult_v5_1.json; the switch here only documents them (profile is the single source).
J4 (ankle dorsiflexion limit 25 -> 30 deg) and J6 (foot armature) are MJCF changes: build_assets.py.
"""
import math
from copy import deepcopy

from ..human_model_v5_0 import passive_v5_0 as V50

J1_GAS_TERM = True
J1_KNEE_PF_COUPLING = True
J2_END_RANGE = True
J3_HAMSTRING_EDGE = True

# ---- J1
GAS_COEFF = {"Knee_y": -4.5, "Ankle_y": -4.7}                 # per rad, v3.3 exponents (d3 candidate)
GAS_ENERGY_J = 0.8690437668049965                             # d3 NNLS fit (rerun 261212, log data/*/dyno/log.txt)
PF_ENERGY_J_REFIT = 0.29079862124921907                       # d3 NNLS fit, replaces V50 _PF = 0.3128992464747118
KOVACS_PF_DROP_0_TO_90 = 0.31
KNEE_PF_COUPLING = {"beta_per_rad": -math.log(1 - KOVACS_PF_DROP_0_TO_90) / (math.pi / 2),
                    "reference_knee_rad": math.radians(50.0), "knee_domain_rad": [0.0, math.pi / 2]}

# ---- J2: (OpenSim coordinate, end) -> (inner deg, inner N m, outer deg, outer N m); data/j2_anchors.csv
J2_ANCHORS = {
    ("hip_adduction", "upper"): (6.1, 0.5, 25.0, 11.36),
    ("hip_adduction", "lower"): (-7.1, 0.5, -35.0, 7.99),
    ("hip_rotation", "upper"): (0.8, 0.5, 40.0, 6.07),
    ("hip_rotation", "lower"): (-7.8, 0.5, -40.0, 1.65),
    ("ankle_angle", "lower"): (-13.2, 0.5, -55.0, 3.54),
    ("subtalar", "upper"): (10.0, 0.1, 20.0, 1.0),
    ("subtalar", "lower"): (-10.0, 0.1, -20.0, 1.0),
}
_DOF = {"hip_adduction": "Hip_x", "hip_rotation": "Hip_z", "ankle_angle": "Ankle_y", "subtalar": "Subtalar_x"}
_SIGN = {("L", "Hip_x"): -1, ("R", "Hip_x"): 1, ("L", "Hip_z"): -1, ("R", "Hip_z"): 1,
         ("L", "Ankle_y"): -1, ("R", "Ankle_y"): -1, ("L", "Subtalar_x"): -1, ("R", "Subtalar_x"): 1}

# ---- J3: Silder 2007 hip curves span hip flexion -15..80 deg at knee 15/60/90/110 deg; knee curves hip -15/0/45 deg
SILDER_EDGE_HIP_FLEX_DEG, SILDER_EDGE_KNEE_DEG = 80.0, 15.0


def end_range_term(side, coord, end):
    """Exponential end stop in the passive_exponentials format (energy_scale * |coeff| = 1, so |tau| = exp(z))."""
    th_in, t_in, th_out, t_out = J2_ANCHORS[(coord, end)]
    b = math.log(t_out / t_in) / abs(math.radians(th_out - th_in))
    dof = f"{side}_{_DOF[coord]}"
    s = _SIGN[(side, _DOF[coord])]
    if end == "upper":       # |tau| = t_in exp(b (theta - th_in)), theta = s q
        coeff, offset = b * s, math.log(t_in) - b * math.radians(th_in)
    else:                    # |tau| = t_in exp(b (th_in - theta))
        coeff, offset = -b * s, math.log(t_in) + b * math.radians(th_in)
    return {"name": f"{side}_{coord}_{end}_end", "coeff_per_rad": {dof: coeff}, "offset": offset, "energy_scale_j": 1.0 / b,
            "source": "HMV51_J2_MSK_V1_0_END"}


def _hamstring_edge(term, side):
    """Exponent of the hamstring term at the Silder domain edge (hip flexion 80, knee 15 deg); raw hip = -flexion."""
    q = {f"{side}_Hip_y": -math.radians(SILDER_EDGE_HIP_FLEX_DEG), f"{side}_Knee_y": math.radians(SILDER_EDGE_KNEE_DEG)}
    return sum(a * q[k] for k, a in term["coeff_per_rad"].items()) + term["offset"]


def passive_exponentials():
    terms = deepcopy(V50.PASSIVE_EXPONENTIALS)
    for t in terms:
        side = t["name"][0]
        if J1_GAS_TERM and t["name"].endswith("_plantarflexor"):
            t["energy_scale_j"] = PF_ENERGY_J_REFIT
            t["source"] = "SILDER2007_HMV51_J1_REFIT"
        if J3_HAMSTRING_EDGE and t["name"].endswith("_hamstrings"):
            t["exp_argument_max"] = _hamstring_edge(t, side)
    if J1_GAS_TERM:
        terms += [{"name": f"{s}_gastrocnemius", "coeff_per_rad": {f"{s}_{k}": v for k, v in GAS_COEFF.items()},
                   "offset": 0.0, "energy_scale_j": GAS_ENERGY_J, "source": "SILDER2007_HMV51_J1_GAS"} for s in "LR"]
    if J2_END_RANGE:
        terms += [end_range_term(s, c, e) for s in "LR" for (c, e) in J2_ANCHORS]
    return terms


def limit_damping():
    return V50.limit_damping()


def knee_plantarflexion_coupling():
    return deepcopy(KNEE_PF_COUPLING) if J1_KNEE_PF_COUPLING else None


ACTIVE_STRENGTH_SCALE = V50.ACTIVE_STRENGTH_SCALE
