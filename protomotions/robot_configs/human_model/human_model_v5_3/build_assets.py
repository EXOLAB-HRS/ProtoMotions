"""Write the human_model_v5.3 assets (MJCF, USD, joint map, profile) from the pinned human_model_v5.2 MJCF and profile.

assets/human_model_v5_3.xml = the v5.2 MJCF (SHA pinned below = v5.2 build_manifest outputs.mjcf) with the model name changed only;
profiles/healthy_adult_v5_3.json = the v5.2 profile (SHA pinned = v5.2 manifest outputs.profile) with id / description and the
K7 "command_lag" block + its source. With K7_COMMAND_LAG False the profile equals the v5.2 one apart from id / description.
Record: human-plant-v2 output/261216/e06_val_strengthen_hm53 (data/v53_decisions.json).

K7  referent-command lag (common/dynamics.HumanJointModel.filter_command): two cascaded identical first-order stages with ONE
    time constant T for every DOF (command_lag_s = T, command_lag_stages = 2), pre-clip at the saturating target, states moving
    with the saturating target on consecutive clipped substeps. T fitted (fit_time_constant) by least squares, residual / human SD, on five numbers of
    Salvaggio et al. 2026 (Scand J Med Sci Sports, doi 10.1111/sms.70328, PMC13326521): impulse 0-50 / 0-100 / 0-150 ms,
    voluntary RTDpeak and its time (54 +- 13 ms), using the model's knee extension cap at the test posture (knee 85 deg and hip
    100 deg on a 180 deg = full extension scale = knee 95 deg / hip 80 deg flexion; raw R_Knee_y = +95 deg, R_Hip_y = -80 deg;
    32 volunteers, 24 analysed; torque 2048 Hz, low-pass 200 Hz; times from torque onset = last trough in baseline noise).
    Closed form (lag_response): torque cap (1 - (1 + t/T) e^(-t/T)), impulse cap (t - 2T + (2T + t) e^(-t/T)), RTDpeak cap / (e T)
    at t = T. Impulse 0-75 / 0-125 ms (Table 1) are not fitted (recorded as a check).
    ASSUMPTIONS: (a) the same T on every other DOF (only the knee is calibrated; the five numbers are "exposed" for the knee);
    (b) relaxation uses the same filter as rise (no relaxation-rate data used); (c) the other DOFs sit at raw 0 for the cap
    evaluation (the v5.2 knee extension cap does not depend on them, checked in the tests).
K8  command range reaches the strength cap (a rule, not a fitted number): for every leg DOF (L / R Hip_y, Hip_x, Hip_z, Knee_y,
    Ankle_y, Subtalar_x, Toe_y) and both directions, the PD target at the end of the command range (offset +- scale, the tanh
    asymptotes) must command at least the active strength cap at the neutral posture (all DOFs raw 0, at rest):
      kp (d offset + scale) >= u_d,  u_d = cap_d (joint DOFs),  u_d = cap_d + kp D_d(cap_d) (ankle SEE: the CE drive that holds
      the tendon at cap_d, D_d = series_elastic.tendon_stretch of the channel toward d; quasi-static, tendon damping off).
    profiles/pd_v5_3.json = the v5.2 table (SHA pinned) with scale_deg raised to the smallest value meeting the rule, rounded UP
    to 3 significant digits, only where v5.2 falls short (Ankle_y, Subtalar_x, Toe_y); offset, kp, kd unchanged (joint impedance
    and zero-action target as v5.2). Consumers of the scale: envs/action/action_functions.make_pd_action_config via
    model_config.robot_config (pd_action_table); no observation or reward of the v5 teacher recipes reads it, and nothing clips
    the PD target to the joint limits (normalized_pd_fixed_gains_action, simulator). v5.2 checkpoints are NOT action-compatible
    on these 6 DOFs (same action -> larger target).

  /home/ghlee/scratch/smpl2hm_venv/bin/python -m protomotions.robot_configs.human_model.human_model_v5_3.build_assets [--check]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

from ..human_model_v5_0 import build_assets as B50

HERE = Path(__file__).resolve().parent
NAMES = {"mjcf": "assets/human_model_v5_3.xml", "usd": "assets/human_model_v5_3.usda", "joint_map": "joint_map.json",
         "profile": "profiles/healthy_adult_v5_3.json", "pd_table": "profiles/pd_v5_3.json", "manifest": "assets/build_manifest.json"}
INPUTS = {"mjcf_v52": "../human_model_v5_2/assets/human_model_v5_2.xml",
          "profile_v52": "../human_model_v5_2/profiles/healthy_adult_v5_2.json", "pd_v52": "../human_model_v5_2/profiles/pd_v5_2.json"}
PINNED = {"mjcf_v52": "f8e6b55a1e7204bb0a76a6821298cb3795a00da8ad4cead5b9a9d013bd328568",       # v5.2 manifest outputs.mjcf
          "profile_v52": "36f58a1589cb0fe8fa1c9272fa075d2a22470a4326e9d7a93c9d5d8eae36d479",    # v5.2 manifest outputs.profile
          "pd_v52": "d4bdea037c6986d7d8dafb6d59f76e709f51ab686fb84fb0242d35da6a2e984d"}         # = v5.2 manifest inputs.pd_table

K7_COMMAND_LAG = True
SALVAGGIO_RTD_PEAK_NM_PER_S = 1857.6          # Table 1 mean (SD 636.9), voluntary RTDpeak, knee extension
SALVAGGIO_MVT_NM = 171.2                      # Table 1 mean (SD 53.6), for comparison with the model cap only
# Test posture: knee 85 deg / hip 100 deg with 180 deg = full extension -> 95 deg knee flexion, 80 deg hip flexion.
CALIBRATION_DOF = "R_Knee_y"                  # raw + = flexion: extension uses the negative cap (active_nm[0])
CALIBRATION_POSTURE_RAW_DEG = {"R_Knee_y": 180.0 - 85.0, "R_Hip_y": -(180.0 - 100.0)}     # raw Hip_y + = extension
SOURCE_TAG = "SALVAGGIO2026_HMV53_K7"
SOURCE_K7 = {
    "url": "https://doi.org/10.1111/sms.70328",
    "cohort": "Salvaggio et al. 2026 Scand J Med Sci Sports (PMC13326521): healthy young adults, 32 volunteers (15 F 26 +- 3 y, "
              "17 M 25 +- 3 y), 24 analysed; seated, knee 85 deg and hip 100 deg (180 deg = full extension), ballistic isometric "
              "knee extension, torque 2048 Hz, low-pass 200 Hz",
    "location": "Table 1: impulse 0-50 / 0-100 / 0-150 ms 0.418 (0.207) / 3.685 (1.111) / 9.091 (2.619) N m s, voluntary RTDpeak "
                "1857.6 (636.9) N m/s, MVT 171.2 (53.6) N m; Results: RTDpeak at 54 (13) ms; times from torque onset (last trough "
                "within the baseline noise envelope). v5.3 K7: two-stage lag, T fitted by least squares (residual / SD) on these "
                "five numbers with the model knee extension cap at knee 95 deg / hip 80 deg flexion (profile command_lag). Only the "
                "knee is calibrated; the same T on other DOFs and for relaxation are ASSUMPTIONS (human-plant-v2 "
                "output/261216/e06_val_strengthen_hm53 data/v53_decisions.json)",
}


K8_COMMAND_REACHES_CAP = True
LEG_DOFS = tuple(f"{s}_{d}" for s in "LR" for d in ("Hip_y", "Hip_x", "Hip_z", "Knee_y", "Ankle_y", "Subtalar_x", "Toe_y"))
SCALE_SIGNIFICANT_DIGITS = 3      # rounding of a raised scale: up, 3 significant digits (margin < 1 unit of the 3rd digit)


def ceil_significant(x: float, digits: int = SCALE_SIGNIFICANT_DIGITS) -> float:
    step = 10.0 ** (math.floor(math.log10(abs(x))) - digits + 1)
    return round(math.ceil(round(x / step, 9)) * step, 9)


def neutral_required_scale_deg(pd: dict, profile: dict | None = None) -> dict:
    """{leg DOF: {"plus": deg, "minus": deg}}: smallest scale_deg with which the command range reaches the strength cap toward
    + / - at the neutral posture (all DOFs raw 0, qd 0), through the quasi-static tendon on SEE joints (module docstring K8)."""
    import torch
    from ..common.dynamics import HumanJointModel
    from ..common.series_elastic import tendon_stretch
    from ..human_model_v5_2.model_config import human_model_parameters
    prof = profile if profile is not None else json.loads((HERE / INPUTS["profile_v52"]).read_text())
    par = human_model_parameters(); see = par.pop("series_elastic")
    names = list(prof["joints"])
    m = HumanJointModel(prof, names, "cpu", torch.float64, **par)
    q = torch.zeros(1, len(names), dtype=torch.float64)
    negative, positive, _ = m.strength_caps(q, q)
    out = {}
    for n in LEG_DOFS:
        i, kp, off = names.index(n), float(pd[n]["kp"]), float(pd[n]["offset_deg"])
        row = {}
        for d, key, cap in ((1, "plus", float(positive[0, i])), (-1, "minus", float(negative[0, i]))):
            u = cap
            if n in see["joints"]:
                ch = next(c for c in see["channels"].values() if c["sign"] == d)
                u = cap + kp * float(tendon_stretch(torch.tensor(cap, dtype=torch.float64), ch["k_nm_per_rad"], ch["toe_rad"]))
            row[key] = math.degrees(u / kp) - d * off
        out[n] = row
    return out


def derive_pd(pd: dict) -> dict:
    """v5.2 PD table dict -> v5.3 PD table dict (new dict): K8 scale_deg raises only."""
    pd = json.loads(json.dumps(pd))
    if not K8_COMMAND_REACHES_CAP:
        return pd
    need = neutral_required_scale_deg(pd["joints"])
    raised = {}
    for n, r in need.items():
        row = pd["joints"][n]
        req = max(r.values())
        if req > row["scale_deg"]:
            new = ceil_significant(req)
            raised[n] = [row["scale_deg"], new]
            row["scale_deg"] = new
    pd["note"] += ("; v5.3 K8 (2026-12-16): scale_deg raised so the command range reaches the strength cap at the neutral posture "
                   "(human_model_v5_3/build_assets.py, rounded up to 3 significant digits): "
                   + ", ".join(f"{n} {a:g} -> {b:g}" for n, (a, b) in raised.items()))
    return pd


SOURCE_TAG_K9 = "KATZ1939_HMV53_K9"
SOURCE_K9 = {
    "url": "https://doi.org/10.1113/jphysiol.1939.sp003756",
    "cohort": "Katz 1939 J Physiol 96:45-64, frog sartorius; the force-velocity relation (lengthening force exceeds isometric)",
    "location": "v5.3 K9 (model_config.K9_SEE_CAP_SEMI_IMPLICIT, series_elastic cap_semi_implicit): on the SEE (ankle) columns the strength "
                "cap is evaluated at this substep's CE velocity (semi-implicit, secant between the previous and the trial CE velocity) "
                "and its lengthening side is floored at the isometric cap, max(cap(v), cap(0)), no new constant. The packed Anderson "
                "2007 table falls below isometric when lengthening (ankle PF 154.1 N m at 0, 140.3 at the eccentric limit), which "
                "with the CE at its cap is negative damping (tendon runaway / chatter; human-plant-v2 e06 data/v53_decisions.json K9)"}


def knee_extension_cap_nm(profile: dict | None = None) -> float:
    """Isometric (qd = 0) knee extension strength cap (N m) of the v5.2 joint data at the Salvaggio posture (float64, CPU)."""
    import torch
    from ..common.dynamics import HumanJointModel
    from ..human_model_v5_2.model_config import human_model_parameters
    prof = profile if profile is not None else json.loads((HERE / INPUTS["profile_v52"]).read_text())
    par = human_model_parameters(); par.pop("series_elastic")
    names = list(prof["joints"])
    m = HumanJointModel(prof, names, "cpu", torch.float64, **par)
    q = torch.zeros(1, len(names), dtype=torch.float64)
    for n, deg in CALIBRATION_POSTURE_RAW_DEG.items():
        q[0, names.index(n)] = math.radians(deg)
    negative, _, outside = m.strength_caps(q, torch.zeros_like(q))
    i = names.index(CALIBRATION_DOF)
    if bool(outside[0, i]):
        raise RuntimeError("calibration posture outside the strength-model domain")
    return float(negative[0, i])


# Salvaggio 2026 Table 1 / Results (mean, SD), voluntary ballistic knee extension, times from torque onset (the last trough within
# the baseline noise envelope, picked by an investigator), mean of the best three contractions (by torque at 75 ms).
SALVAGGIO_TARGETS = {          # name: (time s or None, mean, SD, unit)
    "impulse_0_50ms": (0.050, 0.418, 0.207, "N m s"), "impulse_0_100ms": (0.100, 3.685, 1.111, "N m s"),
    "impulse_0_150ms": (0.150, 9.091, 2.619, "N m s"), "rtd_peak": (None, 1857.6, 636.9, "N m/s"),
    "time_of_rtd_peak": (None, 0.054, 0.013, "s")}
SALVAGGIO_UNFITTED = {"impulse_0_75ms": (0.075, 1.701, 0.593), "impulse_0_125ms": (0.125, 6.204, 1.798)}   # Table 1, not fitted
STAGES = 2                     # two cascaded identical first-order stages (critically damped second order)


def lag_response(cap_nm: float, T: float) -> dict:
    """Closed-form 2-stage step response from rest (isometric, maximal command at t = 0, torque onset at t = 0):
    torque cap (1 - (1 + t/T) e^(-t/T)), impulse to t cap (t - 2T + (2T + t) e^(-t/T)), peak slope cap / (e T) at t = T."""
    imp = lambda t: cap_nm * (t - 2 * T + (2 * T + t) * math.exp(-t / T))           # noqa: E731
    out = {k: imp(v[0]) for k, v in SALVAGGIO_TARGETS.items() if v[0] is not None}
    out.update(rtd_peak=cap_nm / (math.e * T), time_of_rtd_peak=T)
    out.update({k: imp(v[0]) for k, v in SALVAGGIO_UNFITTED.items()})
    return out


def fit_time_constant(cap_nm: float) -> float:
    """T minimising sum(((model - human mean) / human SD)^2) over the five SALVAGGIO_TARGETS (golden-section search; the
    bracket [1 ms, 1 s] is a search range, not a parameter; unimodality checked in the tests)."""
    def cost(T):
        m = lag_response(cap_nm, T)
        return sum(((m[k] - v[1]) / v[2]) ** 2 for k, v in SALVAGGIO_TARGETS.items())
    lo, hi = 1e-3, 1.0
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = cost(a), cost(b)
    for _ in range(200):
        if fa < fb:
            hi, b, fb = b, a, fa; a = hi - g * (hi - lo); fa = cost(a)
        else:
            lo, a, fa = a, b, fb; b = lo + g * (hi - lo); fb = cost(b)
    return round(0.5 * (lo + hi), 12)


def command_lag_block(cap_nm: float) -> dict:
    T = fit_time_constant(cap_nm)
    m = lag_response(cap_nm, T)
    fitted = {k: {"model": m[k], "human_mean": v[1], "human_sd": v[2], "z": (m[k] - v[1]) / v[2], "unit": v[3]}
              for k, v in SALVAGGIO_TARGETS.items()}
    unfitted = {k: {"model": m[k], "human_mean": v[1], "human_sd": v[2], "z": (m[k] - v[1]) / v[2], "unit": "N m s"}
                for k, v in SALVAGGIO_UNFITTED.items()}
    return {
        "time_constant_s": T, "stages": STAGES, "applies_to": "every DOF (one value); rise and fall",
        "law": "raw = kp (command - q) - kd qd; c_sat = command, or q + (clip(raw, -negative, +positive) + kd qd) / kp where raw "
               "is clipped; two cascaded first-order stages (time constant T each, exact zero-order hold), drive target = "
               "stage 2; on a substep clipped in the same direction as the previous one both stages first move by the change of "
               "c_sat (filter acts on the deficit only) (common/dynamics.HumanJointModel.filter_command)",
        "calibration": {"dof": CALIBRATION_DOF, "direction": "extension (negative cap)",
                        "posture_raw_deg": dict(CALIBRATION_POSTURE_RAW_DEG), "joint_velocity_rad_s": 0.0,
                        "cap_nm": cap_nm, "human_mvt_nm": SALVAGGIO_MVT_NM,
                        "method": "least squares over the five Salvaggio 2026 numbers, each residual / its human SD; model step "
                                  "response in closed form (continuous time), torque onset = command step (2-stage response "
                                  "starts with zero slope, so the paper's last-trough onset is t = 0)",
                        "fitted_exposed": fitted, "not_fitted_check": unfitted,
                        "cost_sum_z2": sum(v["z"] ** 2 for v in fitted.values())},
        "assumptions": ["same T on every DOF other than the calibrated knee extension (no per-joint data used)",
                        "fall (relaxation) = rise dynamics (no relaxation-rate data used)",
                        "DOFs other than R_Knee_y / R_Hip_y at raw 0 for the cap (v5.2 knee cap does not depend on them)",
                        "the five fitted Salvaggio numbers are exposed for the knee (used for calibration, not validation)"],
        "evidence": SOURCE_TAG}


def derive_profile(prof: dict) -> dict:
    """v5.2 profile dict -> v5.3 profile dict (new dict)."""
    prof = json.loads(json.dumps(prof))
    prof["id"] = "human_model_v5_3"
    prof["description"] = ("human_model_v5.3 (2026-12-16): v5.2 profile with K7 referent-command lag (one time constant from the "
                           "Salvaggio 2026 knee extension RTDpeak; human-plant-v2 output/261216/e06_val_strengthen_hm53). "
                           + prof["description"])
    if K7_COMMAND_LAG:
        prof["command_lag"] = command_lag_block(knee_extension_cap_nm())
        prof["sources"][SOURCE_TAG] = SOURCE_K7
    from .model_config import K9_SEE_CAP_SEMI_IMPLICIT
    if K9_SEE_CAP_SEMI_IMPLICIT:
        prof["sources"][SOURCE_TAG_K9] = SOURCE_K9
    return prof


def derive_mjcf(text: str) -> str:
    """v5.2 MJCF text -> v5.3 MJCF text (model name only)."""
    old = '<mujoco model="human_model_v5_2'
    if text.count(old) != 1:
        raise RuntimeError("v5.2 MJCF model name not found once")
    return text.replace(old, '<mujoco model="human_model_v5_3')


def build(out_dir: Path) -> dict:
    for k, v in PINNED.items():
        if B50.sha(HERE / INPUTS[k]) != v:
            raise RuntimeError(f"{INPUTS[k]} is not the reviewed v5.2 file")
    out = {k: out_dir / v for k, v in NAMES.items()}
    for p in out.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    out["mjcf"].write_text(derive_mjcf((HERE / INPUTS["mjcf_v52"]).read_text()))
    prof_all = derive_profile(json.loads((HERE / INPUTS["profile_v52"]).read_text()))
    out["profile"].write_text(json.dumps(prof_all, indent=1) + "\n")
    out["pd_table"].write_text(json.dumps(derive_pd(json.loads((HERE / INPUTS["pd_v52"]).read_text())), indent=1) + "\n")
    facts = B50.model_facts(out["mjcf"])
    prof = prof_all["joints"]
    import numpy as np
    for b in facts["bodies"]:
        for j in b["joints"]:
            if not np.allclose(prof[j["name"]]["rom_deg"], j["range_deg"], atol=1e-9):
                raise RuntimeError(f"profile / MJCF limit mismatch: {j['name']}")
    rows = B50.build_usd(facts, out["usd"])
    for r in rows:
        r["source"] = "human_model_v5_3.xml"
    out["joint_map"].write_text(json.dumps(dict(model_id="human_model_v5_3", dof_count=len(rows), lower_dofs=14, joints=rows), indent=1) + "\n")
    lag = prof_all.get("command_lag")
    v52 = json.loads((HERE / INPUTS["pd_v52"]).read_text())
    man = dict(model_id="human_model_v5.3", status="candidate", total_mass_kg=sum(b["mass"] for b in facts["bodies"]),
               derived_from=dict(path=INPUTS["mjcf_v52"], sha256=PINNED["mjcf_v52"]),
               changes=dict(K7_command_lag_s=lag["time_constant_s"] if lag else None,
                            K7_calibration_cap_nm=lag["calibration"]["cap_nm"] if lag else None,
                            K8_scale_deg={n: [v52["joints"][n]["scale_deg"], r["scale_deg"]] for n, r in json.loads(out["pd_table"].read_text())["joints"].items()
                                          if r["scale_deg"] != v52["joints"][n]["scale_deg"]} or None),
               body_pairs_filtered=[list(p) for p in B50.BODY_PAIRS],
               ground_only_shapes=[g["name"] for b in facts["bodies"] for g in b["geoms"] if g["ground_only"]],
               inputs={k: dict(path=v, sha256=B50.sha(HERE / v)) for k, v in INPUTS.items()},
               outputs={k: dict(path=NAMES[k], sha256=B50.sha(out[k])) for k in ("mjcf", "usd", "joint_map", "profile", "pd_table")})
    out["manifest"].write_text(json.dumps(man, indent=1) + "\n")
    return man


def verify_manifest() -> dict:
    """Run-time check (no pxr / mujoco): every v5.3 file is the one the builder saw or wrote."""
    man = json.loads((HERE / NAMES["manifest"]).read_text())
    for row in list(man["inputs"].values()) + list(man["outputs"].values()):
        if B50.sha(HERE / row["path"]) != row["sha256"]:
            raise ValueError(f"human_model_v5.3 file differs from build_manifest.json: {row['path']} (rerun build_assets)")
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
