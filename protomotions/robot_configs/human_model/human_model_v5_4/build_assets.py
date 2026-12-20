"""Write the human_model_v5.4 profile from the pinned human_model_v5.3 profile; the body files are the v5.3 ones, unchanged.

profiles/healthy_adult_v5_4.json = the v5.3 profile (SHA pinned = v5.3 manifest outputs.profile) with id / description, the K10
per-joint fields on R_Knee_y / L_Knee_y (short_range_damping_nms_per_rad, short_range_window_deg, evidence "short_range"), the
"short_range_damper" block and its source. With K10_KNEE_SHORT_RANGE_DAMPER False (model_config) the profile equals the v5.3 one
apart from id / description. MJCF, USD, joint map and PD table are NOT written: model_config.MODEL points at the v5.3 files, whose
SHA-256 are pinned here and recorded in assets/build_manifest.json ("reused", asset_bytes_changed = false).
Record: human-plant-v2 output/261217/e02_hm54_knee_short_range (data/v54_decisions.json).

K10 short-range damper (common/dynamics.HumanJointModel.short_range_torque), per DOF and physics substep dt:
    z_trial = z + qd dt;  z_new = clip(z_trial, -z_max, +z_max);  tau_sr = -b_short (z_new - z) / dt;  z = z_new
    b_short = 1.45 N m s/rad = Zhang et al. 1998 relaxed knee viscous coefficient 1.85 (+- 0.16) minus the v5.2 K4 knee viscous
    0.40 already in the profile (the two act in parallel inside the window, so the small-motion damping is 1.85);
    z_max = 2.25 deg, chosen on a sweep (1.0-4.0 deg) of two human targets at once: the Zhang 1998 small-perturbation B (sigma
    1.2 deg, 10 Hz, relaxed) and the Wartenberg pendulum relaxation index / swing count used for v5.2 K4 (human-plant-v2
    output/261217/e01_hm53_teacher_walk_check evaluation/screening/knee_short_range_damper_sweep.json, scripts/
    knee_short_range_damper_proto.py class SRD = the reference implementation). Values given by the task (2026-12-17), not refitted.
    Stability of the explicit term at the training substep (1/240 s): b dt / I_eff < 0.5, I_eff = joint-space inertia diagonal of
    the knee (MuJoCo mj_fullM at the stand keyframe of the v5.3 MJCF, includes armature), as v5.2 K4 (human-controller output/
    261216/e03_hm52_plant_update scripts/v52_checks.py).

  /home/ghlee/scratch/teacher_venv/bin/python -m protomotions.robot_configs.human_model.human_model_v5_4.build_assets [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from ..human_model_v5_0 import build_assets as B50

HERE = Path(__file__).resolve().parent
NAMES = {"profile": "profiles/healthy_adult_v5_4.json", "manifest": "assets/build_manifest.json"}
INPUTS = {"profile_v53": "../human_model_v5_3/profiles/healthy_adult_v5_3.json"}
REUSED = {"mjcf": "../human_model_v5_3/assets/human_model_v5_3.xml", "usd": "../human_model_v5_3/assets/human_model_v5_3.usda",
          "joint_map": "../human_model_v5_3/joint_map.json", "pd_table": "../human_model_v5_3/profiles/pd_v5_3.json"}
PINNED = {"profile_v53": "cc6c99f490a244b99da39cae8412988abc5317ef40d1b062f73de994343b4e87",     # v5.3 manifest outputs.*
          "mjcf_v53": "2f2afe04619d7d0afcd8687595bd9b2c88862161556904c679c2bddb84af34ab",
          "usd_v53": "358075bfaa2dd63e9dc97b539fc90383436c7104677329b4e52cdcf441e86228",
          "joint_map_v53": "2ee0a6f0bc3ab2b5cf9d6b4e94e81a7dc11241af8b1f5a441744b4d6dfe6387d",
          "pd_table_v53": "e22a69fa8d29c4630f4c7c471f2372bf083a29378264cf73f832503bbc7ebb7e"}

K10_DOFS = ("R_Knee_y", "L_Knee_y")
ZHANG_RELAXED_B_NMS_PER_RAD = 1.85            # Zhang 1998 relaxed knee viscous coefficient (mean; SD 0.16)
ZHANG_RELAXED_B_SD = 0.16
B_SHORT_NMS_PER_RAD = 1.45                    # = 1.85 - 0.40 (v5.2 K4 knee viscous), checked in derive_profile
WINDOW_DEG = 2.25                             # calibrated window (e01 sweep), given by the task
TRAINING_SUBSTEP_S = 1.0 / 240.0              # physics substep of the v5 teacher recipes (stability check only)
STABILITY_LIMIT = 0.5                         # explicit-damping bound b dt / I < 0.5 (as series_elastic.check_explicit_stability, v5.2 K4)
SWEEP = "human-plant-v2 output/261217/e01_hm53_teacher_walk_check/evaluation/screening/knee_short_range_damper_sweep.json"
PROTO = "human-plant-v2 output/261217/e01_hm53_teacher_walk_check/scripts/knee_short_range_damper_proto.py (class SRD)"
SWEEP_ROW_2P25 = {"zmax_deg": 2.25, "small_B": 1.7530575190204145, "z_B": -0.6058905061224098, "small_K": 4.645527309801301,
                  "vaf": 96.32366266762034, "ri": 1.524373685392602, "z_ri": 0.6218684269630104, "cycles": 3.5,
                  "z_cycles": -1.3333333333333333, "cost": 2.5316014236404967}      # copied from the sweep JSON (b_short 1.45)
SOURCE_TAG = "ZHANG1998_WARTENBERG_HMV54_K10"
SOURCE_K10 = {
    "url": None,
    "cohort": "Zhang LQ, Nuber G, Butler J, Bowen M, Rymer WZ (1998) In vivo human knee joint dynamic properties as functions of "
              "muscle contraction and joint position. J Biomech 31:71-76 (PII S0021-9290(97)00106-1): seated, knee perturbed by "
              "Gaussian white noise (sigma 1.2 deg, 10 Hz bandwidth), relaxed knee viscous coefficient 1.85 +- 0.16 N m s/rad (n 7). "
              "Wartenberg pendulum norms as for v5.2 K4 (WARTENBERG_HMV52_CAL: relaxation index 1.4 +- 0.2, swings 6.3 +- 2.1)",
    "location": "v5.4 K10 short-range damper on R_Knee_y / L_Knee_y: b_short 1.45 N m s/rad = 1.85 (Zhang 1998, relaxed) - 0.40 "
                "(v5.2 K4 viscous); window z_max 2.25 deg calibrated on both targets (" + SWEEP + "; reference implementation "
                + PROTO + "). One viscous coefficient cannot meet both (e01 evaluation/screening/knee_damping_conflict.json). Model "
                "calibration, not a direct measurement of the window"}


def knee_inertia_kgm2() -> dict:
    """{knee DOF: I_eff} = MuJoCo joint-space inertia diagonal at the stand keyframe of the v5.3 MJCF (includes armature)."""
    import mujoco
    import numpy as np
    mj = mujoco.MjModel.from_xml_path(str(HERE / REUSED["mjcf"]))
    d = mujoco.MjData(mj)
    mujoco.mj_resetDataKeyframe(mj, d, mj.key("stand").id)
    mujoco.mj_forward(mj, d)
    M = np.zeros((mj.nv, mj.nv))
    mujoco.mj_fullM(mj, d, M)
    return {n: float(M[mj.jnt_dofadr[mj.joint(n).id], mj.jnt_dofadr[mj.joint(n).id]]) for n in K10_DOFS}


def stability_block(prof: dict) -> dict:
    inertia = knee_inertia_kgm2()
    dt = TRAINING_SUBSTEP_S
    rows = {}
    from ..human_model_v5_3.model_config import human_model_parameters
    ld = human_model_parameters().get("limit_damping") or {}
    for n in K10_DOFS:
        b0 = prof["joints"][n]["damping_nms_per_rad"]
        bl = ld.get(n, {}).get("damping_nms_per_rad", 0.0)
        rows[n] = dict(I_eff_kgm2=inertia[n], viscous_nms_per_rad=b0, limit_damping_full_nms_per_rad=bl,
                       b_short_dt_over_I_eff=B_SHORT_NMS_PER_RAD * dt / inertia[n],
                       total_damping_dt_over_I_eff=(b0 + bl + B_SHORT_NMS_PER_RAD) * dt / inertia[n])
    worst = max(rows.values(), key=lambda r: r["total_damping_dt_over_I_eff"])
    if worst["total_damping_dt_over_I_eff"] >= STABILITY_LIMIT:
        raise RuntimeError(f"K10 explicit damping unstable at {dt} s: {rows}")
    return dict(dt_s=dt, limit=STABILITY_LIMIT, I_eff_kgm2=min(r["I_eff_kgm2"] for r in rows.values()),
                b_short_dt_over_I_eff=max(r["b_short_dt_over_I_eff"] for r in rows.values()),
                total_damping_dt_over_I_eff=worst["total_damping_dt_over_I_eff"], per_dof=rows,
                method="I_eff = MuJoCo mj_fullM diagonal at the stand keyframe of human_model_v5_3.xml (shank, foot, toe about the "
                       "knee axis + armature); total = (viscous + limit damping at full gate + b_short) dt / I_eff, as v5.2 K4")


def short_range_block(prof: dict) -> dict:
    return {
        "law": "per DOF and physics substep dt, joint velocity qd (raw DOF order and sign): z_trial = z + qd dt; z_new = clip(z_trial, "
               "-z_max, +z_max); tau_sr = -b_short (z_new - z) / dt; z = z_new. State z [envs, DOF] = 0 at start and after a reset. "
               "Explicit passive torque, added to the joint damping torque (human_damping_torques) in every force path; clipped at "
               "numerics.damping_force_cap_nm on its own (common/dynamics.HumanJointModel.short_range_torque)",
        "fields": {"b_short": "joints.<dof>.short_range_damping_nms_per_rad (N m s/rad)",
                   "z_max": "joints.<dof>.short_range_window_deg (deg)", "absent": "0 = element absent (every DOF but the knees)"},
        "values": {n: {"b_short_nms_per_rad": B_SHORT_NMS_PER_RAD, "z_max_deg": WINDOW_DEG} for n in K10_DOFS},
        "calibration": {"b_short": f"Zhang 1998 relaxed knee B {ZHANG_RELAXED_B_NMS_PER_RAD} (SD {ZHANG_RELAXED_B_SD}) minus the "
                                   f"existing knee viscous {prof['joints'][K10_DOFS[0]]['damping_nms_per_rad']}",
                        "z_max": "sweep of z_max 1.0-4.0 deg at b_short 1.45 on the Zhang small-perturbation B and the Wartenberg "
                                 "pendulum relaxation index / swing count; 2.25 deg = smallest summed squared z", "record": SWEEP,
                        "reference_implementation": PROTO, "sweep_row": SWEEP_ROW_2P25},
        "stability": stability_block(prof),
        "assumptions": ["the same element and window on the left knee (only the knee as a whole is measured; L = R)",
                        "the window is independent of knee angle, contraction and velocity (calibrated at the Zhang / pendulum "
                        "conditions only)", "no short-range element on other DOFs (no data used)"],
        "evidence": SOURCE_TAG}


def derive_profile(prof: dict) -> dict:
    """v5.3 profile dict -> v5.4 profile dict (new dict)."""
    from .model_config import K10_KNEE_SHORT_RANGE_DAMPER
    prof = json.loads(json.dumps(prof))
    prof["id"] = "human_model_v5_4"
    prof["description"] = ("human_model_v5.4 (2026-12-17): v5.3 profile with K10 short-range damper on the knee (Zhang 1998 small-"
                           "perturbation B with the Wartenberg pendulum; human-plant-v2 output/261217/e02_hm54_knee_short_range). "
                           + prof["description"])
    if K10_KNEE_SHORT_RANGE_DAMPER:
        for n in K10_DOFS:
            b0 = prof["joints"][n]["damping_nms_per_rad"]
            if abs(ZHANG_RELAXED_B_NMS_PER_RAD - b0 - B_SHORT_NMS_PER_RAD) > 1e-9:
                raise RuntimeError(f"{n}: b_short must be 1.85 - existing viscous ({b0})")
            row = prof["joints"][n]
            row["short_range_damping_nms_per_rad"] = B_SHORT_NMS_PER_RAD
            row["short_range_window_deg"] = WINDOW_DEG
            row["evidence"]["short_range"] = SOURCE_TAG
        prof["sources"][SOURCE_TAG] = SOURCE_K10
        prof["short_range_damper"] = short_range_block(prof)
    return prof


def build(out_dir: Path) -> dict:
    for k, v in INPUTS.items():
        if B50.sha(HERE / v) != PINNED[k]:
            raise RuntimeError(f"{v} is not the reviewed v5.3 file")
    for k, v in REUSED.items():
        if B50.sha(HERE / v) != PINNED[f"{k}_v53"]:
            raise RuntimeError(f"{v} is not the reviewed v5.3 file")
    out = {k: out_dir / v for k, v in NAMES.items()}
    for p in out.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    prof = derive_profile(json.loads((HERE / INPUTS["profile_v53"]).read_text()))
    out["profile"].write_text(json.dumps(prof, indent=1) + "\n")
    srd = prof.get("short_range_damper")
    man = dict(model_id="human_model_v5.4", status="candidate", derived_from=dict(path=INPUTS["profile_v53"], sha256=PINNED["profile_v53"]),
               changes=dict(K10_short_range_damper=srd["values"] if srd else None,
                            K10_stability_b_short_dt_over_I_eff=srd["stability"]["b_short_dt_over_I_eff"] if srd else None),
               asset_bytes_changed=False,
               note="MJCF, USD, joint map and PD table are the v5.3 files (model_config.MODEL points at them); only the profile is new",
               inputs={k: dict(path=v, sha256=B50.sha(HERE / v)) for k, v in INPUTS.items()},
               reused={k: dict(path=v, sha256=B50.sha(HERE / v)) for k, v in REUSED.items()},
               outputs={"profile": dict(path=NAMES["profile"], sha256=B50.sha(out["profile"]))})
    out["manifest"].write_text(json.dumps(man, indent=1) + "\n")
    return man


def verify_manifest() -> dict:
    """Run-time check (no pxr / mujoco): every v5.4 file and every reused v5.3 file is the one the builder saw or wrote."""
    man = json.loads((HERE / NAMES["manifest"]).read_text())
    for row in list(man["inputs"].values()) + list(man["reused"].values()) + list(man["outputs"].values()):
        if B50.sha(HERE / row["path"]) != row["sha256"]:
            raise ValueError(f"human_model_v5.4 file differs from build_manifest.json: {row['path']} (rerun build_assets)")
    return man


def main():
    """With HC_HUMAN_UPPER_CAND=1 (upper_cand_261220.py) the upper-body CANDIDATE set under candidates/upper_261220/ is built /
    checked too (needs mujoco and pxr: smpl2hm_venv); the joint_plant_v5.4 outputs are built / checked the same way either way."""
    from . import upper_cand_261220 as UC
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="rebuild in a temp dir and compare with the committed files")
    cand = UC.enabled()
    if not ap.parse_args().check:
        print(json.dumps(build(HERE)["outputs"], indent=1))
        if cand:
            print(json.dumps(UC.build(HERE, HERE)["outputs"], indent=1))
        return
    with tempfile.TemporaryDirectory() as td:
        build(Path(td))
        bad = [v for v in NAMES.values() if (Path(td) / v).read_bytes() != (HERE / v).read_bytes()]
        n = len(NAMES)
        if cand:
            UC.build(HERE, Path(td))
            bad += [v for v in UC.NAMES.values() if (Path(td) / v).read_bytes() != (HERE / v).read_bytes()]
            n += len(UC.NAMES)
    print("MISMATCH " + str(bad) if bad else f"check ok: {n} outputs byte-identical" + (" (upper candidate included)" if cand else ""))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
