"""human_model_v5.4 (2026-12-17, version number approved by the user 2026-12-17): human_model_v5.3 + ONE plant change, K10 short-range
damper on the knee.

K10: a passive joint damper that acts only over a short displacement and then slides (common/dynamics.HumanJointModel
.short_range_torque). Per DOF and physics substep dt, joint velocity qd (raw DOF order and sign):
    z_trial = z + qd dt;  z_new = clip(z_trial, -z_max, +z_max);  tau_sr = -b_short (z_new - z) / dt;  z = z_new
(tau_sr opposes the motion while the bristle follows, 0 while it slides at +-z_max; z [envs, DOF] is 0 at start and after a reset).
R_Knee_y and L_Knee_y: b_short = 1.45 N m s/rad (Zhang et al. 1998 J Biomech 31:71-76, relaxed knee 1.85 N m s/rad, minus the v5.2
K4 viscous 0.40), z_max = 2.25 deg (calibrated on the Zhang small-perturbation B and the Wartenberg pendulum swing count / relaxation
index, human-plant-v2 output/261217/e01_hm53_teacher_walk_check evaluation/screening/knee_short_range_damper_sweep.json); every
other DOF 0 (element absent). Values: per-joint profile fields short_range_damping_nms_per_rad / short_range_window_deg in
profiles/healthy_adult_v5_4.json, documented in its "short_range_damper" block (build_assets.py).
Applied as an explicit passive torque (it has state, so it cannot go into the PhysX implicit damping) in the eager implicit, the
CUDA-graph implicit, the eager explicit and the CUDA-graph explicit paths; counted in human_damping_torques (and so in passive /
applied). Clipped at the profile damping_force_cap_nm on its own (the v5.3 viscous and limit-damping terms are unchanged).
Everything else is v5.3: body (the v5.3 MJCF / USD / joint map files are used as they are, same bytes), DOF order, PD table
(pd_v5_3.json), K7 / K8 / K9, stand pose, observation and action spaces. v5.3 checkpoints load and run on v5.4 unchanged (only the
plant differs).
K10_KNEE_SHORT_RANGE_DAMPER = False (and build_assets rerun) gives the v5.3 plant (tests/common/test_human_model_v54.py).
Record: human-plant-v2 output/261217/e02_hm54_knee_short_range (data/v54_decisions.json).
"""
import json
import math
import os
from pathlib import Path

from ..human_model_v5_3 import model_config as _v53

HERE = Path(__file__).resolve().parent
PROFILE_ID = "human_model_v5_4"
MODEL = {
    "model_id": "human_model_v5.4", "resource_directory": "human_model_v5_4",
    "profile_id": PROFILE_ID, "status": "candidate", "runnable": True,
    # K10 does not touch the body: the v5.3 files are used directly (no copy, so their SHA cannot drift).
    "assets": {"usd": "../human_model_v5_3/assets/human_model_v5_3.usda", "mjcf": "../human_model_v5_3/assets/human_model_v5_3.xml",
               "joint_map": "../human_model_v5_3/joint_map.json"},
    "profile": "profiles/healthy_adult_v5_4.json",
    "kinematic_model_id": PROFILE_ID,
}
K10_KNEE_SHORT_RANGE_DAMPER = True     # False (then rerun build_assets): no short-range damper = the v5.3 plant

stand_keyframe = _v53.stand_keyframe    # same MJCF file
# Diagnostic switches (2026-12-19, walking-training failure of 2026-12-18): each "0" undoes ONE v5.3 change at run time. They are for
# finding which change stops the walking curriculum; a run with any of them set is not joint_plant_v5.4 and not a validated plant.
DIAG_K8_ENV = "HC_HUMAN_DIAG_K8"        # "0": PD action table of v5.2 (ankle / subtalar / toe command range 74.4 / 50 / 90 deg instead of 139 / 126 / 129)
DIAG_K9_ENV = "HC_HUMAN_DIAG_K9"        # "0": ankle SEE strength cap at the previous substep's CE velocity (v5.2)


def _off(name):
    return os.environ.get(name, "1").strip().lower() in ("0", "false", "off")


# Candidate switch (2026-12-20, joint_val_v3 rule D7 / row I3s failure of v5.4: ankle stiffness FALLS with dorsiflexor torque).
# "1": the ankle SEE gets an active short-range stiffness (common/series_elastic.SeriesElasticAnkle._short_range_stiffness),
# K = alpha_PF F_PF + alpha_DF F_DF (tonic channel forces) on an element that slides beyond +-window and relaxes with tau_r (revision
# 2, after the 2026-12-20 cross-review). Default off: joint_plant_v5.4 byte for byte. A run with it set is a CANDIDATE plant, not
# joint_plant_v5.4 (a version number needs the user's approval).
ANKLE_ACTIVE_STIFFNESS_ENV = "HC_HUMAN_ANKLE_ACTIVE_STIFFNESS"
ANKLE_ACTIVE_STIFFNESS_SOURCE = {
    "citation": "Hunter IW, Kearney RE. Dynamics of human ankle stiffness: variation with mean ankle torque. J Biomech 1982;15(10):747-752",
    "pdf": "human-plant-v2 database_paper/03_Hunter1982_Dynamics_of_human_ankle_stiffness_variation_with_mean_ankle_torque.pdf",
    "location": "Table 1 (p 750), elastic parameter K, slope of the least-squares line K on mean torque, per subject PW RK LJ VG IH; "
                "text p 751: 'mean slope of 12.4 N m/rad/N m' (plantarflexing) and '9.1' (dorsiflexing)",
    # N m/rad per N m; TA = dorsiflexing contractions (DF channel), GS = plantarflexing contractions (PF channel)
    "per_subject": {"TA": [10.1, 8.82, 8.43, 9.10, 9.11], "GS": [10.9, 14.2, 10.9, 12.2, 13.8]},
    "text_mean": {"TA": 9.1, "GS": 12.4},
    # p 748 'Stimulus': 'All experiments were carried out with a peak-to-peak displacement amplitude of 0.09 rad'
    "perturbation_peak_to_peak_rad": 0.09,
    # p 748 'Stimulus': 'a 510 point pseudo-random binary sequence (PRBS) at a rate of 200 Hz' (period 2.55 s: the lowest frequency
    # in the stimulus, 0.392 Hz; 'Data acquisition': stationarity tested on successive 2.55 s segments)
    "prbs_points": 510, "prbs_rate_hz": 200.0,
    "conditions": "5 subjects (3 M, 2 F, 21-34 y), supine, knee extended, ankle about a constant angle; tonic contractions up to "
                  "20 % of estimated MVC (p 748); K is the overall dynamic stiffness (intrinsic + reflex, not separated)",
    "linear_range_support": "Weiss PL, Hunter IW, Kearney RE. Human ankle joint stiffness over the full range of muscle activation "
                            "levels. J Biomech 1988;21(7):539-544: K linear in mean torque from rest to MVC (Table 1, PF VAF > 96 %)",
    "independence": "not Weiss et al. 1986 II (the joint_val_v3 I3 / I3s reference); same laboratory, apparatus and perturbation; "
                    "subject overlap between the two cohorts cannot be checked (initials vs S1-S7 codes)",
}


def ankle_active_stiffness_enabled():
    return os.environ.get(ANKLE_ACTIVE_STIFFNESS_ENV, "0").strip().lower() in ("1", "true", "on")


# alpha_c: calibrated so that the plant's TOTAL K-vs-torque slope (existing SEE / drive part + this term) equals Hunter's mean on
# Hunter's own bench (joint_val_v3 row I7 bench: ankle 0, hip 0, knee 0, held torques 0-14.5 N m in six steps = Hunter's range, at
# most 20 % MVC; random rotation 0.09 rad p-p low-passed at 50 Hz; K on the total torque; least-squares line). The fit is done
# by human-plant-v2 output/261220/e02_ankle_d7_candidate/configs/calibrate_alpha_i7.py (secant on each direction separately: the
# other channel holds no tonic force on that bench). I7 itself (Hunter 1982, a report row) is therefore calibration-exposed; I3 /
# I3s (Weiss 1986 II, 0-50 % MVC) stay the check.
ANKLE_ACTIVE_STIFFNESS_CALIBRATION = {
    "bench": "joint_val_v3 I7 (additions_v3.trial_i7), ankle_angle_r, human_model_v5_4 with this switch on",
    "target_total_slope_per_rad": {"PF": 12.4, "DF": 9.112},
    "alpha_per_rad": {"PF": 6.491552985564451, "DF": 10.236425952772375},
    "achieved_total_slope_per_rad": {"PF": 12.394503119534656, "DF": 9.104086888270517},
    "switch_off_slope_per_rad": {"PF": 6.022097923323155, "DF": -1.0596952426074684},
    "solver_tolerance_per_rad": 0.01,
    "record": "human-plant-v2 output/261220/e02_ankle_d7_candidate/evaluation/screening/calibration_alpha_i7.json",
}


def ankle_active_stiffness():
    """The SEE config block of the candidate (revision 2).
    slope_per_rad: alpha_c calibrated on the I7 bench (ANKLE_ACTIVE_STIFFNESS_CALIBRATION) so the TOTAL slope is Hunter's mean.
    window_rad: half the peak-to-peak perturbation the slopes were measured with (not extrapolated to larger excursions: ankle
      stiffness falls with displacement amplitude, Kearney & Hunter 1982 as cited by Hunter & Kearney 1982 p 751).
    relax_time_constant_s: the anchor follows the joint with the time constant of the lowest frequency of Hunter's stimulus,
      T / (2 pi), T = 510 / 200 Hz = 2.55 s (0.406 s, corner 0.392 Hz): the term is not extrapolated to slower motion than the
      source measured. Not a measured muscle time course: reported short-range-stiffness recovery times range from ~30-40 ms
      to ~10 s with the preparation (Campbell & Moss 2002; Horslen et al. 2023), so none is taken from there; the band edge is
      the most conservative choice that keeps the source's measured band (a faster relaxation would cut into it, a slower one
      would hold a displaced anchor longer)."""
    s, cal = ANKLE_ACTIVE_STIFFNESS_SOURCE, ANKLE_ACTIVE_STIFFNESS_CALIBRATION
    return {"slope_per_rad": dict(cal["alpha_per_rad"]),
            "window_rad": s["perturbation_peak_to_peak_rad"] / 2,
            "relax_time_constant_s": s["prbs_points"] / s["prbs_rate_hz"] / (2 * math.pi),
            "source": s["citation"] + " [" + s["location"] + "]; alpha calibrated on the joint_val_v3 I7 bench to the total slope",
            "status": "candidate 2026-12-20 rev 2 (HC_HUMAN_ANKLE_ACTIVE_STIFFNESS=1), not joint_plant_v5.4"}


def diagnostic_note():
    """'' for the plain model; otherwise which diagnostic / candidate switches are set (printed by the launchers)."""
    on = [n for n, k in (("K8 command range = v5.2", DIAG_K8_ENV), ("K9 ankle cap = v5.2", DIAG_K9_ENV)) if _off(k)]
    out = "DIAGNOSTIC (not joint_plant_v5.4): " + "; ".join(on) if on else ""
    if ankle_active_stiffness_enabled():
        out = (out + "; " if out else "") + "CANDIDATE (not joint_plant_v5.4): ankle active short-range stiffness"
    return out


def pd_table():
    """The v5.3 PD table (pd_v5_3.json); the v5.2 table with HC_HUMAN_DIAG_K8=0 (same gains and offsets, smaller command range)."""
    if _off(DIAG_K8_ENV):
        from ..human_model_v5_2.model_config import pd_table as v52_table
        return v52_table()
    return _v53.pd_table()


configure_gains = _v53.configure_gains


def short_range_damper():
    """The K10 block of the profile (law, values, calibration record, stability check, evidence tag)."""
    return json.loads((HERE / MODEL["profile"]).read_text())["short_range_damper"]


COMMAND_LAG_ENV = "HC_HUMAN_COMMAND_LAG"   # "0" / "false" / "off": teacher setting, the K7 command lag is not applied


def command_lag_enabled():
    """True (default): the validated plant, K7 command lag on. False with HC_HUMAN_COMMAND_LAG=0: the TEACHER setting (user decision
    2026-12-18: the teacher is trained without sensory or command delay; delays enter in the next controller stage). With the lag off
    the plant is not the one joint_val_v3 passed: its torque-rise rows (D1) fail, every other row is unchanged."""
    return os.environ.get(COMMAND_LAG_ENV, "1").strip().lower() not in ("0", "false", "off")


def human_model_parameters():
    """v5.3 parameters (K10 lives in the profile joint rows, read by HumanJointModel); without command_lag_s in the teacher setting."""
    out = _v53.human_model_parameters()
    if not command_lag_enabled():
        out.pop("command_lag_s", None)
    if _off(DIAG_K9_ENV):
        out["series_elastic"].pop("cap_semi_implicit", None)
    if ankle_active_stiffness_enabled():
        out["series_elastic"]["active_short_range_stiffness"] = ankle_active_stiffness()
    return out


def runtime_checks():
    """Called by integration.prepare_simulator before the plant is built."""
    from .build_assets import verify_manifest, K10_DOFS
    verify_manifest()
    _v53.runtime_checks()                       # v5.3 files (manifest) and the old-body environment switches
    rows = json.loads((HERE / MODEL["profile"]).read_text())["joints"]
    present = any("short_range_damping_nms_per_rad" in rows[n] for n in K10_DOFS)
    if present != bool(K10_KNEE_SHORT_RANGE_DAMPER):
        raise ValueError("human_model_v5.4: K10_KNEE_SHORT_RANGE_DAMPER does not match profiles/healthy_adult_v5_4.json "
                         "(rerun human_model_v5_4.build_assets)")


def robot_config():
    """The v5.3 robot config with the v5.4 profile (same body, assets, PD table, stand pose, parameters)."""
    from ..common.integration import apply_metadata
    robot = _v53.robot_config()
    robot.human_model_profile = PROFILE_ID
    robot.human_model_parameters = human_model_parameters()
    if _off(DIAG_K8_ENV):                       # diagnostic: the policy's PD target range of v5.2 (pd_action_table is read by make_pd_action_config)
        import torch
        table, names = pd_table(), robot.kinematic_info.dof_names
        robot.pd_action_table = {k: torch.deg2rad(torch.tensor([table[n][f"{k}_deg"] for n in names], dtype=torch.float32)) for k in ("offset", "scale")}
    apply_metadata(robot)
    return robot
