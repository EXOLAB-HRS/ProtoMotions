"""human_model_v5.0 passive torque / strength terms (M2 spec 2026-12-09, e05 candidate/passive_v5_0.py; numbers unchanged).

Angles are v5.0 raw DOFs in the D2 anatomical zero: hip flexion = -Hip_y, knee flexion = +Knee_y, dorsiflexion = -Ankle_y
(both sides), so the literature angles go in without an offset. Torque = -dE/dq, E = sum energy_scale * exp(sum a q + offset).

1. Silder 2007 terms: gains / offsets = Table 4 means (read), amplitudes = the v3.3 fit to digitized Silder figures (v4.2 set,
   unchanged numbers). v4.2 evaluated them at the old model zero (hip ~9.4, knee ~5.2, ankle ~6.2 deg off). Left out as in
   v4.2: KF (amplitude 0 in that fit) and GAS (late-swing knee too stiff, v3.4 note). KF_SILDER is an ablation, off.
2. Knee hyperextension stop: tau = 1.5 exp(h ln(66.7) / 10 deg) N m flexion, h = hyperextension in deg: 1.5 at 0, 12.2 at 5,
   55.5 at 8.6, 100 at 10; the solver force cap (200 N m) is met at 11.7, before the 12 deg hard limit. ENGINEERING CHOICE.
   Low end agrees with Anderson 2007 Table 3 knee passive extrapolated past its 0 deg end (young M 9.3 / F 12.7 at 5 deg);
   the steep end is set by the load cases in scripts/s3_checks.py, not by a measurement.
3. LIMIT_DAMPING: OpenSim example knee limit 0.25 N m s/deg = 14.32 N m s/rad, now faded in from 3 to 7 deg of
   hyperextension (v4.2: full within 0.5 deg of a straight knee).
4. ACTIVE_STRENGTH_SCALE multiplies the Anderson 2007 curves; scale = target peak / curve peak (v3.6 divided by the old
   static table value instead, so the applied peaks were 235 / 47 / 137 N m, not the intended 200 / 34 / 150).
"""
import math

STOP_NM_AT_0, STOP_NM_AT_REF, STOP_REF_DEG = 1.5, 100.0, 10.0
_A = math.log(STOP_NM_AT_REF / STOP_NM_AT_0) / math.radians(STOP_REF_DEG)          # 24.06 /rad
_HF, _HE, _KE, _PF, _RF, _HAM = (0.27021890141876864, 0.5013994187122799, 0.45454918016133317, 0.3128992464747118,
                                 0.03787263165320276, 0.2445145632560857)        # J, v3.3 fit


def _t(name, coeff, offset, energy, source="SILDER2007"):
    return {"name": name, "coeff_per_rad": coeff, "offset": offset, "energy_scale_j": energy, "source": source}


def _side(s):
    h, k, a = f"{s}_Hip_y", f"{s}_Knee_y", f"{s}_Ankle_y"
    return [
        _t(f"{s}_hip_flexor", {h: 5.1}, 1.7357299411083604, _HF),
        _t(f"{s}_hip_extensor", {h: -2.0}, -0.9529497715889039, _HE),
        _t(f"{s}_knee_extensor", {k: 3.5}, -6.224716777237777, _KE),
        _t(f"{s}_plantarflexor", {a: -4.9}, 0.2907718533822553, _PF),
        _t(f"{s}_rectus_femoris", {h: 3.1, k: 1.9}, 1.3201670462085109, _RF),
        _t(f"{s}_hamstrings", {h: -5.1, k: -3.9}, -2.7415631890326924, _HAM),
        _t(f"{s}_knee_hyperextension_stop", {k: -_A}, math.log(STOP_NM_AT_0), 1.0 / _A, "HMV50_M2_ENGINEERING"),
    ]


PASSIVE_EXPONENTIALS = _side("L") + _side("R")
KF_SILDER = [_t(f"{s}_knee_flexor", {f"{s}_Knee_y": -5.8}, 1.2957324366805902, 1 / 5.8) for s in "LR"]   # ablation only

LIMIT_DAMPING = {f"{s}_Knee_y": {"theta0_deg": -3.0, "side": "lower", "damping_nms_per_rad": 14.3239, "ramp_deg": 4.0}
                 for s in "LR"}

# Anderson curve peaks at 63.31 kg x 1.7157 m (equal-sex mean of the two curves at its best angle), N m, and the targets
CURVE_PEAK_NM = {"Hip_y": (127.727, 180.803), "Knee_y": (170.922, 88.868), "Ankle_y": (31.889, 106.018)}              # [negative, positive]
TARGET_PEAK_NM = {"Knee_y": (200.0, None), "Ankle_y": (34.0, 150.0)}        # KE, DF, PF; None = curve as published
ACTIVE_STRENGTH_SCALE = {f"{s}_{j}": [1.0 if t is None else t / c for t, c in zip(TARGET_PEAK_NM[j], CURVE_PEAK_NM[j])]
                         for s in "LR" for j in TARGET_PEAK_NM}


def passive_exponentials():
    from copy import deepcopy
    return deepcopy(PASSIVE_EXPONENTIALS)


def limit_damping():
    from copy import deepcopy
    return deepcopy(LIMIT_DAMPING)
