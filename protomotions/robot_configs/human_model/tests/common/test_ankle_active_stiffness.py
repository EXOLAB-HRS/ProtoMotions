"""Candidate (2026-12-20, joint_val_v3 rule D7 / row I3s): active short-range stiffness of the ankle SEE, run-time switch
HC_HUMAN_ANKLE_ACTIVE_STIFFNESS=1 on human_model_v5_4 (default off = joint_plant_v5.4 unchanged; no version number).

Law, revision 2 (common/series_elastic.SeriesElasticAnkle, key "active_short_range_stiffness"), per SEE joint and substep k:
    z_k   = clip(r z_{k-1} + (q_k - q_{k-1}), -w, +w),  r = exp(-dt / tau_r)     (z = 0 on a fresh step)
    F_c   = static force of channel c with the joint at the anchor q_k - z_k under this substep's command (tonic force)
    K_k   = min(sum_c alpha_c F_c, k_guard)
    tau_a = clip(tau_see - K_k z_k, -cap_neg, +cap_pos) - tau_see   (CE + element respect the strength cap jointly)
    muscle power += tau_a qd  (booked in ce_power_full; srs_power on its own)
Sources: Hunter & Kearney 1982 J Biomech 15:747 (slopes, 0.09 rad p-p perturbation, PRBS 510 points at 200 Hz); alpha_c
calibrated so the plant's TOTAL slope on the joint_val_v3 I7 bench (Hunter's conditions) equals Hunter's mean."""
import math
from types import SimpleNamespace

import pytest
import torch

from protomotions.robot_configs.human_model.common.series_elastic import SeriesElasticAnkle, build, check_explicit_stability
from protomotions.robot_configs.human_model.human_model_v5_4 import model_config as M54

DT64 = torch.float64
DT = 1.0 / 240.0
ENV = "HC_HUMAN_ANKLE_ACTIVE_STIFFNESS"


def _cfg(monkeypatch, on):
    if on:
        monkeypatch.setenv(ENV, "1")
    else:
        monkeypatch.delenv(ENV, raising=False)
    return M54.human_model_parameters()["series_elastic"]


def _pair(monkeypatch, n=1, joints=("A",)):
    off, on = _cfg(monkeypatch, False), _cfg(monkeypatch, True)
    names = list(joints)
    mk = lambda c: SeriesElasticAnkle(dict(c, joints=names), names, n, "cpu", DT64)   # noqa: E731
    return mk(off), mk(on), on["active_short_range_stiffness"]


def _col(x, n=1):
    return torch.full((n, 1), float(x), dtype=DT64)


def _drive(see, q, qd, tgt, kp=80.0, kd=8.0, cap=200.0, cap_neg=None):
    neg = cap if cap_neg is None else cap_neg
    return see.substep(_col(q), _col(qd), _col(tgt), _col(kp), _col(kd), _col(0.0), _col(neg), _col(cap), DT)


def _settle(sees, tgt, n=480, **kw):
    for _ in range(n):
        for s in sees:
            _drive(s, 0.0, 0.0, tgt, **kw)


# ------------------------------------------------------------------------------------------------ switch and record
def test_switch_off_is_v54_unchanged(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    base = M54.human_model_parameters()
    assert "active_short_range_stiffness" not in base["series_elastic"] and M54.diagnostic_note() == ""
    for v in ("0", "false", "off"):
        monkeypatch.setenv(ENV, v)
        assert M54.human_model_parameters() == base and M54.diagnostic_note() == ""


def test_switch_on_adds_only_the_sourced_block(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    base = M54.human_model_parameters()
    on = _cfg(monkeypatch, True)
    blk = on.pop("active_short_range_stiffness")
    assert on == base["series_elastic"]
    full = M54.human_model_parameters(); full["series_elastic"].pop("active_short_range_stiffness")
    assert full == base and "CANDIDATE" in M54.diagnostic_note()
    src, cal = M54.ANKLE_ACTIVE_STIFFNESS_SOURCE, M54.ANKLE_ACTIVE_STIFFNESS_CALIBRATION
    # the target slopes are the per-subject means of the printed table, which round to the means stated in the text
    for k, c in (("GS", "PF"), ("TA", "DF")):
        mean = sum(src["per_subject"][k]) / len(src["per_subject"][k])
        assert round(mean, 1) == src["text_mean"][k] and cal["target_total_slope_per_rad"][c] == pytest.approx(mean, abs=0)
        assert blk["slope_per_rad"][c] == cal["alpha_per_rad"][c]
        # the record: the calibrated alpha gives the target total slope on the I7 bench, within the solver tolerance it states
        assert abs(cal["achieved_total_slope_per_rad"][c] - mean) <= cal["solver_tolerance_per_rad"]
    assert blk["window_rad"] == pytest.approx(src["perturbation_peak_to_peak_rad"] / 2, abs=0)
    period = src["prbs_points"] / src["prbs_rate_hz"]
    assert blk["relax_time_constant_s"] == pytest.approx(period / (2 * math.pi), abs=0)


# ------------------------------------------------------------------------------------------------ law (behaviour)
@pytest.mark.parametrize("side,chan", [(+1.0, "PF"), (-1.0, "DF")])
def test_held_torque_stiffness_and_decay_after_a_step(monkeypatch, side, chan):
    """Hold torque F toward side, step the joint by x (inside the window, stretching the active side) and hold it there: the
    added torque right after the step is -alpha_c F x (F = the torque held BEFORE the step, from the switch-off run), and
    while the joint stays put it decays as r^n (no latched offset). CE / tendon state identical to the switch-off run."""
    off, on, blk = _pair(monkeypatch)
    _settle((off, on), side * 0.2)
    F = float(off.force[chan]); assert F > 1.0
    x = -side * 0.02
    r = math.exp(-DT / blk["relax_time_constant_s"])
    for n in range(200):
        t_off = _drive(off, x, x / DT if n == 0 else 0.0, side * 0.2); t_on = _drive(on, x, x / DT if n == 0 else 0.0, side * 0.2)
        for c in off.channels:
            assert torch.equal(off.force[c], on.force[c]) and torch.equal(off.D[c], on.D[c]) and torch.equal(off.phi[c], on.phi[c])
        if n == 0:
            assert -float(t_on - t_off) / x == pytest.approx(blk["slope_per_rad"][chan] * F, rel=1e-9)
        # the anchor q - z drifts toward x as z relaxes; K follows the force held at the anchor, the torque stays -K z
        assert float(on.srs_z) == pytest.approx(x * r ** n, rel=1e-9)
        assert float(t_on - t_off) == pytest.approx(-float(on.srs_stiffness) * x * r ** n, rel=1e-9, abs=1e-15)
    assert abs(float(on.srs_torque)) < abs(blk["slope_per_rad"][chan] * F * x) * r ** 150


@pytest.mark.parametrize("side,chan", [(+1.0, "PF"), (-1.0, "DF")])
def test_added_stiffness_rises_with_held_torque(monkeypatch, side, chan):
    _, _, blk = _pair(monkeypatch)
    pts = []
    for tgt in (0.1, 0.2, 0.4):
        off, on, _ = _pair(monkeypatch)
        _settle((off, on), side * tgt)
        F = float(off.force[chan]); x = -side * 0.01
        d = float(_drive(on, x, x / DT, side * tgt) - _drive(off, x, x / DT, side * tgt))
        pts.append((F, -d / x))
    for F, k in pts:
        assert k == pytest.approx(blk["slope_per_rad"][chan] * F, rel=1e-9)
    assert pts[0][0] < pts[1][0] < pts[2][0] and pts[0][1] < pts[1][1] < pts[2][1]


def test_relaxed_adds_nothing_and_tracking_command_leak_is_bounded_and_decays(monkeypatch):
    """kp = 0 (relaxed): exactly no added torque. Command tracking the joint (tgt = q) with z != 0: the tonic force at the anchor
    is kp |z| (the drive does hold that torque about the anchor posture), so |tau_a| <= alpha kp z^2 <= alpha kp w^2; once the
    joint stops it decays with r^n like every other part of the term."""
    off, on, blk = _pair(monkeypatch)
    q = 0.0
    for k in range(300):
        qd = 0.5 * math.cos(k / 10); q += qd * DT
        assert float(_drive(on, q, qd, 0.0, kp=0.0) - _drive(off, q, qd, 0.0, kp=0.0)) == 0.0
    off, on, blk = _pair(monkeypatch)
    amax = max(blk["slope_per_rad"].values()); w = blk["window_rad"]; q = 0.0
    for k in range(300):
        qd = 0.8; q += qd * DT
        _drive(on, q, qd, q)
        z = float(on.srs_z)
        assert abs(float(on.srs_torque)) <= amax * 80.0 * z * z * (1 + 1e-12) <= amax * 80.0 * w * w * (1 + 1e-12)
    t0 = abs(float(on.srs_torque)); assert t0 > 0
    for _ in range(240):
        _drive(on, q, 0.0, q)
    assert abs(float(on.srs_torque)) < t0 * 0.2


def test_large_motion_then_rest_leaves_no_latched_torque(monkeypatch):
    """Slide far beyond the window under a held torque, then rest: the element torque decays (r^n), it is not a constant
    -K w offset; while sliding it opposes the motion (dissipative)."""
    off, on, blk = _pair(monkeypatch)
    _settle((off, on), -0.3)
    q, w = 0.0, blk["window_rad"]
    for _ in range(100):                                  # 1 rad/s toward + for 0.42 s: stretches the DF side, slides
        qd = 1.0; q += qd * DT
        _drive(on, q, qd, -0.3)
        assert float(on.srs_torque) * qd <= 0.0 and abs(float(on.srs_z)) <= w * (1 + 1e-15)
    assert float(on.srs_z) == pytest.approx(w)
    t_slide = abs(float(on.srs_torque))
    r = math.exp(-DT / blk["relax_time_constant_s"])
    for _ in range(480):
        _drive(on, q, 0.0, -0.3)
    assert float(on.srs_z) == pytest.approx(w * r ** 480, rel=1e-9) and abs(float(on.srs_torque)) < 0.2 * t_slide


@pytest.mark.parametrize("side", [+1.0, -1.0])
def test_ce_plus_element_respect_the_strength_cap(monkeypatch, side):
    """Command saturating the channel at its cap, joint stretched: total active torque (tendon + element) never exceeds the cap
    in either direction; below the cap the element acts in full."""
    off, on, _ = _pair(monkeypatch)
    cap = 30.0
    _settle((off, on), side * 3.0, cap=cap)
    q = 0.0
    for k in range(120):
        qd = -side * 0.5 * (1 + math.sin(k / 9)); q += qd * DT
        t_off = _drive(off, q, qd, side * 3.0, cap=cap); t_on = _drive(on, q, qd, side * 3.0, cap=cap)
        assert -cap - 1e-9 <= float(t_on) <= cap + 1e-9
        assert torch.allclose(on.srs_torque, t_on - t_off, rtol=0, atol=1e-12)
    assert float(off.force["PF" if side > 0 else "DF"]) == pytest.approx(cap, rel=1e-6)   # at the cap: the element is clipped away
    assert abs(float(on.srs_torque)) <= 1e-9 or abs(float(t_on)) == pytest.approx(cap)


def test_power_is_booked_as_muscle_power(monkeypatch):
    """ce_power_full gains exactly tau_a qd (srs_power); the CE part is unchanged."""
    off, on, _ = _pair(monkeypatch)
    _settle((off, on), 0.2)
    q = 0.0
    for k in range(200):
        qd = 0.6 * math.sin(k / 6); q += qd * DT
        _drive(off, q, qd, 0.2); _drive(on, q, qd, 0.2)
        assert torch.allclose(on.srs_power, on.srs_torque * qd, rtol=0, atol=1e-15)
        assert torch.allclose(on.ce_power_full - off.ce_power_full, on.srs_power, rtol=0, atol=1e-12)


def test_energy_from_a_stiffness_drop_is_bounded(monkeypatch):
    """K is re-evaluated from the command each substep. Stretch by x with tonic force F1, drop the command (F2 < F1), return to
    the start: the net work the element does on the joint is <= 1/2 (K1 - K2) x^2 + 1/2 K1 sum(dq^2), K1 / K2 the largest /
    smallest stiffness on the way (the second term is the explicit-coupling discretisation of any spring). The bound is the
    documented worst case of re-evaluating K; the work is booked as muscle work (srs_power)."""
    gaps = {}
    for drop in (False, True):
        _, on, _ = _pair(monkeypatch)
        _settle((on,), 0.3)
        q, work, sdq2, x, n = 0.0, 0.0, 0.0, -0.02, 20
        Ks = []
        for k in range(2 * n):
            tgt = 0.3 if (k < n or not drop) else 0.1
            dq = x / n if k < n else -x / n
            _drive(on, q, dq / DT, tgt); Ks.append(float(on.srs_stiffness))
            work += float(on.srs_torque) * dq; sdq2 += dq * dq; q += dq
        K1, K2 = max(Ks), min(Ks)
        gaps[drop] = K1 - K2
        assert work <= (0.5 * K1 * sdq2 + 0.5 * (K1 - K2) * x * x) * (1 + 1e-9)
    assert gaps[True] > 2 * gaps[False]                  # the drop case does exercise a large stiffness change


def test_reset_and_state_dict(monkeypatch):
    off, on, _ = _pair(monkeypatch)
    assert set(off.state_dict()) == {f"{k}_{c}" for k in ("phi", "phid", "D", "force") for c in off.channels} | {"fresh"}
    for k in range(10):
        _drive(on, 0.01 * k, 0.5, -0.3)
    s = on.state_dict(); assert {"srs_z", "srs_q"} <= set(s) and float(s["srs_z"].abs()) > 0
    z0 = on.srs_z.clone(); _drive(on, 0.2, 0.5, -0.3); on.load_state_dict(s)
    assert torch.equal(on.srs_z, z0)
    on.reset(); _drive(on, 0.3, 0.0, -0.3)
    assert float(on.srs_z.abs()) == 0.0                  # fresh: z restarts at 0 and the anchor at the joint


def test_stability_guard_caps_the_added_stiffness(monkeypatch):
    _, on, _ = _pair(monkeypatch)
    check_explicit_stability(on, {"A": SimpleNamespace(armature=0.02)}, 240.0)
    kmax = 0.5 * 0.02 * (2 * 240.0) ** 2 - max(ch.k_nm_per_rad for ch in on.channels.values())
    assert on.srs_kmax == pytest.approx(kmax)
    _settle((on,), 3.0, kp=500.0, cap=400.0)
    _drive(on, -0.01, -0.01 / DT, 3.0, kp=500.0, cap=400.0)
    assert float(on.srs_stiffness) == pytest.approx(kmax)


def test_left_and_right_ankles_are_independent(monkeypatch):
    """Both ankles in one group (as v5.4): moving only L_Ankle_y under a held torque gives the element torque on L only, equal
    to the single-joint result."""
    names = ["L_Ankle_y", "R_Ankle_y"]
    cfg = _cfg(monkeypatch, True)
    two = build(cfg, names, 1, "cpu", DT64)
    one = SeriesElasticAnkle(dict(cfg, joints=["A"]), ["A"], 1, "cpu", DT64)
    z2 = lambda v: torch.tensor([[v, 0.0]], dtype=DT64)   # noqa: E731
    c2 = lambda v: torch.tensor([[v, v]], dtype=DT64)     # noqa: E731
    for k in range(600):
        q = 0.0 if k < 480 else 0.01; qd = 0.01 / DT if k == 480 else 0.0
        t2 = two.substep(z2(q), z2(qd), c2(0.2), c2(80.0), c2(8.0), c2(0.0), c2(200.0), c2(200.0), DT)
        t1 = _drive(one, q, qd, 0.2)
        assert float(t2[0, 0]) == pytest.approx(float(t1), rel=1e-12, abs=1e-12)
    assert float(two.srs_torque[0, 0]) != 0.0 and float(two.srs_torque[0, 1]) == 0.0
    assert float(two.srs_torque_full[0, 0]) == float(two.srs_torque[0, 0])


# ------------------------------------------------------------------------------------------------ plant paths
@pytest.mark.parametrize("graph", [False, True])
def test_implicit_paths_carry_the_term_as_active_effort(monkeypatch, graph):
    """HumanJointModel implicit substep (eager, and the CUDA-graph body run eagerly on CPU), both ankles held under a dorsiflexor
    command, only the LEFT one moved: switch on minus switch off = srs_torque at L_Ankle_y in the active torque and in the explicit
    effort handed to PhysX, nothing at any other DOF; recorded on its own (human_see_srs_torques, eager path)."""
    from test_human_model_v53 import FakeSim, _gains, _graph_implicit, _implicit, _model   # noqa: E402
    runs = {}
    for on in (False, True):
        if on:
            monkeypatch.setenv(ENV, "1")
        else:
            monkeypatch.delenv(ENV, raising=False)
        m, names = _model(M54)
        kp, kd = _gains(names); sim = FakeSim(names, kp, kd)
        a, b = names.index("L_Ankle_y"), names.index("R_Ankle_y")
        cmd = torch.zeros(1, len(names), dtype=DT64); cmd[0, a] = cmd[0, b] = -0.4
        out = []
        for k in range(300):
            sim.qd.zero_(); sim.qd[0, a] = 0.0 if k < 200 else 0.3 * math.sin(k / 7)
            sim.q[0, a] += float(sim.qd[0, a]) * DT
            if graph:
                o = _graph_implicit(m, sim, cmd); out.append((o["active"].clone(), o["torque_sim"].clone()))
            else:
                o = _implicit(m, sim, cmd); out.append((sim.human_active_torques.clone(), o["effort"].clone()))
        runs[on] = (out, m, sim)
    (off, _, _), (on, m_on, sim_on) = runs[False], runs[True]
    a = m_on.names.index("L_Ankle_y")
    da = on[-1][0] - off[-1][0]; de = on[-1][1] - off[-1][1]
    assert float(da[0, a]) != 0.0 and torch.allclose(da[0, a], m_on.see.srs_torque_full[0, a], rtol=0, atol=1e-12)
    assert torch.allclose(de, da, rtol=0, atol=1e-12)
    others = [i for i in range(da.shape[1]) if i != a]
    assert float(da[0, others].abs().max()) == 0.0
    if not graph:
        assert torch.equal(sim_on.human_see_srs_torques, m_on.see.srs_torque_full)
    assert not hasattr(runs[False][2], "human_see_srs_torques")
