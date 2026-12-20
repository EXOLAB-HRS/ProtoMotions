"""Candidate (2026-12-20, joint_val_v3 rule D7 / row I3s): active short-range stiffness of the ankle SEE, run-time switch
HC_HUMAN_ANKLE_ACTIVE_STIFFNESS=1 on human_model_v5_4 (default off = joint_plant_v5.4 unchanged; no version number).

Law (common/series_elastic.SeriesElasticAnkle, key "active_short_range_stiffness" of the SEE config), per SEE joint and substep dt:
    z_new = clip(z + qd dt, -w, +w)               bristle displacement (rad), 0 at start / reset
    F_c   = static force of channel c at the anchor q - z_new under this substep's command (tonic force, N m, >= 0)
    K_a   = sum_c alpha_c F_c ;  tau_a = -K_a z_new   added to the SEE joint torque, attributed separately (srs_torque)
alpha_PF 12.4, alpha_DF 9.11 (N m/rad per N m; Hunter & Kearney 1982 Table 1, per-subject means), w 0.045 rad (half of the
0.09 rad peak-to-peak perturbation the slopes were measured with)."""
import math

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


def _pair(monkeypatch, n=1):
    off, on = _cfg(monkeypatch, False), _cfg(monkeypatch, True)
    names = ["A"]
    mk = lambda c: SeriesElasticAnkle(dict(c, joints=["A"]), names, n, "cpu", DT64)   # noqa: E731
    return mk(off), mk(on), on["active_short_range_stiffness"]


def _col(x, n=1):
    return torch.full((n, 1), float(x), dtype=DT64)


# ------------------------------------------------------------------------------------------------ switch
def test_switch_off_is_v54_unchanged(monkeypatch):
    """Unset, "0", "false", "off": the parameters are exactly those of joint_plant_v5.4 (no new key anywhere)."""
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
    assert full == base                                                    # nothing else changes
    assert "CANDIDATE" in M54.diagnostic_note()
    src = M54.ANKLE_ACTIVE_STIFFNESS_SOURCE
    # slopes are the per-subject means of the printed table, and the means the paper states in its text (9.1, 12.4)
    pf, df = (sum(src["per_subject"][k]) / len(src["per_subject"][k]) for k in ("GS", "TA"))
    assert blk["slope_per_rad"] == {"PF": pytest.approx(pf, abs=0), "DF": pytest.approx(df, abs=0)}
    assert round(pf, 1) == src["text_mean"]["GS"] and round(df, 1) == src["text_mean"]["TA"]
    assert blk["window_rad"] == pytest.approx(src["perturbation_peak_to_peak_rad"] / 2, abs=0)


# ------------------------------------------------------------------------------------------------ law
def _drive(see, q, qd, tgt, kp=80.0, kd=8.0, cap=200.0):
    return see.substep(_col(q), _col(qd), _col(tgt), _col(kp), _col(kd), _col(0.0), _col(cap), _col(cap), DT)


@pytest.mark.parametrize("side", [+1.0, -1.0])     # +: plantarflexion (PF channel), -: dorsiflexion (DF channel)
def test_added_torque_is_minus_k_z_and_ce_state_unchanged(monkeypatch, side):
    """Same inputs with the switch off / on: the CE / tendon state is identical and the joint torques differ by exactly
    tau_a = -K_a z, K_a = sum_c alpha_c F_c (tonic force at the anchor q - z); the added torque is reported on its own."""
    off, on, blk = _pair(monkeypatch)
    g = torch.Generator().manual_seed(3)
    q, tgt = 0.0, side * 0.3                           # holds a sizeable torque toward side
    for k in range(400):
        qd = 0.0 if k < 120 else float(0.6 * torch.randn((), generator=g, dtype=DT64))
        q = q + qd * DT
        t_off = _drive(off, q, qd, tgt); t_on = _drive(on, q, qd, tgt)
        for c in off.channels:
            assert torch.equal(off.force[c], on.force[c]) and torch.equal(off.phi[c], on.phi[c]) and torch.equal(off.D[c], on.D[c])
        anchor = _col(q) - on.srs_z
        K = sum(blk["slope_per_rad"][c] * on.tonic_force(c, anchor, _col(tgt), _col(80.0), _col(0.0), _col(200.0)) for c in on.channels)
        assert torch.allclose(on.srs_stiffness, K, rtol=0, atol=1e-9)
        assert torch.allclose(t_on - t_off, -K * on.srs_z, rtol=0, atol=1e-9)
        assert torch.allclose(on.srs_torque, t_on - t_off, rtol=0, atol=1e-12)
        assert (on.srs_z.abs() <= blk["window_rad"] + 1e-15).all()
    act = "PF" if side > 0 else "DF"
    assert float(on.srs_stiffness) > 0 and float(on.force[act]) > 1.0


@pytest.mark.parametrize("kp", [0.0, 80.0])
def test_zero_mean_torque_adds_nothing(monkeypatch, kp):
    """Relaxed (kp 0) or a drive whose command sits at the anchor (zero mean torque, the drive answering the displacement
    only): the tonic force is 0, so no added torque at any displacement inside the window and the zero-torque stiffness is
    the switch-off one (the CE forces themselves are not used)."""
    off, on, _ = _pair(monkeypatch)
    q = 0.0
    for k in range(400):
        qd = 0.5 * math.cos(k / 10)
        q += qd * DT
        t_off = _drive(off, q, qd, 0.0, kp=kp); t_on = _drive(on, q, qd, 0.0, kp=kp)
        assert float((t_on - t_off).abs().max()) <= 1e-12 and float(on.srs_torque.abs().max()) <= 1e-12
    if kp:
        assert max(float(off.force[c]) for c in off.channels) > 0.1    # the drive did answer the displacement


@pytest.mark.parametrize("side,chan", [(+1.0, "PF"), (-1.0, "DF")])
def test_stiffness_rises_with_held_torque_at_the_sourced_slope(monkeypatch, side, chan):
    """Joint held at a fixed command so the active channel holds torque F; a displacement x inside the window adds exactly
    -alpha_c F x on top of the switch-off torque: the added stiffness per N m of held torque is alpha_c, on both sides."""
    _, _, blk = _pair(monkeypatch)
    added = []
    for tgt in (0.1, 0.2, 0.4):
        off, on, _ = _pair(monkeypatch)
        for _ in range(480):                             # settle at q = 0
            _drive(off, 0.0, 0.0, side * tgt); _drive(on, 0.0, 0.0, side * tgt)
        F = float(on.force[chan])
        assert F > 1.0 and all(float(on.force[c]) == 0.0 for c in on.channels if c != chan)
        x = -side * 0.02                                  # one step stretch of the active side, inside the window
        t_off = _drive(off, x, x / DT, side * tgt); t_on = _drive(on, x, x / DT, side * tgt)
        added.append((F, -float(t_on - t_off) / x))
    for F, k_add in added:
        assert k_add == pytest.approx(blk["slope_per_rad"][chan] * F, rel=1e-9)
    assert added[0][0] < added[1][0] < added[2][0] and added[0][1] < added[1][1] < added[2][1]


def test_window_slides_and_bounds_the_torque(monkeypatch):
    """Beyond +-w the bristle slides: |tau_a| <= K_a w and tau_a opposes the last motion (dissipative while sliding)."""
    _, on, blk = _pair(monkeypatch)
    w = blk["window_rad"]; q = 0.0
    for _ in range(240):
        _drive(on, q, 0.0, -0.3)
    for _ in range(200):                                  # move at 1 rad/s toward + for 0.83 s (>> w), stretching the DF side
        qd = 1.0; q += qd * DT
        _drive(on, q, qd, -0.3)
        assert float(on.srs_torque.abs()) <= float(on.srs_stiffness) * w * (1 + 1e-12)
    assert float(on.srs_z) == pytest.approx(w) and float(on.srs_torque) < 0 and float(on.srs_stiffness) > 0


def test_reset_and_state_dict(monkeypatch):
    off, on, _ = _pair(monkeypatch)
    assert set(off.state_dict()) == {f"{k}_{c}" for k in ("phi", "phid", "D", "force") for c in off.channels} | {"fresh"}
    for _ in range(10):
        _drive(on, 0.01, 0.5, -0.3)
    s = on.state_dict(); assert "srs_z" in s and float(s["srs_z"].abs()) > 0
    z0 = on.srs_z.clone(); _drive(on, 0.02, 0.5, -0.3); on.load_state_dict(s)
    assert torch.equal(on.srs_z, z0)
    on.reset(); _drive(on, 0.0, 0.0, -0.3)
    assert float(on.srs_z.abs()) == 0.0                  # fresh: z restarts at 0 (no velocity this step)


def test_stability_guard_caps_the_added_stiffness(monkeypatch):
    """check_explicit_stability sets the numerical guard K_a <= safety I (2 fps)^2 - k_tendon (the existing tendon bound)."""
    _, on, _ = _pair(monkeypatch)
    from types import SimpleNamespace
    check_explicit_stability(on, {"A": SimpleNamespace(armature=0.02)}, 240.0)
    kmax = 0.5 * 0.02 * (2 * 240.0) ** 2 - max(ch.k_nm_per_rad for ch in on.channels.values())
    assert on.srs_kmax == pytest.approx(kmax)
    for _ in range(240):
        _drive(on, 0.0, 0.0, 3.0, kp=500.0, cap=400.0)    # 400 N m: alpha a would exceed the guard
    _drive(on, 0.01, 0.01 / DT, 3.0, kp=500.0, cap=400.0)
    assert float(on.srs_stiffness) == pytest.approx(kmax)


def test_build_through_v54_parameters(monkeypatch):
    on = _cfg(monkeypatch, True)
    see = build(on, ["L_Ankle_y", "R_Ankle_y", "X"], 2, "cpu", DT64)
    assert see.srs is not None and see.srs_torque_full.shape == (2, 3)


# ------------------------------------------------------------------------------------------------ plant paths
@pytest.mark.parametrize("graph", [False, True])
def test_implicit_paths_carry_the_term_as_active_effort(monkeypatch, graph):
    """HumanJointModel implicit substep (eager, and the CUDA-graph body run eagerly on CPU), right ankle held under a
    dorsiflexor command and moved: switch on minus switch off = srs_torque at R_Ankle_y in the active torque and in the explicit
    effort handed to PhysX, nothing at any other DOF; the term is recorded on its own (human_see_srs_torques, eager path)."""
    from test_human_model_v53 import FakeSim, _gains, _graph_implicit, _implicit, _model   # noqa: E402
    runs = {}
    for on in (False, True):
        if on:
            monkeypatch.setenv(ENV, "1")
        else:
            monkeypatch.delenv(ENV, raising=False)
        m, names = _model(M54)
        kp, kd = _gains(names); sim = FakeSim(names, kp, kd)
        a = names.index("R_Ankle_y"); cmd = torch.zeros(1, len(names), dtype=DT64); cmd[0, a] = -0.4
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
    a = runs[True][1].names.index("R_Ankle_y")
    da = on[-1][0] - off[-1][0]; de = on[-1][1] - off[-1][1]
    assert float(da[0, a]) != 0.0 and torch.allclose(da[0, a], m_on.see.srs_torque_full[0, a], rtol=0, atol=1e-12)
    assert torch.allclose(de, da, rtol=0, atol=1e-12)
    others = [i for i in range(da.shape[1]) if i != a]
    assert float(da[0, others].abs().max()) == 0.0
    if not graph:
        assert torch.equal(sim_on.human_see_srs_torques, m_on.see.srs_torque_full)
    assert not hasattr(runs[False][2], "human_see_srs_torques")
