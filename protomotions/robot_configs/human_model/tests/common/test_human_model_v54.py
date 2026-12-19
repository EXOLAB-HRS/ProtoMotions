"""human_model_v5.4 (2026-12-17, version number approved by the user 2026-12-17): v5.3 + K10 short-range damper on the knee.

K10 (common/dynamics.HumanJointModel.short_range_torque), per DOF and physics substep dt, joint velocity qd (raw DOF order / sign):
    z_trial = z + qd dt;  z_new = clip(z_trial, -z_max, +z_max);  tau_sr = -b_short (z_new - z) / dt;  z = z_new
State z [envs, DOF], 0 at start and after reset(env_ids). R_Knee_y / L_Knee_y: b_short 1.45 N m s/rad (Zhang 1998 relaxed 1.85
minus the existing 0.40), z_max 2.25 deg (calibrated: human-plant-v2 output/261217/e01_hm53_teacher_walk_check
evaluation/screening/knee_short_range_damper_sweep.json); every other DOF 0 (element absent).
Reference: class SRD of e01 scripts/knee_short_range_damper_proto.py (copied verbatim below), float64, number for number.
Record: human-plant-v2 output/261217/e02_hm54_knee_short_range (data/v54_decisions.json)."""
import json
import math
from pathlib import Path

import pytest
import torch

from protomotions.robot_configs.base import ControlType
from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
from protomotions.robot_configs.human_model.common.profile import load_profile, validate_profile
from protomotions.robot_configs.human_model.common.series_elastic import build as build_see
from protomotions.robot_configs.human_model.human_model_v5_3 import build_assets as B53, model_config as M53
from protomotions.robot_configs.human_model.human_model_v5_4 import build_assets as B54, model_config as M54
from protomotions.robot_configs.human_model.registry import get_model

from test_human_model_v53 import FakeSim, _gains, _implicit, _q, _set_vic   # noqa: E402 (same directory, pytest rootdir sys.path)

KNEES = ("L_Knee_y", "R_Knee_y")
B_SHORT, WINDOW_DEG = 1.45, 2.25          # task specification 2026-12-17 (do not change)
DT = 1.0 / 240.0                          # training physics substep
CAP = 30.0                                # profile numerics damping_force_cap_nm (v5.3 = v5.4)


class SRD:
    """Reference implementation, verbatim from e01 scripts/knee_short_range_damper_proto.py."""
    def __init__(s, b, zmax): s.b, s.zmax, s.z = b, zmax, 0.0
    def step(s, omega, dt):
        zt = s.z + omega * dt; zn = min(max(zt, -s.zmax), s.zmax); zd = (zn - s.z) / dt; s.z = zn
        return -s.b * zd


def _model(mc, *, see=True, envs=1, dtype=torch.float64, profile=None):
    par = mc.human_model_parameters(); see_cfg = par.pop("series_elastic")
    prof = profile if profile is not None else load_profile(mc.PROFILE_ID)
    names = list(prof["joints"])
    m = HumanJointModel(prof, names, "cpu", dtype, **par)
    if see:
        m.see = build_see(see_cfg, names, envs, "cpu", dtype)
    return m, names


def _v54_without_k10():
    """v5.4 profile with the K10 fields removed (switch off in the profile)."""
    prof = json.loads(json.dumps(load_profile("human_model_v5_4")))
    for row in prof["joints"].values():
        row.pop("short_range_damping_nms_per_rad", None); row.pop("short_range_window_deg", None)
        row["evidence"].pop("short_range", None)
    return prof


def _v54_zero_k10():
    prof = json.loads(json.dumps(load_profile("human_model_v5_4")))
    for n in KNEES:
        prof["joints"][n]["short_range_damping_nms_per_rad"] = 0.0
    return prof


# ---------------------------------------------------------------- the element vs the reference SRD (float64)
def _element(envs=1, dtype=torch.float64):
    m, names = _model(M54, see=False, envs=envs, dtype=dtype)
    return m, names, [names.index(n) for n in KNEES]


def test_element_matches_reference_number_for_number():
    gen = torch.Generator().manual_seed(1217)
    envs, steps = 6, 2000
    m, names, ks = _element(envs)
    refs = [[SRD(B_SHORT, math.radians(WINDOW_DEG)) for _ in ks] for _ in range(envs)]
    # knee velocities: slow (inside the window for long), fast (slides), reversals; all |tau| below the damping cap
    t = torch.arange(steps, dtype=torch.float64) * DT
    amp = torch.tensor([0.05, 0.3, 1.0, 3.0, 8.0, 12.0], dtype=torch.float64)[:, None, None]
    freq = 0.5 + 4.0 * torch.rand(envs, 1, len(ks), dtype=torch.float64, generator=gen)
    noise = 0.2 * torch.randn(envs, steps, len(ks), dtype=torch.float64, generator=gen)
    w = amp * torch.sin(2 * math.pi * freq * t[None, :, None]) + noise * amp
    for step in range(steps):
        qd = 2.0 * torch.randn(envs, len(names), dtype=torch.float64, generator=gen)
        qd[:, ks] = w[:, step]
        tau = m.short_range_torque(qd, DT)
        for e in range(envs):
            for c, k in enumerate(ks):
                expect = refs[e][c].step(float(qd[e, k]), DT)
                assert float(tau[e, k]) == expect, (step, e, k)
                assert float(m.short_range_z[e, k]) == refs[e][c].z
        others = torch.ones(len(names), dtype=torch.bool); others[ks] = False
        assert bool((tau[:, others] == 0).all()) and bool((m.short_range_z[:, others] == 0).all())
    assert float(w.abs().max()) * B_SHORT < CAP


def test_inside_window_is_viscous_then_slides():
    m, names, ks = _element()
    k = ks[1]
    zmax = math.radians(WINDOW_DEG)
    w = 0.5                                                           # rad/s: zmax / (w dt) = 18.85 substeps inside
    n_inside = math.floor(zmax / (w * DT))
    qd = torch.zeros(1, len(names), dtype=torch.float64); qd[0, k] = w
    taus = [float(m.short_range_torque(qd, DT)[0, k]) for _ in range(40)]
    for i in range(n_inside):
        assert taus[i] == pytest.approx(-B_SHORT * w, rel=1e-12)       # tau = -b qd while the bristle follows
    assert -B_SHORT * w < taus[n_inside] < 0                            # partial step reaching the edge
    assert all(x == 0 for x in taus[n_inside + 1:])                     # travelled more than z_max: slides, tau = 0
    assert float(m.short_range_z[0, k]) == zmax
    # reversal: acts again over 2 z_max of travel
    qd[0, k] = -w
    taus = [float(m.short_range_torque(qd, DT)[0, k]) for _ in range(60)]
    n_back = math.floor(2 * zmax / (w * DT))
    for i in range(n_back):
        assert taus[i] == pytest.approx(B_SHORT * w, rel=1e-9)
    assert 0 < taus[n_back] < B_SHORT * w and all(x == 0 for x in taus[n_back + 1:])
    assert float(m.short_range_z[0, k]) == -zmax
    travel = sum(x for x in taus) / (B_SHORT * w) * w * DT              # sum tau dt / b = travel of the bristle
    assert travel == pytest.approx(2 * zmax, rel=1e-12)


def test_energy_dissipated_over_half_swing():
    """From a slid state (z = +z_max) a half sine swing qd = -W sin(pi t / T): the element dissipates b int qd^2 dt until the
    bristle has travelled 2 z_max, closed form b W^2 (t1/2 - T sin(2 pi t1 / T) / (4 pi)), (W T / pi)(1 - cos(pi t1 / T)) = 2 z_max.
    Every substep: tau qd <= 0 (never injects energy)."""
    zmax = math.radians(WINDOW_DEG)
    W, T = 3.0, 0.4
    t1 = T / math.pi * math.acos(1 - 2 * zmax * math.pi / (W * T))
    exact = B_SHORT * W ** 2 * (t1 / 2 - T * math.sin(2 * math.pi * t1 / T) / (4 * math.pi))
    for dt, rel in ((DT, 5e-2), (1e-5, 1e-3)):
        m, names, ks = _element()
        k = ks[1]
        qd = torch.zeros(1, len(names), dtype=torch.float64); qd[0, k] = 10.0
        for _ in range(int(zmax / (10.0 * dt)) + 2):                   # slide to +z_max
            m.short_range_torque(qd, dt)
        assert float(m.short_range_z[0, k]) == zmax
        work = 0.0
        for i in range(int(round(T / dt))):
            qd[0, k] = -W * math.sin(math.pi * (i + 0.5) * dt / T)
            tau = float(m.short_range_torque(qd, dt)[0, k])
            assert tau * float(qd[0, k]) <= 0
            work += tau * float(qd[0, k]) * dt
        assert -work == pytest.approx(exact, rel=rel)
        assert float(m.short_range_z[0, k]) == -zmax


def test_reset_zeroes_state_and_envs_independent():
    gen = torch.Generator().manual_seed(5)
    envs = 4
    m, names, ks = _element(envs)
    singles = [_element(1)[0] for _ in range(envs)]
    for step in range(300):
        qd = 1.5 * torch.randn(envs, len(names), dtype=torch.float64, generator=gen)
        if step == 150:
            m.reset(torch.tensor([1, 3]))
            singles[1].reset(); singles[3].reset()
            assert bool((m.short_range_z[[1, 3]] == 0).all()) and bool((m.short_range_z[[0, 2]][:, ks] != 0).any())
        tau = m.short_range_torque(qd, DT)
        for e in range(envs):
            assert torch.equal(tau[e:e + 1], singles[e].short_range_torque(qd[e:e + 1], DT))
    m.reset()
    assert bool((m.short_range_z == 0).all())


def test_damping_cap_applies_to_the_element_separately():
    """Decision (data/v54_decisions.json): tau_sr is clipped at the profile damping_force_cap_nm on its own (the existing viscous
    and limit-damping terms keep their own clip, byte-identical). |tau_sr| <= min(b |qd|, cap); equal to SRD below the cap."""
    m, names, ks = _element()
    k = ks[0]
    qd = torch.zeros(1, len(names), dtype=torch.float64); qd[0, k] = 25.0      # b qd = 36.25 > 30, but the window limits travel
    tau = float(m.short_range_torque(qd, 1e-4)[0, k])                          # 25 rad/s * 1e-4 s = 0.14 deg < window
    assert tau == -CAP
    m.reset()
    qd[0, k] = 20.0
    ref = SRD(B_SHORT, math.radians(WINDOW_DEG)).step(20.0, 1e-4)
    assert float(m.short_range_torque(qd, 1e-4)[0, k]) == ref and abs(ref) < CAP


# ---------------------------------------------------------------- profile / parameters
def test_only_knees_have_nonzero_parameters_left_equals_right():
    m, names = _model(M54, see=False)
    nz = [names[i] for i in range(len(names)) if float(m.short_range_b[i]) != 0 or float(m.short_range_zmax[i]) != 0]
    assert sorted(nz) == sorted(KNEES)
    for n in KNEES:
        i = names.index(n)
        assert float(m.short_range_b[i]) == B_SHORT and float(m.short_range_zmax[i]) == math.radians(WINDOW_DEG)
    prof = load_profile("human_model_v5_4")
    assert prof["joints"]["L_Knee_y"]["short_range_damping_nms_per_rad"] == prof["joints"]["R_Knee_y"]["short_range_damping_nms_per_rad"]
    assert prof["joints"]["L_Knee_y"]["short_range_window_deg"] == prof["joints"]["R_Knee_y"]["short_range_window_deg"] == WINDOW_DEG
    assert all(prof["joints"][n]["evidence"]["short_range"] == "ZHANG1998_WARTENBERG_HMV54_K10" for n in KNEES)
    assert "ZHANG1998_WARTENBERG_HMV54_K10" in prof["sources"]
    assert m.has_short_range and m.short_range_b.shape == (len(names),) and m.short_range_zmax.shape == (len(names),)
    assert B_SHORT == pytest.approx(1.85 - prof["joints"]["R_Knee_y"]["damping_nms_per_rad"], abs=1e-12)


def test_older_profiles_have_zero_element():
    for pid in ("human_model_v5_0", "human_model_v5_1", "human_model_v5_2", "human_model_v5_3"):
        prof = load_profile(pid); names = list(prof["joints"])
        m = HumanJointModel(prof, names, "cpu", torch.float64)
        assert not m.has_short_range and bool((m.short_range_b == 0).all()) and bool((m.short_range_zmax == 0).all())


def test_profile_validation_of_new_fields():
    for b, w in ((-1.0, 2.0), (1.0, 0.0), (float("nan"), 2.0), (1.0, -2.0), (1.0, float("inf"))):
        prof = json.loads(json.dumps(load_profile("human_model_v5_4")))
        prof["joints"]["R_Knee_y"]["short_range_damping_nms_per_rad"] = b
        prof["joints"]["R_Knee_y"]["short_range_window_deg"] = w
        with pytest.raises(ValueError):
            validate_profile(prof)


def test_profile_equals_v53_apart_from_k10():
    v53, v54 = load_profile("human_model_v5_3"), load_profile("human_model_v5_4")
    assert set(v54) - set(v53) == {"short_range_damper"}
    for k in v53:
        if k not in ("id", "description", "sources", "joints"):
            assert v54[k] == v53[k], k
    assert {k: v for k, v in v54["sources"].items() if k != "ZHANG1998_WARTENBERG_HMV54_K10"} == v53["sources"]
    for n, row in v53["joints"].items():
        r = dict(v54["joints"][n]); ev = dict(r["evidence"])
        if n in KNEES:
            r.pop("short_range_damping_nms_per_rad"); r.pop("short_range_window_deg"); ev.pop("short_range")
        r["evidence"] = ev
        assert r == row, n
    assert M54.human_model_parameters() == M53.human_model_parameters()


def test_k10_switch_off_gives_v53_profile(monkeypatch):
    monkeypatch.setattr(M54, "K10_KNEE_SHORT_RANGE_DAMPER", False)
    v53 = json.loads((B54.HERE / B54.INPUTS["profile_v53"]).read_text())
    v54 = B54.derive_profile(v53)
    assert set(v54) == set(v53)
    for k in v53:
        if k not in ("id", "description"):
            assert v54[k] == v53[k], k


# ---------------------------------------------------------------- off = v5.3 bit for bit
def _random_state(m, names, envs, gen, dtype):
    lo, hi = m.lower.double(), m.upper.double()
    q = lo + (hi - lo) * torch.rand(envs, len(names), dtype=torch.float64, generator=gen)
    qd = 3 * torch.randn(envs, len(names), dtype=torch.float64, generator=gen)
    cmd = q + 0.6 * torch.randn(envs, len(names), dtype=torch.float64, generator=gen)
    return q.to(dtype), qd.to(dtype), cmd.to(dtype)


@pytest.mark.parametrize("variant", ["fields_removed", "parameters_zero"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("vic", [False, True])
def test_k10_off_is_v53_bit_for_bit(variant, dtype, vic):
    envs = 8
    gen = torch.Generator().manual_seed(17)
    prof = _v54_without_k10() if variant == "fields_removed" else _v54_zero_k10()
    m53, names = _model(M53, envs=envs, dtype=dtype); m54, _ = _model(M54, envs=envs, dtype=dtype, profile=prof)
    g53, _ = _model(M53, envs=envs, dtype=dtype); g54, _ = _model(M54, envs=envs, dtype=dtype, profile=prof)
    assert not m54.has_short_range and m53.command_lag_s == m54.command_lag_s and m54.see.cap_semi_implicit
    assert torch.equal(m53.backend_limit, m54.backend_limit)
    kp, kd = _gains(names, dtype)
    sims = [FakeSim(names, kp, kd, envs=envs, dtype=dtype) for _ in range(4)]
    if vic:
        for s in sims:
            _set_vic(s, envs, len(names), dtype)
    for step in range(40):                                   # K7 lag, K9 SEE and K8 states evolve in every model
        if step == 20:
            for mm in (m53, m54, g53, g54):
                mm.reset(torch.tensor([1, 4]))
        q, qd, cmd = _random_state(m53, names, envs, gen, dtype)
        for s in sims:
            s.q, s.qd = q.clone(), qd.clone()
        a, b = _implicit(m53, sims[0], cmd), _implicit(m54, sims[1], cmd)
        for k in a:
            assert torch.equal(a[k], b[k]), (step, k)
        for attr in ("human_requested_torques", "human_active_torques", "human_passive_torques", "human_elastic_torques",
                     "human_damping_torques", "human_applied_torques", "human_negative_caps", "human_positive_caps", "human_lag_command"):
            assert torch.equal(getattr(sims[0], attr), getattr(sims[1], attr)), (step, attr)
        ga, gb = _graph_vic(g53, sims[2], cmd, vic), _graph_vic(g54, sims[3], cmd, vic)
        for k in ga:
            assert torch.equal(ga[k], gb[k]), (step, "graph", k)
    # explicit path (no SEE)
    e53, _ = _model(M53, see=False, envs=envs, dtype=dtype); e54, _ = _model(M54, see=False, envs=envs, dtype=dtype, profile=prof)
    for step in range(5):
        q, qd, cmd = _random_state(e53, names, envs, gen, dtype)
        for s in sims[:2]:
            s.q, s.qd, s._common_actions = q.clone(), qd.clone(), cmd.clone()
        e53.apply(sims[0]); e54.apply(sims[1])
        assert torch.equal(sims[0].torques, sims[1].torques) and torch.equal(sims[0].human_damping_torques, sims[1].human_damping_torques)


def _graph_vic(m, sim, command, vic):
    conv = sim.data_conversion
    m._graph_io = dict(q_sim=sim.q.clone(), qd_sim=sim.qd.clone(), command=command.clone(), p_gains=sim._common_p_gains,
                       d_gains=sim._common_d_gains, to_common=conv.dof_convert_to_common, to_sim=conv.dof_convert_to_sim,
                       dt=1.0 / sim.config.sim.fps)
    if vic:
        m._graph_io.update(ff_prior=sim.vic_ff_prior, ff_res_t=sim.vic_ff_res_target, ff_res=sim.vic_ff_res, ff_c=sim.vic_ff_coeff)
    return m._graph_body_implicit()


# ---------------------------------------------------------------- element on: paths and attribution
def _knee_trajectory(names, envs, steps, gen):
    """Knee velocities that enter the window, leave it (slide) and re-enter on reversal; other DOFs random, slow."""
    t = torch.arange(steps, dtype=torch.float64) * DT
    amp = torch.linspace(0.05, 4.0, envs, dtype=torch.float64)[:, None]
    ks = [names.index(n) for n in KNEES]
    out = []
    for i in range(steps):
        qd = 0.5 * torch.randn(envs, len(names), dtype=torch.float64, generator=gen)
        for c, k in enumerate(ks):
            qd[:, k] = amp[:, 0] * math.sin(2 * math.pi * (1.0 + 0.5 * c) * float(t[i]))
        out.append(qd)
    return out


@pytest.mark.parametrize("vic", [False, True])
def test_eager_and_graph_body_agree_with_element_on(vic):
    envs, steps = 8, 480
    gen = torch.Generator().manual_seed(3)
    me, names = _model(M54, envs=envs); mg, _ = _model(M54, envs=envs)
    kp, kd = _gains(names)
    se, sg = FakeSim(names, kp, kd, envs=envs), FakeSim(names, kp, kd, envs=envs)
    if vic:
        _set_vic(se, envs, len(names), torch.float64); _set_vic(sg, envs, len(names), torch.float64)
    q = _q(names, {"R_Knee_y": 30.0, "L_Knee_y": 30.0}, envs)
    ks = [names.index(n) for n in KNEES]
    inside = sliding = 0
    for i, qd in enumerate(_knee_trajectory(names, envs, steps, gen)):
        if i == 240:
            me.reset(torch.tensor([0, 5])); mg.reset(torch.tensor([0, 5]))
        cmd = q + 0.1 * torch.randn(envs, len(names), dtype=torch.float64, generator=gen)
        se.q, se.qd, sg.q, sg.qd = q.clone(), qd.clone(), q.clone(), qd.clone()
        z0 = None if me.short_range_z is None else me.short_range_z.clone()
        a = _implicit(me, se, cmd); g = _graph_vic(mg, sg, cmd, vic)
        assert torch.equal(a["cap"], g["cap_sim"]) and torch.equal(a["target"], g["command_sim"]) and torch.equal(a["effort"], g["torque_sim"])
        for k_e, k_g in (("human_damping_torques", "damping"), ("human_passive_torques", "passive"), ("human_active_torques", "active"),
                         ("human_applied_torques", "total"), ("human_elastic_torques", "elastic")):
            assert torch.equal(getattr(se, k_e), g[k_g]), (i, k_e)
        assert torch.equal(me.short_range_z, mg.short_range_z)
        if z0 is not None:
            moved = (me.short_range_z - z0)[:, ks]
            inside += int((moved != 0).sum()); sliding += int(((moved == 0) & (qd[:, ks] != 0)).sum())
        q = q + qd * DT
    assert inside > 100 and sliding > 100                      # the trajectory exercises both regimes


def test_damping_attribution_includes_element():
    """human_damping_torques of v5.4 = v5.4-without-K10 + tau_sr (SRD reference) on the knees; active / elastic unchanged; passive,
    applied and the explicit effort handed to PhysX change by exactly tau_sr."""
    envs, steps = 4, 240
    gen = torch.Generator().manual_seed(11)
    m_on, names = _model(M54, envs=envs); m_off, _ = _model(M54, envs=envs, profile=_v54_without_k10())
    kp, kd = _gains(names)
    s_on, s_off = FakeSim(names, kp, kd, envs=envs), FakeSim(names, kp, kd, envs=envs)
    ks = [names.index(n) for n in KNEES]
    refs = [[SRD(B_SHORT, math.radians(WINDOW_DEG)) for _ in ks] for _ in range(envs)]
    q = _q(names, {"R_Knee_y": 30.0, "L_Knee_y": 30.0}, envs)
    others = torch.ones(len(names), dtype=torch.bool); others[ks] = False
    for i, qd in enumerate(_knee_trajectory(names, envs, steps, gen)):
        cmd = q + 0.1 * torch.randn(envs, len(names), dtype=torch.float64, generator=gen)
        s_on.q, s_on.qd, s_off.q, s_off.qd = q.clone(), qd.clone(), q.clone(), qd.clone()
        a_on, a_off = _implicit(m_on, s_on, cmd), _implicit(m_off, s_off, cmd)
        tau = torch.tensor([[refs[e][c].step(float(qd[e, k]), DT) for c, k in enumerate(ks)] for e in range(envs)], dtype=torch.float64)
        assert torch.equal(s_on.human_active_torques, s_off.human_active_torques)
        assert torch.equal(s_on.human_elastic_torques, s_off.human_elastic_torques)
        assert torch.equal(s_on.human_requested_torques, s_off.human_requested_torques)
        assert torch.equal(a_on["cap"], a_off["cap"]) and torch.equal(a_on["target"], a_off["target"])
        for attr in ("human_damping_torques", "human_passive_torques", "human_applied_torques"):
            d = getattr(s_on, attr) - getattr(s_off, attr)
            assert torch.allclose(d[:, ks], tau, rtol=0, atol=1e-12), (i, attr)
            assert bool((d[:, others] == 0).all()), (i, attr)
        d = a_on["effort"] - a_off["effort"]
        assert torch.allclose(d[:, ks], tau, rtol=0, atol=1e-12) and bool((d[:, others] == 0).all())
        # damping term alone, closed form: viscous (capped) + limit damping (capped) + tau_sr
        assert torch.equal(s_on.human_damping_torques, m_off.damping_torque(qd, q) + _sr_of(m_on, tau, ks, envs, len(names)))
        q = q + qd * DT


def _sr_of(m, tau, ks, envs, n):
    out = torch.zeros(envs, n, dtype=torch.float64)
    out[:, ks] = tau
    return out


def test_explicit_path_includes_element():
    envs = 3
    gen = torch.Generator().manual_seed(2)
    m_on, names = _model(M54, see=False, envs=envs); m_off, _ = _model(M54, see=False, envs=envs, profile=_v54_without_k10())
    kp, kd = _gains(names)
    s_on, s_off = FakeSim(names, kp, kd, envs=envs), FakeSim(names, kp, kd, envs=envs)
    ks = [names.index(n) for n in KNEES]
    refs = [[SRD(B_SHORT, math.radians(WINDOW_DEG)) for _ in ks] for _ in range(envs)]
    for qd in _knee_trajectory(names, envs, 120, gen):
        q = _q(names, {"R_Knee_y": 30.0}, envs)
        for s in (s_on, s_off):
            s.q, s.qd, s._common_actions = q.clone(), qd.clone(), q + 0.05
        m_on.apply(s_on); m_off.apply(s_off)
        tau = torch.tensor([[refs[e][c].step(float(qd[e, k]), DT) for c, k in enumerate(ks)] for e in range(envs)], dtype=torch.float64)
        d = s_on.human_damping_torques - s_off.human_damping_torques
        assert torch.allclose(d[:, ks], tau, rtol=0, atol=1e-12)
        assert torch.allclose((s_on.torques - s_off.torques)[:, ks], tau, rtol=0, atol=1e-12)
        assert torch.equal(s_on.human_active_torques, s_off.human_active_torques)


def test_torques_api_stays_stateless():
    """HumanJointModel.torques (assays, validation tools) does not advance or apply the K10 state: only the simulator substep
    paths (apply / _apply_implicit / graph bodies) do."""
    m, names = _model(M54, see=False)
    q = torch.zeros(1, len(names), dtype=torch.float64); qd = torch.ones_like(q)
    m0, _ = _model(M54, see=False, profile=_v54_without_k10())
    for _ in range(3):
        a = m.torques(q, q, qd, dt=DT); b = m0.torques(q, q, qd, dt=DT)
        for x, y in zip(a, b):
            assert torch.equal(x, y)
    assert m.short_range_z is None


def test_backend_limit_accounts_for_element():
    m53, names = _model(M53, see=False); m54, _ = _model(M54, see=False)
    d = m54.backend_limit - m53.backend_limit
    for i, n in enumerate(names):
        assert float(d[i]) == (CAP if n in KNEES else 0.0), n


# ---------------------------------------------------------------- interface, registry, assets
def test_interface_registry_and_assets():
    r3, r4 = M53.robot_config(), M54.robot_config()
    assert r4.human_model_profile == "human_model_v5_4"
    assert r3.kinematic_info.dof_names == r4.kinematic_info.dof_names
    assert r3.kinematic_info.body_names == r4.kinematic_info.body_names
    for k in ("offset", "scale"):
        assert torch.equal(r3.pd_action_table[k], r4.pd_action_table[k])
    assert torch.equal(torch.as_tensor(r3.default_dof_pos), torch.as_tensor(r4.default_dof_pos))
    assert r3.default_root_height == r4.default_root_height and torch.equal(r3.default_root_rot, r4.default_root_rot)
    assert torch.equal(r3.kinematic_info.dof_limits_lower, r4.kinematic_info.dof_limits_lower)
    assert torch.equal(r3.kinematic_info.dof_limits_upper, r4.kinematic_info.dof_limits_upper)
    for n in r3.kinematic_info.dof_names:
        c3, c4 = r3.control.control_info[n], r4.control.control_info[n]
        assert (c3.stiffness, c3.damping, c3.effort_limit) == (c4.stiffness, c4.damping, c4.effort_limit), n
    assert r3.human_model_parameters == r4.human_model_parameters
    assert get_model("human_model_v5.4").profile_id == "human_model_v5_4"
    from protomotions.robot_configs.factory import robot_config
    assert robot_config("human_model_v5_4").human_model_profile == "human_model_v5_4"
    for kind in ("usd", "mjcf", "joint_map"):
        assert get_model("human_model_v5_4").asset_path(kind).resolve() == get_model("human_model_v5_3").asset_path(kind).resolve()
    from protomotions.robot_configs.human_model.common import integration as I
    for table in (I.USD_STACKS, I.PACK_KINEMATIC_MODEL):
        assert "human_model_v5_4" in table
    assert I.PACK_KINEMATIC_MODEL["human_model_v5_4"] == I.PACK_KINEMATIC_MODEL["human_model_v5_3"]
    assert "human_model_v5_4" in I.V3_PLANT_PROFILES
    from protomotions.robot_configs.human_model.human_model_v3.model_config import _configure_gains
    r = M54.robot_config()
    for n in r.kinematic_info.dof_names:
        r.control.control_info[n].stiffness = 1.0
    _configure_gains(r)                                     # what the stage-A recipe chain calls: must set the v5.3 table
    pd = M53.pd_table()
    assert all(r.control.control_info[n].stiffness == pd[n]["kp"] for n in r.kinematic_info.dof_names)


def test_manifest_assets_unchanged():
    man = B54.verify_manifest()
    m53 = json.loads((M53.HERE / "assets/build_manifest.json").read_text())
    for key in ("mjcf", "usd", "joint_map", "pd_table"):
        assert man["reused"][key]["sha256"] == m53["outputs"][key]["sha256"] == B54.PINNED[f"{key}_v53"], key
    assert man["asset_bytes_changed"] is False
    assert man["inputs"]["profile_v53"]["sha256"] == m53["outputs"]["profile"]["sha256"]


def test_build_assets_check():
    import subprocess, os, sys
    root = Path(__file__).resolve().parents[5]
    r = subprocess.run([sys.executable, "-m", "protomotions.robot_configs.human_model.human_model_v5_4.build_assets", "--check"],
                       cwd=root, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0 and "check ok" in r.stdout, r.stdout + r.stderr


def test_runtime_checks_reject_switch_profile_mismatch(monkeypatch):
    M54.runtime_checks()
    monkeypatch.setattr(M54, "K10_KNEE_SHORT_RANGE_DAMPER", False)
    with pytest.raises(ValueError):
        M54.runtime_checks()


def test_recipes_differ_from_v53_only_in_robot():
    root = Path(__file__).resolve().parents[5] / "examples/experiments/steering"
    for r in ("r2", "r3"):
        a = (root / f"mlp_human_model_v5_tc_walk33_v53_scratch_{r}.py").read_text().splitlines()
        b = (root / f"mlp_human_model_v5_tc_walk33_v54_scratch_{r}.py").read_text().splitlines()
        assert len(a) == len(b)
        doc_end = next(i for i in range(1, len(a)) if a[i].rstrip().endswith('"""'))     # docstring may differ, code must not
        assert b[doc_end].rstrip().endswith('"""')
        changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y and i > doc_end]
        assert [b[i] for i in changed] == ['ROBOT = "human_model_v5_4"'], (r, changed)


def test_explicit_stability_number_recorded():
    dec = M54.short_range_damper()
    st = dec["stability"]
    assert st["dt_s"] == DT and st["b_short_dt_over_I_eff"] < 0.5 and st["total_damping_dt_over_I_eff"] < 0.5
    assert st["b_short_dt_over_I_eff"] == pytest.approx(B_SHORT * DT / st["I_eff_kgm2"], rel=1e-12)


# ---------------------------------------------------------------------------------------------- teacher setting: command lag off (2026-12-18)
def test_teacher_setting_switches_the_command_lag_off_and_nothing_else(monkeypatch):
    """HC_HUMAN_COMMAND_LAG=0 (teacher training; user decision 2026-12-18: the teacher is trained without sensory or command delay):
    the K7 time constant is not passed to the plant, every other parameter (K9 ankle cap, passive terms, ankle tendon) is unchanged,
    and the default (variable unset) is the validated plant with the lag on."""
    monkeypatch.delenv(M54.COMMAND_LAG_ENV, raising=False)
    on = M54.human_model_parameters()
    assert M54.command_lag_enabled() is True and on["command_lag_s"] == pytest.approx(M53.command_lag()["time_constant_s"])
    for v in ("0", "false", "off"):
        monkeypatch.setenv(M54.COMMAND_LAG_ENV, v)
        off = M54.human_model_parameters()
        assert M54.command_lag_enabled() is False and "command_lag_s" not in off
        assert {k: v2 for k, v2 in on.items() if k != "command_lag_s"} == off
    monkeypatch.setenv(M54.COMMAND_LAG_ENV, "1")
    assert M54.human_model_parameters() == on


def test_teacher_setting_gives_a_plant_without_lag_but_with_the_knee_damper(monkeypatch):
    monkeypatch.setenv(M54.COMMAND_LAG_ENV, "0")
    par = M54.human_model_parameters(); par.pop("series_elastic", None)
    prof = load_profile(M54.PROFILE_ID); names = list(prof["joints"])
    hm = HumanJointModel(prof, names, "cpu", torch.float64, **par)
    assert hm.command_lag_s is None
    k = names.index("R_Knee_y")
    assert float(hm.short_range_b[k]) == pytest.approx(1.45) and float(hm.short_range_zmax[k]) == pytest.approx(math.radians(2.25))


# ---------------------------------------------------------------------------------------------- diagnostic switches (2026-12-19)
def test_diagnostic_switches_default_off_and_each_changes_one_thing(monkeypatch):
    """HC_HUMAN_DIAG_K8=0: the action table (PD target offset / scale) is the v5.2 table; HC_HUMAN_DIAG_K9=0: the ankle SEE cap is the
    v5.2 one (no cap_semi_implicit). Diagnostics for the walking-training failure of 2026-12-18; defaults leave v5.4 unchanged."""
    from protomotions.robot_configs.human_model.human_model_v5_2 import model_config as M52
    for k in (M54.COMMAND_LAG_ENV, M54.DIAG_K8_ENV, M54.DIAG_K9_ENV):
        monkeypatch.delenv(k, raising=False)
    base = M54.human_model_parameters()
    assert M54.pd_table() == M53.pd_table() and base["series_elastic"].get("cap_semi_implicit") is True and M54.diagnostic_note() == ""
    monkeypatch.setenv(M54.DIAG_K8_ENV, "0")
    assert M54.pd_table() == M52.pd_table() and M54.pd_table() != M53.pd_table() and M54.human_model_parameters() == base
    assert M54.pd_table()["R_Ankle_y"]["scale_deg"] == 74.4 and M53.pd_table()["R_Ankle_y"]["scale_deg"] == 139.0
    assert all(M54.pd_table()[n][g] == M53.pd_table()[n][g] for n in M53.pd_table() for g in ("kp", "kd", "offset_deg"))      # only the command range differs
    monkeypatch.delenv(M54.DIAG_K8_ENV); monkeypatch.setenv(M54.DIAG_K9_ENV, "0")
    off = M54.human_model_parameters()
    assert "cap_semi_implicit" not in off["series_elastic"] and M54.pd_table() == M53.pd_table()
    assert {k: v for k, v in off.items() if k != "series_elastic"} == {k: v for k, v in base.items() if k != "series_elastic"}
    assert "K9" in M54.diagnostic_note()
