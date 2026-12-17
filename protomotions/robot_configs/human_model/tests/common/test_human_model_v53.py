"""human_model_v5.3 (2026-12-16): v5.2 + K7 referent-command lag (HumanJointModel.filter_command) + K8 command range reaches
the strength cap (pd_v5_3.json scale_deg) + K9 semi-implicit SEE strength cap (series_elastic cap_semi_implicit).

Off (command_lag_s None / K7 switches False) = v5.2 exactly; isometric step at the Salvaggio 2026 posture gives RTDpeak = 1857.6
N m/s; first-order shape; instantaneous stiffness kp under a perturbation; reset; every force path calls the same filter; L / R;
assets. Record: human-plant-v2 output/261216/e06_val_strengthen_hm53 (data/v53_decisions.json)."""
import json
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from protomotions.robot_configs.base import ControlType
from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
from protomotions.robot_configs.human_model.common.integration import selected_model_parameters
from protomotions.robot_configs.human_model.common.profile import load_profile
from protomotions.robot_configs.human_model.common.series_elastic import build as build_see
from protomotions.robot_configs.human_model.human_model_v5_2 import model_config as M52
from protomotions.robot_configs.human_model.human_model_v5_3 import build_assets as B53, model_config as M53
from protomotions.robot_configs.human_model.registry import get_model

K8_DOFS = [f"{s}_{d}" for s in "LR" for d in ("Ankle_y", "Subtalar_x", "Toe_y")]
RTD = 1857.6                       # Salvaggio 2026 Table 1 mean voluntary RTDpeak (N m/s)
POSTURE = {"R_Knee_y": 95.0, "R_Hip_y": -80.0, "L_Knee_y": 95.0, "L_Hip_y": -80.0}     # knee 85 / hip 100 deg on the 180 scale


def _model(mc, *, see=True, lag="profile", dtype=torch.float64, envs=1, k9=None):
    par = mc.human_model_parameters(); see_cfg = par.pop("series_elastic")
    if k9 is not None:                                   # K9 semi-implicit SEE cap: None = the resource's own setting
        see_cfg = dict(see_cfg, cap_semi_implicit=k9)
    if lag != "profile":
        par.pop("command_lag_s", None)
        if lag is not None:
            par["command_lag_s"] = lag
    prof = load_profile(mc.PROFILE_ID); names = list(prof["joints"])
    m = HumanJointModel(prof, names, "cpu", dtype, **par)
    if see:
        m.see = build_see(see_cfg, names, envs, "cpu", dtype)
    return m, names


def _gains(names, dtype=torch.float64):
    pd = M53.pd_table()
    return (torch.tensor([pd[n]["kp"] for n in names], dtype=dtype), torch.tensor([pd[n]["kd"] for n in names], dtype=dtype))


class FakeSim:
    """Just the attributes HumanJointModel.apply / _apply_implicit read (common order = sim order)."""
    def __init__(self, names, kp, kd, fps=240.0, envs=1, dtype=torch.float64):
        n = len(names)
        self._common_p_gains, self._common_d_gains = kp, kd
        self.q = torch.zeros(envs, n, dtype=dtype); self.qd = torch.zeros(envs, n, dtype=dtype)
        self._common_actions = torch.zeros(envs, n, dtype=dtype)
        self.config = SimpleNamespace(sim=SimpleNamespace(fps=fps))
        perm = torch.arange(n)
        self.data_conversion = SimpleNamespace(dof_convert_to_sim=perm, dof_convert_to_common=perm)
        self._domain_randomization = None
        self.robot_config = SimpleNamespace(control=SimpleNamespace(control_type=ControlType.PROPORTIONAL))
        self.written = None

    def _get_simulator_dof_state(self):
        return SimpleNamespace(convert_to_common=lambda conv: SimpleNamespace(dof_pos=self.q.clone(), dof_vel=self.qd.clone()))

    def _apply_simulator_torques(self, t):
        self.torques = t.clone()


def _implicit(m, sim, command):
    """One eager implicit substep; returns (drive cap, drive target, explicit effort) handed to PhysX."""
    out = {}
    m._write_implicit = lambda s, cap, cmd, ff: out.update(cap=cap.clone(), target=cmd.clone(), effort=ff.clone())
    m._apply_implicit(sim, command, ControlType.PROPORTIONAL)
    return out


def _graph_implicit(m, sim, command):
    """The CUDA-graph body run eagerly on CPU with the same static-buffer layout as _apply_graphed."""
    conv = sim.data_conversion
    m._graph_io = dict(q_sim=sim.q.clone(), qd_sim=sim.qd.clone(), command=command.clone(), p_gains=sim._common_p_gains,
                       d_gains=sim._common_d_gains, to_common=conv.dof_convert_to_common, to_sim=conv.dof_convert_to_sim,
                       dt=1.0 / sim.config.sim.fps)
    return m._graph_body_implicit()


def _q(names, deg, envs=1):
    q = torch.zeros(envs, len(names), dtype=torch.float64)
    for k, v in deg.items():
        q[:, names.index(k)] = math.radians(v)
    return q


# ---------------------------------------------------------------- off = v5.2
def test_lag_off_is_v52_byte_identical():
    torch.manual_seed(0)
    m52, names = _model(M52, envs=4)
    m53, names53 = _model(M53, lag=None, envs=4, k9=False)
    assert names == names53 and m53.command_lag_s is None
    kp, kd = _gains(names)
    s52, s53 = FakeSim(names, kp, kd, envs=4), FakeSim(names, kp, kd, envs=4)
    lo, hi = m52.lower, m52.upper
    for step in range(40):                                   # random states, SEE state evolving in both
        q = lo + (hi - lo) * torch.rand(4, len(names), dtype=torch.float64)
        qd = 3 * torch.randn(4, len(names), dtype=torch.float64)
        cmd = q + 0.6 * torch.randn(4, len(names), dtype=torch.float64)
        for s in (s52, s53):
            s.q, s.qd = q.clone(), qd.clone()
        a, b = _implicit(m52, s52, cmd), _implicit(m53, s53, cmd)
        for k in a:
            assert torch.equal(a[k], b[k]), (step, k)
        for attr in ("human_requested_torques", "human_active_torques", "human_passive_torques", "human_applied_torques"):
            assert torch.equal(getattr(s52, attr), getattr(s53, attr)), attr
        ga, gb = _graph_implicit(m52, s52, cmd), _graph_implicit(m53, s53, cmd)
        for k in ga:
            assert torch.equal(ga[k], gb[k]), (step, "graph", k)
    # explicit path (no SEE: it needs the implicit path)
    e52, _ = _model(M52, see=False, envs=4); e53, _ = _model(M53, see=False, lag=None, envs=4)
    q = lo + (hi - lo) * torch.rand(4, len(names), dtype=torch.float64)
    for s in (s52, s53):
        s.q, s.qd, s._common_actions = q.clone(), torch.randn_like(q), q + 0.5
    s53.qd = s52.qd.clone()
    e52.apply(s52); e53.apply(s53)
    assert torch.equal(s52.torques, s53.torques)


def test_k7_switch_off_gives_v52_parameters_and_profile(monkeypatch):
    monkeypatch.setattr(M53, "K7_COMMAND_LAG", False)
    monkeypatch.setattr(M53, "K9_SEE_CAP_SEMI_IMPLICIT", False)
    assert M53.human_model_parameters() == M52.human_model_parameters()
    monkeypatch.setattr(B53, "K7_COMMAND_LAG", False)
    v52 = json.loads((B53.HERE / B53.INPUTS["profile_v52"]).read_text())
    v53 = B53.derive_profile(v52)
    assert set(v53) == set(v52)
    for k in v52:
        if k not in ("id", "description"):
            assert v53[k] == v52[k], k


def test_profile_and_parameters_on():
    v52 = json.loads((B53.HERE / B53.INPUTS["profile_v52"]).read_text())
    v53 = load_profile("human_model_v5_3")
    assert set(v53) - set(v52) == {"command_lag"}
    for k in v52:
        if k not in ("id", "description", "sources"):
            assert v53[k] == v52[k], k
    assert {k: v for k, v in v53["sources"].items() if k not in ("SALVAGGIO2026_HMV53_K7", "KATZ1939_HMV53_K9")} == v52["sources"]
    par = M53.human_model_parameters()
    assert par.pop("command_lag_s") == v53["command_lag"]["time_constant_s"]
    assert par["series_elastic"].pop("cap_semi_implicit") is True
    assert par == M52.human_model_parameters()
    rc = M53.robot_config()
    assert selected_model_parameters(rc)["command_lag_s"] == v53["command_lag"]["time_constant_s"]


# ---------------------------------------------------------------- calibration
SALVAGGIO = {"impulse_0_50ms": (0.418, 0.207), "impulse_0_100ms": (3.685, 1.111), "impulse_0_150ms": (9.091, 2.619),
             "rtd_peak": (1857.6, 636.9), "time_of_rtd_peak": (0.054, 0.013)}   # PMC13326521 Table 1 / Results (mean, SD)


def _salvaggio_cost(cap, T):
    """Independent of build_assets: closed-form 2-stage response, residual / SD, summed squares."""
    imp = lambda t: cap * (t - 2 * T + (2 * T + t) * math.exp(-t / T))   # noqa: E731
    model = {"impulse_0_50ms": imp(0.05), "impulse_0_100ms": imp(0.10), "impulse_0_150ms": imp(0.15),
             "rtd_peak": cap / (math.e * T), "time_of_rtd_peak": T}
    return sum(((model[k] - m) / s) ** 2 for k, (m, s) in SALVAGGIO.items()), model


def test_time_constant_fit_on_salvaggio():
    lag = load_profile("human_model_v5_3")["command_lag"]
    cap = B53.knee_extension_cap_nm(load_profile("human_model_v5_3"))
    T = lag["time_constant_s"]
    assert cap == lag["calibration"]["cap_nm"] and lag["stages"] == 2 and 160 < cap < 180
    grid = [0.001 * i for i in range(5, 500)]                                # unimodal: one minimum on a 1 ms grid
    costs = [_salvaggio_cost(cap, x)[0] for x in grid]
    i = min(range(len(grid)), key=costs.__getitem__)
    assert all(costs[j] >= costs[j + 1] for j in range(i)) and all(costs[j] <= costs[j + 1] for j in range(i, len(grid) - 1))
    c0 = _salvaggio_cost(cap, T)[0]
    assert c0 <= _salvaggio_cost(cap, T * (1 + 1e-6))[0] and c0 <= _salvaggio_cost(cap, T * (1 - 1e-6))[0]
    model = _salvaggio_cost(cap, T)[1]
    for k, v in lag["calibration"]["fitted_exposed"].items():
        assert v["model"] == pytest.approx(model[k], rel=1e-12)
        assert v["z"] == pytest.approx((model[k] - SALVAGGIO[k][0]) / SALVAGGIO[k][1], rel=1e-12)
    assert B53.CALIBRATION_POSTURE_RAW_DEG == {"R_Knee_y": 95.0, "R_Hip_y": -80.0}
    m, names = _model(M53, see=False)
    assert m.command_lag_s == T and m.command_lag_stages == 2
    for hip in (0.0, -80.0, 20.0):                                          # assumption (c): hip / other DOFs do not change it
        q = _q(names, {"R_Knee_y": 95.0, "R_Hip_y": hip, "R_Ankle_y": 10.0, "Torso_y": 5.0})
        assert float(m.strength_caps(q, torch.zeros_like(q))[0][0, names.index("R_Knee_y")]) == pytest.approx(cap, rel=1e-12)


def _step_trace(fps, n_steps, side="R"):
    """Isometric maximal knee-extension step from rest at the Salvaggio posture; active knee torque per substep (N m)."""
    m, names = _model(M53)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd, fps=fps)
    sim.q = _q(names, POSTURE)
    k = names.index(f"{side}_Knee_y")
    command = sim.q.clone()                                  # relaxed: command = q (zero active torque)
    _implicit(m, sim, command)
    command = command.clone(); command[0, k] -= 10.0         # maximal extension command (far beyond the cap)
    out = []
    for _ in range(n_steps):
        _implicit(m, sim, command)
        out.append(float(sim.human_active_torques[0, k]))
    cap = float(sim.human_negative_caps[0, k])
    return torch.tensor(out, dtype=torch.float64), cap, m.command_lag_s


def test_isometric_step_matches_closed_form():
    """Simulated isometric maximal step (implicit path, 2048 Hz = Salvaggio sampling) vs the closed form used in the fit."""
    fps = 2048.0
    trace, cap, T = _step_trace(fps, 2048)
    torque = torch.cat([torch.zeros(1, dtype=torch.float64), -trace])       # extension torque magnitude, t = 0, 1/fps, ...
    t = torch.arange(len(torque), dtype=torch.float64) / fps
    exact = cap * (1 - (1 + t / T) * torch.exp(-t / T))
    assert float((torque - exact).abs().max()) < 1e-9 * cap                 # exact zero-order-hold cascade
    slope = torque.diff() * fps
    k = int(slope.argmax())
    assert float(slope.max()) == pytest.approx(cap / (math.e * T), rel=0.01) and abs((k + 0.5) / fps - T) <= 1 / fps
    fitted = load_profile("human_model_v5_3")["command_lag"]["calibration"]["fitted_exposed"]
    for t_end, key in ((0.05, "impulse_0_50ms"), (0.10, "impulse_0_100ms"), (0.15, "impulse_0_150ms")):
        n = int(t_end * fps)                                                 # samples up to t_end, then the remaining part
        tail = t_end - n / fps
        imp = float(torch.trapz(torque[:n + 1], dx=1 / fps)) + tail * float(torque[n])
        assert imp == pytest.approx(fitted[key]["model"], rel=0.01)
    assert float(torque.max()) <= cap * (1 + 1e-12) and bool((torque.diff() >= 0).all())   # monotone, no overshoot


def test_two_stage_shape():
    _, cap, T = _step_trace(2048.0, 1)
    fps = 100.0 / T                                          # exactly 100 substeps per T
    trace, cap, _ = _step_trace(fps, 300)
    frac = -trace / cap
    assert float(frac[99]) == pytest.approx(1 - 2 / math.e, rel=1e-9)      # 26.4 % at t = T
    assert float(frac[199]) == pytest.approx(1 - 3 / math.e ** 2, rel=1e-9)


def test_left_right_symmetric():
    r, cap_r, _ = _step_trace(240.0, 120, "R")
    l, cap_l, _ = _step_trace(240.0, 120, "L")
    assert cap_r == cap_l and torch.equal(r, l)


# ---------------------------------------------------------------- stiffness, reset
def test_instantaneous_stiffness_under_perturbation():
    m, names = _model(M53)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd)
    k = names.index("R_Knee_y")
    sim.q = _q(names, {"R_Knee_y": 40.0})
    command = sim.q.clone(); command[0, k] += 0.3            # unsaturated: kp 0.3 = 29.8 N m < flexion cap
    for _ in range(5):
        _implicit(m, sim, command)
    tau0 = sim.human_requested_torques[0, k].clone()
    assert float(tau0) == pytest.approx(float(kp[k]) * 0.3, rel=1e-12)     # fresh start: c_f = command, no lag transient
    dq, dqd = 0.02, 0.5
    sim.q[0, k] += dq; sim.qd[0, k] += dqd
    _implicit(m, sim, command)
    d_tau = float(sim.human_requested_torques[0, k] - tau0)
    assert d_tau == pytest.approx(-float(kp[k]) * dq - float(kd[k]) * dqd, rel=1e-12)    # kp, kd act at once (as v5.2)


START_DEG = {"R_Knee_y": 40.0, "R_Hip_y": -30.0, "R_Ankle_y": 0.0}


def _moving(dof, qd, sign, fps=240.0, hold_s=1.0, move_s=None):
    """Saturated command (q0 + 10 rad toward sign) held; 1 s isometric, then the joint moves at qd (rad/s) for move_s
    (default min(0.5 s, 1 rad / |qd|)). Returns active torque, cap toward sign, phase-2 start index."""
    m, names = _model(M53)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd, fps=fps)
    i = names.index(dof)
    sim.q = _q(names, START_DEG)
    command = sim.q.clone(); command[0, i] += 10.0 * sign
    n0 = int(hold_s * fps); n1 = n0 + int((move_s if move_s is not None else min(0.5, 1.0 / abs(qd))) * fps)
    tau, cap = [], []
    for k in range(n1):
        if k >= n0:
            sim.q[0, i] += qd / fps; sim.qd[0, i] = qd
        _implicit(m, sim, command)
        tau.append(float(sim.human_active_torques[0, i]))
        cap.append(float((sim.human_positive_caps if sign > 0 else sim.human_negative_caps)[0, i]))
    return torch.tensor(tau, dtype=torch.float64), torch.tensor(cap, dtype=torch.float64), n0


@pytest.mark.parametrize("dof", ("R_Knee_y", "R_Hip_y", "R_Ankle_y"))
@pytest.mark.parametrize("qd", (1.0, -1.0, 3.0, -3.0, 6.0, -6.0))
@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_saturated_command_holds_cap_while_moving(dof, qd, sign):
    """(b) saturated: torque stays at the cap toward the command whatever the joint motion (v5.2: cap-limited; v5.3 before
    this fix: a kp T qd deficit, e.g. knee +44.5 N m flexion under an extension command at -3 rad/s). Tolerance: 1e-9 x cap on
    joint DOFs over the whole motion (the riding filter is exact). Ankle: the CE sits behind the tendon; at the start of the
    motion (a velocity step) the CE velocity rings for ~0.1 s and the drive, built from the previous substep's CE velocity,
    is below the cap by up to 26 % (6 rad/s); the test runs 0.5 s and requires 1e-3 x cap over the last 0.2 s."""
    ankle = dof == "R_Ankle_y"
    tau, cap, n0 = _moving(dof, qd, sign, move_s=0.5 if ankle else None)
    assert bool((tau[n0:] * sign >= 0).all())                                # no sign flip
    rel = (tau[n0:] * sign - cap[n0:]).abs() / cap[n0:]
    if ankle:
        assert float(rel[-int(0.2 * 240):].max()) < 1e-3
    else:
        assert float(rel.max()) < 1e-9


def test_unsaturated_lag_on_command_only():
    """(a) unsaturated: c_f = the 2-stage filter of the command history (independent ZOH cascade), requested torque
    = kp (c_f - q) - kd qd with kp / kd at once, while the joint moves."""
    m, names = _model(M53)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd)
    i = names.index("R_Knee_y"); T = m.command_lag_s; dt = 1 / 240
    sim.q = _q(names, START_DEG)
    s1 = s2 = None
    for k in range(480):
        t = k * dt
        sim.q[0, i] = math.radians(40.0) + 0.3 * math.sin(2 * math.pi * t); sim.qd[0, i] = 0.6 * math.pi * math.cos(2 * math.pi * t)
        command = sim.q.clone(); command[0, i] = math.radians(40.0) + 0.2 * math.sin(2 * math.pi * 1.5 * t)
        _implicit(m, sim, command)
        u = float(command[0, i])
        if s1 is None:
            s1 = s2 = u
        else:
            x = dt / T; e = math.exp(-x)
            s2 = u + (s2 - u) * e + (s1 - u) * x * e; s1 = u + (s1 - u) * e
        c_f = float(m._lag_command[0, i])
        assert c_f == pytest.approx(s2, abs=1e-12)
        req = float(kp[i]) * (c_f - float(sim.q[0, i])) - float(kd[i]) * float(sim.qd[0, i])
        assert float(sim.human_requested_torques[0, i]) == pytest.approx(req, abs=1e-9)
        assert abs(req) < float(sim.human_positive_caps[0, i])                 # stayed unsaturated


def test_reversal_no_windup():
    """(d) saturated + converged, command reversed: the torque crosses zero when the 2-stage response from the + saturating
    target to the - one gets there (1 - (1 + x) e^-x = pos / (pos + neg)), i.e. no wind-up delay beyond the filter."""
    m, names = _model(M53)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd)
    i = names.index("R_Knee_y"); T = m.command_lag_s
    sim.q = _q(names, START_DEG)
    up = sim.q.clone(); up[0, i] += 10.0
    for _ in range(480):
        _implicit(m, sim, up)
    down = sim.q.clone(); down[0, i] -= 10.0
    taus = []
    for _ in range(120):
        _implicit(m, sim, down); taus.append(float(sim.human_active_torques[0, i]))
    pos, neg = float(sim.human_positive_caps[0, i]), float(sim.human_negative_caps[0, i])
    # torque = pos - (pos + neg) r(t), r = 2-stage response: zero when r = pos / (pos + neg)
    r = pos / (pos + neg)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if 1 - (1 + mid) * math.exp(-mid) < r else (lo, mid)
    k = next(n for n, v in enumerate(taus) if v < 0)
    assert abs((k + 1) / 240 - lo * T) <= 1 / 240 + 1e-12


def test_boundary_crossing_continuous():
    """(e) the joint moves through the saturation boundary of a fixed command: torque continuous (its largest substep change
    halves when the substep halves; a jump would not)."""
    def run(fps):
        m, names = _model(M53)
        kp, kd = _gains(names)
        sim = FakeSim(names, kp, kd, fps=fps)
        i = names.index("R_Knee_y")
        sim.q = _q(names, {"R_Knee_y": 10.0})
        command = sim.q.clone(); command[0, i] = math.radians(70.0)           # flexion command 60 deg ahead: saturated
        out, clip = [], []
        for k in range(int(1.5 * fps)):
            if k >= int(0.5 * fps):          # move toward it, velocity ramped 0 -> 1 rad/s over 0.2 s (continuous input)
                v = min(1.0, (k - int(0.5 * fps)) / (0.2 * fps)); sim.q[0, i] += v / fps; sim.qd[0, i] = v
            _implicit(m, sim, command); out.append(float(sim.human_active_torques[0, i])); clip.append(float(m._lag_clip[0, i]))
        return torch.tensor(out, dtype=torch.float64), clip
    a, clip = run(240.0); b, _ = run(480.0)
    assert clip[int(0.5 * 240)] == 1.0 and clip[-1] == 0.0                   # it did cross the boundary
    assert float(b.diff().abs().max()) < 0.7 * float(a.diff().abs().max())


def test_reset_restarts_at_first_command():
    m, names = _model(M53, envs=2)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd, envs=2)
    k = names.index("R_Knee_y")
    sim.q = _q(names, {"R_Knee_y": 40.0}, envs=2)
    a = sim.q.clone(); a[:, k] += 0.3
    for _ in range(3):
        _implicit(m, sim, a)
    b = sim.q.clone(); b[:, k] -= 0.2
    _implicit(m, sim, b)                                     # both envs mid-transition toward b
    s1, s2 = m._lag_stage1[1, k].item(), m._lag_command[1, k].item()
    m.reset(torch.tensor([0]))
    c = sim.q.clone(); c[:, k] += 0.1
    _implicit(m, sim, c)
    assert float(m._lag_command[0, k]) == pytest.approx(float(c[0, k]), rel=1e-12)       # env 0: starts at the new command
    x = 1 / 240 / m.command_lag_s; u = float(c[1, k])                       # env 1 filters on (2-stage ZOH, unsaturated)
    assert float(m._lag_command[1, k]) == pytest.approx(u + (s2 - u) * math.exp(-x) + (s1 - u) * x * math.exp(-x), rel=1e-12)
    m.reset()
    _implicit(m, sim, a)
    assert torch.equal(m._lag_command, a)
    # first substep after a reset = the v5.2 substep for an unsaturated command (no torque kick)
    m52, _ = _model(M52, envs=2)
    s52 = FakeSim(names, kp, kd, envs=2); s52.q = sim.q.clone()
    m.reset(); out53 = _implicit(m, sim, c); out52 = _implicit(m52, s52, c)
    assert torch.allclose(out53["target"], out52["target"], rtol=0, atol=1e-12)
    assert torch.allclose(sim.human_requested_torques, s52.human_requested_torques, rtol=0, atol=1e-9)


def test_saturation_preclip():
    m, names = _model(M53)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd)
    k = names.index("R_Knee_y")
    sim.q = _q(names, POSTURE)
    command = sim.q.clone(); command[0, k] -= 10.0
    out = _implicit(m, sim, command)                         # fresh: c_f = c_sat = q - cap / kp
    cap = float(sim.human_negative_caps[0, k])
    assert float(out["target"][0, k]) == pytest.approx(float(sim.q[0, k]) - cap / float(kp[k]), rel=1e-12)
    assert float(sim.human_requested_torques[0, k]) == pytest.approx(-cap, rel=1e-12)
    zero = torch.zeros_like(kp)                              # kp == 0: command passes through the pre-clip
    m2, _ = _model(M53)
    neg, pos, _ = m2.strength_caps(sim.q, sim.qd)
    assert torch.equal(m2.filter_command(command, sim.q, sim.qd, zero, kd, neg, pos, 1 / 240), command)


# ---------------------------------------------------------------- one code path
def test_every_path_calls_filter_command(monkeypatch):
    calls = []
    orig = HumanJointModel.filter_command

    def spy(self, *args):
        out = orig(self, *args)
        calls.append(out.clone())
        return out
    monkeypatch.setattr(HumanJointModel, "filter_command", spy)
    torch.manual_seed(1)
    ma, names = _model(M53, envs=2); mb, _ = _model(M53, envs=2)
    kp, kd = _gains(names)
    sa, sb = FakeSim(names, kp, kd, envs=2), FakeSim(names, kp, kd, envs=2)
    see_targets = []
    see_orig = mb.see.substep
    mb.see.substep = lambda q, qd, target, *r, **kw: (see_targets.append(target.clone()), see_orig(q, qd, target, *r, **kw))[1]
    for step in range(10):
        q = ma.lower + (ma.upper - ma.lower) * torch.rand(2, len(names), dtype=torch.float64)
        qd = torch.randn_like(q); cmd = q + torch.randn_like(q)
        sa.q, sa.qd, sb.q, sb.qd = q.clone(), qd.clone(), q.clone(), qd.clone()
        n0 = len(calls)
        eager = _implicit(ma, sa, cmd)
        graph = _graph_implicit(mb, sb, cmd)
        assert len(calls) == n0 + 2
        assert torch.equal(eager["target"], graph["command_sim"]) and torch.equal(eager["cap"], graph["cap_sim"])
        assert torch.equal(eager["effort"], graph["torque_sim"])
        assert torch.equal(sa.human_requested_torques, graph["requested"])
        assert torch.equal(see_targets[-1], calls[-1])                       # SEE CE target = filtered command
        assert not torch.equal(eager["target"], cmd)
    # explicit eager and explicit graph body
    ea, _ = _model(M53, see=False, envs=2); eb, _ = _model(M53, see=False, envs=2)
    sa._common_actions = cmd
    n0 = len(calls)
    ea.apply(sa)
    eb._graph_io = dict(q_sim=sa.q.clone(), qd_sim=sa.qd.clone(), command=cmd.clone(), p_gains=kp, d_gains=kd,
                        to_common=sa.data_conversion.dof_convert_to_common, to_sim=sa.data_conversion.dof_convert_to_sim,
                        dt=1 / 240)
    g = eb._graph_body()
    assert len(calls) == n0 + 2
    assert torch.equal(sa.torques, g["torque_sim"])
    sa.robot_config.control.control_type = ControlType.TORQUE
    with pytest.raises(ValueError, match="command_lag_s"):
        ea.apply(sa)


# ---------------------------------------------------------------- drive-limit side with a zero cap (2026-12-17 fix)
# The implicit drive limit is symmetric; its side follows the torque the drive produces, the filtered request (>= 0 ->
# positive, as at 506b198). With K7 the pre-clip pins the filtered request at the cap; where that cap is 0 the request is
# exactly 0 in exact arithmetic and its computed sign is rounding: it picked the OPPOSITE cap (61-133 N m) on about half the
# substeps, differently in float32 / float64 (human-plant-v2 output/261217/e01_hm53_teacher_walk_check/evaluation/screening/
# graph_parity_gpu.json drive_limit_side). There the side is the clip direction (held limit 0); elsewhere unchanged.
HIP = "R_Hip_y"


def _side_model(mc, dtype, envs, zero=None, lag="profile", k9=None):
    """zero = 'positive' / 'negative': that cap of R_Hip_y set to 0 through active_strength_scale (a test configuration that
    gives a zero cap at every velocity); None: profile caps (R_Hip_y positive cap is 0 above ~6.5 rad/s concentric)."""
    m, names = _model(mc, dtype=dtype, envs=envs, lag=lag, k9=k9)
    if zero is not None:
        par = mc.human_model_parameters(); par.pop("series_elastic")
        if lag != "profile":
            par.pop("command_lag_s", None)
            if lag is not None:
                par["command_lag_s"] = lag
        scale = dict(par.get("active_strength_scale") or {})
        scale[HIP] = [0.0, 1.0] if zero == "negative" else [1.0, 0.0]
        par["active_strength_scale"] = scale
        see = m.see
        m = HumanJointModel(load_profile(mc.PROFILE_ID), names, "cpu", dtype, **par)
        m.see = see
    return m, names


def _side_states(names, m, envs, dtype, pushed, qd_hip, gen):
    """Random state inside the ROM; R_Hip_y velocity qd_hip [envs] and a command whose unclipped demand on R_Hip_y has sign
    `pushed` (kp * 0.5 rad); the other DOFs random command."""
    n = len(names); h = names.index(HIP)
    lo, hi = m.lower.double(), m.upper.double()
    q = lo + (hi - lo) * torch.rand(envs, n, dtype=torch.float64, generator=gen)
    qd = 2 * torch.randn(envs, n, dtype=torch.float64, generator=gen)
    qd[:, h] = qd_hip
    cmd = q + 0.5 * torch.randn(envs, n, dtype=torch.float64, generator=gen)
    return q.to(dtype), qd.to(dtype), cmd.to(dtype), h


def _graph_vic(m, sim, command, vic):
    _graph_implicit_io(m, sim, command)
    if vic:
        m._graph_io.update(ff_prior=sim.vic_ff_prior, ff_res_t=sim.vic_ff_res_target, ff_res=sim.vic_ff_res, ff_c=sim.vic_ff_coeff)
    return m._graph_body_implicit()


def _graph_implicit_io(m, sim, command):
    conv = sim.data_conversion
    m._graph_io = dict(q_sim=sim.q.clone(), qd_sim=sim.qd.clone(), command=command.clone(), p_gains=sim._common_p_gains,
                       d_gains=sim._common_d_gains, to_common=conv.dof_convert_to_common, to_sim=conv.dof_convert_to_sim,
                       dt=1.0 / sim.config.sim.fps)


def _set_vic(sim, envs, n, dtype):
    z = torch.zeros(envs, n, dtype=dtype)
    sim.vic_ff_prior, sim.vic_ff_res_target, sim.vic_ff_res = z.clone(), z.clone(), z.clone()
    sim.vic_ff_coeff = torch.tensor(0.1, dtype=dtype)


@pytest.mark.parametrize("vic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case", ["profile_concentric", "zero_pos_q_up", "zero_pos_q_down", "zero_neg_q_up", "zero_neg_q_down"])
def test_k7_zero_cap_holds_zero_drive_limit(case, dtype, vic):
    """K7 on, pushed direction with a zero cap: the held drive limit is that zero cap (not the opposite cap), on every
    substep (fresh filter and riding), in the eager and the graph-body path; on every other non-SEE DOF the side is the sign
    of the filtered request (506b198 rule, tie >= 0 -> positive)."""
    envs, steps = 64, 6
    gen = torch.Generator().manual_seed(1217)
    zero = None if case == "profile_concentric" else ("positive" if "pos" in case else "negative")
    pushed = -1.0 if zero == "negative" else 1.0
    if case == "profile_concentric":       # positive (hip-extension) cap of the profile is 0 above ~6.5 rad/s concentric
        qd_hip = 7.0 + 5.0 * torch.rand(envs, dtype=torch.float64, generator=gen)
    else:
        qd_hip = (1.0 if case.endswith("up") else -1.0) * 5.0 * torch.rand(envs, dtype=torch.float64, generator=gen)
    me, names = _side_model(M53, dtype, envs, zero)
    mg, _ = _side_model(M53, dtype, envs, zero)
    kp, kd = _gains(names, dtype)
    se, sg = FakeSim(names, kp, kd, envs=envs, dtype=dtype), FakeSim(names, kp, kd, envs=envs, dtype=dtype)
    if vic:
        _set_vic(se, envs, len(names), dtype); _set_vic(sg, envs, len(names), dtype)
    q, qd, cmd, h = _side_states(names, me, envs, dtype, pushed, qd_hip, gen)
    see_cols = me.see.idx
    non_see = torch.ones(len(names), dtype=torch.bool); non_see[see_cols] = False
    for step in range(steps):
        c = cmd.clone()
        c[:, h] = q[:, h] + (pushed * 0.5 + kd[h] * qd[:, h] / kp[h])   # unclipped demand on R_Hip_y = pushed * kp * 0.5
        demand = kp * (c - q) - kd * qd
        assert bool((torch.sign(demand[:, h]) == pushed).all())
        se.q, se.qd, sg.q, sg.qd = q.clone(), qd.clone(), q.clone(), qd.clone()
        held = _implicit(me, se, c)["cap"]
        clip_e, req_e = me._lag_clip.clone(), se.human_requested_torques.clone()
        pin_e = getattr(me, "_lag_pin", None)
        pin_e = None if pin_e is None else pin_e.clone()
        gout = _graph_vic(mg, sg, c, vic)
        clip_g, pin_g = mg._lag_clip.clone(), getattr(mg, "_lag_pin", None)
        pos, neg = se.human_positive_caps, se.human_negative_caps
        zero_cap = pos[:, h] if pushed > 0 else neg[:, h]
        assert bool((zero_cap == 0).all()), (case, step)
        for path, cap in (("eager", held), ("graph", gout["cap_sim"])):           # behaviour first (506b198 fails here)
            assert bool((cap[:, h] == 0).all()), (case, path, step, cap[:, h][cap[:, h] != 0][:4])
        assert pin_e is not None and pin_g is not None, "filter_command must expose _lag_pin"
        assert bool(pin_e[:, h].all()) and torch.equal(pin_e, pin_g) and torch.equal(req_e, gout["requested"])
        for path, cap, pin, clip in (("eager", held, pin_e, clip_e), ("graph", gout["cap_sim"], pin_g, clip_g)):
            free = non_see & ~pin.any(0)                        # DOFs not pinned in any env: filtered-request side
            expect = torch.where(req_e >= 0, pos, neg).clamp_min(0)      # VIC: ff = 0, headroom = the caps
            assert torch.equal(cap[:, free], expect[:, free]), (case, path, step)
            expect_pin = torch.where(clip > 0, pos, neg).clamp_min(0)
            assert torch.equal(cap[pin & non_see], expect_pin[pin & non_see]) and bool((cap[pin & non_see] == 0).all())
            assert bool((cap[:, see_cols] == 0).all())
        q = q + qd / 240.0                                                  # next substep: the joint keeps moving


@pytest.mark.parametrize("vic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_k7_side_follows_filtered_request_on_reversal(dtype, vic):
    """(a) Nonzero caps, K7 lag: after a held positive command the policy reverses (unfiltered demand < 0) while the filtered
    request is still > 0; the held limit is the positive cap (the drive's own direction), eager and graph body."""
    m, names = _model(M53, dtype=dtype); mg, _ = _model(M53, dtype=dtype)
    kp, kd = _gains(names, dtype)
    se, sg = FakeSim(names, kp, kd, dtype=dtype), FakeSim(names, kp, kd, dtype=dtype)
    if vic:
        _set_vic(se, 1, len(names), dtype); _set_vic(sg, 1, len(names), dtype)
    k = names.index("R_Knee_y")
    q = _q(names, POSTURE).to(dtype); se.q, sg.q = q.clone(), q.clone()
    up = q.clone(); up[0, k] += 0.1                                         # kp 0.1 rad < positive cap: unclipped
    for _ in range(240):
        _implicit(m, se, up); _graph_vic(mg, sg, up, vic)
    down = q.clone(); down[0, k] -= 0.01
    held = _implicit(m, se, down)["cap"]; g = _graph_vic(mg, sg, down, vic)
    demand = kp[k] * (down[0, k] - q[0, k])
    pos, neg = float(se.human_positive_caps[0, k]), float(se.human_negative_caps[0, k])
    assert float(demand) < 0 < float(se.human_requested_torques[0, k]) and pos != neg
    assert float(held[0, k]) == pos and float(g["cap_sim"][0, k]) == pos
    pin = getattr(m, "_lag_pin", None)                        # regression guard: 506b198 behaves the same here
    assert (pin is None or not bool(pin[0, k])) and float(m._lag_clip[0, k]) == 0


@pytest.mark.parametrize("graph", [False, True])
def test_k7_zero_cap_from_running_filter_characterization(graph):
    """CHARACTERIZATION of a known limitation, not a requirement (review 2026-12-17, output/261217/e01 data/
    review3_findings_sonnet.json id 5). A saturation toward a zero cap that starts from an already-running (unsaturated)
    filter is not pinned: the filtered request approaches 0 from the opposite side as the lag deficit decays, so the side is
    the opposite cap for the whole transient (identical to 506b198). R_Hip_y at 8 rad/s concentric (positive cap 0), 0.5 s
    unsaturated tracking (demand -0.2 rad x kp), then a +0.5 rad x kp push: the held limit is the negative cap on every
    substep of the next 0.6 s while the negative request decays toward 0. If this behaviour is changed on purpose, update
    this test together with the decision."""
    dt = torch.float64
    m, names = _model(M53, dtype=dt)
    kp, kd = _gains(names, dt)
    sim = FakeSim(names, kp, kd, dtype=dt)
    h = names.index(HIP)
    sim.qd[0, h] = 8.0
    def step(c):                                       # (held limit, negative cap, positive cap)
        if graph:
            g = _graph_implicit(m, sim, c)
            return g["cap_sim"], g["negative"], g["positive"]
        held = _implicit(m, sim, c)["cap"]
        return held, sim.human_negative_caps, sim.human_positive_caps
    base = sim.q.clone(); base[0, h] += float(kd[h]) * 8.0 / float(kp[h])    # demand = kp (offset), qd term cancelled
    track = base.clone(); track[0, h] -= 0.2
    for _ in range(120):                                                       # 0.5 s unsaturated tracking
        step(track)
        assert float(m._lag_clip[0, h]) == 0
    push = base.clone(); push[0, h] += 0.5
    req = []
    for _ in range(144):                                                       # 0.6 s pushing into the zero cap
        held, negc, posc = step(push)
        neg, pos = float(negc[0, h]), float(posc[0, h])
        r = float((m._lag_command[0, h] - sim.q[0, h]) * kp[h] - kd[h] * sim.qd[0, h])
        pin = getattr(m, "_lag_pin", None)
        assert pos == 0 and neg > 0 and float(m._lag_clip[0, h]) == 1 and (pin is None or not bool(pin[0, h]))
        assert float(held[0, h]) == neg and r < 0                             # opposite cap held, request still negative
        req.append(r)
    assert all(b >= a for a, b in zip(req, req[1:])) and abs(req[-1]) < 1e-2 * abs(req[0])


def test_k7_zero_cap_side_independent_of_dtype():
    """Same inputs in float32 and float64: identical drive-limit side on R_Hip_y (zero pushed cap held in both)."""
    envs = 64
    gen = torch.Generator().manual_seed(7)
    sides = {}
    for dt in (torch.float32, torch.float64):
        m, names = _side_model(M53, dt, envs)
        kp, kd = _gains(names, dt)
        sim = FakeSim(names, kp, kd, envs=envs, dtype=dt)
        g = torch.Generator().manual_seed(7)
        qd_hip = 7.0 + 5.0 * torch.rand(envs, dtype=torch.float64, generator=g)
        q, qd, cmd, h = _side_states(names, m, envs, dt, 1.0, qd_hip, g)
        cmd[:, h] = q[:, h] + (0.5 + kd[h] * qd[:, h] / kp[h])
        sim.q, sim.qd = q, qd
        held = []
        for _ in range(4):
            held.append(_implicit(m, sim, cmd)["cap"][:, h].clone())
            sim.q = sim.q + sim.qd / 240.0
        sides[dt] = torch.stack(held)
    assert bool((sides[torch.float32] == 0).all()) and bool((sides[torch.float64] == 0).all())


@pytest.mark.parametrize("vic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lag_off_is_v52_byte_identical_zero_cap_region(dtype, vic):
    """K7 (and K9) off: byte-identical to v5.2 in the zero-cap region too (R_Hip_y concentric above ~6.5 rad/s, saturating
    command), eager and graph-body implicit path, with and without the VIC feed-forward branch."""
    envs = 32
    gen = torch.Generator().manual_seed(3)
    m52, names = _model(M52, envs=envs, dtype=dtype)
    m53, _ = _model(M53, lag=None, envs=envs, k9=False, dtype=dtype)
    g52, _ = _model(M52, envs=envs, dtype=dtype)
    g53, _ = _model(M53, lag=None, envs=envs, k9=False, dtype=dtype)
    kp, kd = _gains(names, dtype)
    sims = [FakeSim(names, kp, kd, envs=envs, dtype=dtype) for _ in range(4)]
    if vic:
        for s in sims:
            _set_vic(s, envs, len(names), dtype)
    for step in range(10):
        qd_hip = (7.0 + 5.0 * torch.rand(envs, dtype=torch.float64, generator=gen)) * (1 if step % 2 else -1)
        q, qd, cmd, h = _side_states(names, m52, envs, dtype, 1.0, qd_hip, gen)
        cmd[:, h] = q[:, h] + (0.5 + kd[h] * qd[:, h] / kp[h])
        for s in sims:
            s.q, s.qd = q.clone(), qd.clone()
        a, b = _implicit(m52, sims[0], cmd), _implicit(m53, sims[1], cmd)
        for k in a:
            assert torch.equal(a[k], b[k]), (step, k)
        ga, gb = _graph_vic(g52, sims[2], cmd, vic), _graph_vic(g53, sims[3], cmd, vic)
        for k in ga:
            assert torch.equal(ga[k], gb[k]), (step, "graph", k)


# ---------------------------------------------------------------- interface, assets
def test_interface_and_registry():
    r2, r3 = M52.robot_config(), M53.robot_config()
    assert r2.kinematic_info.dof_names == r3.kinematic_info.dof_names
    assert r2.kinematic_info.body_names == r3.kinematic_info.body_names
    assert torch.equal(r2.pd_action_table["offset"], r3.pd_action_table["offset"])
    changed = (r2.pd_action_table["scale"] != r3.pd_action_table["scale"]).nonzero().flatten().tolist()
    assert sorted(r3.kinematic_info.dof_names[i] for i in changed) == sorted(K8_DOFS)
    assert torch.equal(torch.as_tensor(r2.default_dof_pos), torch.as_tensor(r3.default_dof_pos))
    assert r2.default_root_height == r3.default_root_height
    assert get_model("human_model_v5.3").profile_id == "human_model_v5_3"
    from protomotions.robot_configs.factory import robot_config
    assert robot_config("human_model_v5_3").human_model_profile == "human_model_v5_3"


def test_manifest_and_assets():
    man = B53.verify_manifest()
    assert man["derived_from"]["sha256"] == B53.PINNED["mjcf_v52"]
    v52 = json.loads((M52.HERE / "assets/build_manifest.json").read_text())
    assert v52["outputs"]["mjcf"]["sha256"] == B53.PINNED["mjcf_v52"]
    assert v52["outputs"]["profile"]["sha256"] == B53.PINNED["profile_v52"]
    assert v52["inputs"]["pd_table"]["sha256"] == B53.PINNED["pd_v52"]
    text = (B53.HERE / B53.INPUTS["mjcf_v52"]).read_text()
    assert (B53.HERE / B53.NAMES["mjcf"]).read_text() == text.replace('<mujoco model="human_model_v5_2', '<mujoco model="human_model_v5_3')
    assert man["outputs"]["usd"]["sha256"] == v52["outputs"]["usd"]["sha256"]                # same body / joints


def test_build_assets_check():
    py = Path("/home/ghlee/scratch/smpl2hm_venv/bin/python")             # pxr lives in the asset venv
    if not py.is_file():
        pytest.skip("asset venv with pxr not available")
    root = Path(__file__).resolve().parents[5]
    r = subprocess.run([str(py), "-m", "protomotions.robot_configs.human_model.human_model_v5_3.build_assets", "--check"],
                       cwd=root, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0 and "check ok" in r.stdout, r.stdout + r.stderr


# ---------------------------------------------------------------- K8 command range reaches the cap
def test_k8_table_only_scales_raised():
    v52, v53 = M52.pd_table(), M53.pd_table()
    assert set(v52) == set(v53)
    for n in v52:
        if n in K8_DOFS:
            assert {k: v for k, v in v53[n].items() if k != "scale_deg"} == {k: v for k, v in v52[n].items() if k != "scale_deg"}
            assert v53[n]["scale_deg"] > v52[n]["scale_deg"]
        else:
            assert v53[n] == v52[n], n
    assert {n: v53[n]["scale_deg"] for n in K8_DOFS} == {f"{s}_{d}": v for s in "LR" for d, v in
                                                        (("Ankle_y", 139.0), ("Subtalar_x", 126.0), ("Toe_y", 129.0))}


def test_k8_switch_off_gives_v52_table(monkeypatch):
    monkeypatch.setattr(B53, "K8_COMMAND_REACHES_CAP", False)
    v52 = json.loads((B53.HERE / B53.INPUTS["pd_v52"]).read_text())
    assert B53.derive_pd(v52) == v52


def test_k8_smallest_scale_rule():
    """Independent of build_assets: caps at the neutral posture from the model, quasi-static tendon stretch by bisection
    on series_elastic.tendon_torque, required scale = deg((cap + kp D) / kp) - d offset."""
    from protomotions.robot_configs.human_model.common.series_elastic import tendon_torque
    m, names = _model(M53)
    q = torch.zeros(1, len(names), dtype=torch.float64)
    negative, positive, _ = m.strength_caps(q, q)
    v52, v53 = M52.pd_table(), M53.pd_table()
    short = []
    for n in B53.LEG_DOFS:
        i, kp, off = names.index(n), v52[n]["kp"], v52[n]["offset_deg"]
        need = 0.0
        for d, cap in ((1, float(positive[0, i])), (-1, float(negative[0, i]))):
            u = cap
            if n in m.see.joints:
                ch = next(c for c in m.see.channels.values() if c.sign == d)
                lo, hi = 0.0, 10.0
                for _ in range(200):
                    mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if float(tendon_torque(torch.tensor(mid), ch.k_nm_per_rad, ch.toe_rad)) < cap else (lo, mid)
                u = cap + kp * hi
            need = max(need, math.degrees(u / kp) - d * off)
        if need > v52[n]["scale_deg"]:
            short.append(n)
            new = v53[n]["scale_deg"]; step = 10.0 ** (math.floor(math.log10(new)) - 2)
            assert need <= new < need + step, (n, need, new)                    # smallest at 3 significant digits
        else:
            assert v53[n]["scale_deg"] == v52[n]["scale_deg"]
    assert sorted(short) == sorted(K8_DOFS)


@pytest.mark.parametrize("d", (1, -1))
def test_a1_reachable_torque_reaches_cap_every_leg_dof(d):
    """Dynamic A1: all DOFs held at raw 0 (neutral, at rest), one leg DOF commanded to the end of its range (action -> +-inf),
    K7 on, ankle through the SEE; after 2 s the active (tendon) torque reaches the strength cap toward d."""
    pd = M53.pd_table()
    for n in B53.LEG_DOFS:
        m, names = _model(M53)
        kp, kd = _gains(names)
        sim = FakeSim(names, kp, kd)
        i = names.index(n)
        command = sim.q.clone()
        command[0, i] = math.radians(pd[n]["offset_deg"] + d * pd[n]["scale_deg"])
        for _ in range(480):
            _implicit(m, sim, command)
        cap = float((sim.human_positive_caps if d > 0 else sim.human_negative_caps)[0, i])
        tau = d * float(sim.human_active_torques[0, i])
        # 1e-3: on the ankle the cap depends on the CE velocity, which creeps to 0 slowly (0.99991 x cap after 2 s)
        assert tau >= cap * (1 - 1e-3) and tau <= cap * (1 + 1e-9), (n, d, tau, cap)
        if d > 0 and n.endswith("Ankle_y"):                                 # v5.2 range: 78.9 of 154.1 N m through the tendon
            m2, _ = _model(M53); s2 = FakeSim(names, kp, kd)
            c2 = s2.q.clone(); c2[0, i] = math.radians(M52.pd_table()[n]["offset_deg"] + M52.pd_table()[n]["scale_deg"])
            for _ in range(480):
                _implicit(m2, s2, c2)
            assert float(s2.human_active_torques[0, i]) < 0.6 * cap


def test_see_preclip_uses_ce_angle():
    """K7 pre-clip on the ankle is taken at the engaged CE angle: a saturating command holds the tendon at the cap (with the
    joint angle as reference the CE drive would stop at cap - kp D)."""
    m, names = _model(M53)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd)
    i = names.index("R_Ankle_y")
    command = sim.q.clone(); command[0, i] = 3.0                            # far beyond saturation, plantarflexion
    for _ in range(480):
        _implicit(m, sim, command)
    cap = float(sim.human_positive_caps[0, i])
    assert float(sim.human_active_torques[0, i]) == pytest.approx(cap, rel=1e-3)
    ref = m.pd_reference(sim.q, command)                                    # q = 0: reference = PF tendon stretch
    assert float(ref[0, i]) == float(m.see.D["PF"][0, list(m.see.joints).index("R_Ankle_y")])
    command[0, i] = -3.0                                                    # toward dorsiflexion: DF channel, phi = q - D
    assert float(m.pd_reference(sim.q, command)[0, i]) == -float(m.see.D["DF"][0, list(m.see.joints).index("R_Ankle_y")])


# ---------------------------------------------------------------- K9 semi-implicit SEE strength cap
def _held_ankle(k9, lag="profile", sign=1.0, seconds=10.0, fps=240.0, decimation=1, perturb_at_s=None, motion=None, mc=None):
    """Right ankle (SEE) driven by a saturating command; every DOF at raw 0 unless motion(t) gives the ankle angle (rad).
    Returns per-substep active ankle torque, the cap in force, tendon energy, CE force and tendon stretch (PF or DF channel)."""
    m, names = _model(mc or M53, lag=lag, k9=k9)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd, fps=fps)
    i = names.index("R_Ankle_y"); j = list(m.see.joints).index("R_Ankle_y")
    ch = "PF" if sign > 0 else "DF"
    n = int(seconds * fps); out = {k: torch.zeros(n, dtype=torch.float64) for k in ("tau", "cap", "energy", "force", "D")}
    command = sim.q.clone()
    for k in range(n):
        t = k / fps
        if motion is not None:
            q_new = motion(t); sim.qd[0, i] = (q_new - float(sim.q[0, i])) * fps; sim.q[0, i] = q_new
        if k % decimation == 0:                                              # command held over a control step
            command = sim.q.clone(); command[0, i] = 3.0 * sign
        if perturb_at_s is not None and k == int(perturb_at_s * fps):
            sim.q[0, i] += math.radians(0.5)                                 # one-substep 0.5 deg joint perturbation
        elif perturb_at_s is not None and k == int(perturb_at_s * fps) + 1:
            sim.q[0, i] -= math.radians(0.5)
        _implicit(m, sim, command)
        out["tau"][k] = float(sim.human_active_torques[0, i]) * sign
        out["cap"][k] = float((sim.human_positive_caps if sign > 0 else sim.human_negative_caps)[0, i])
        out["energy"][k] = float(m.see.tendon_energy[0, j]); out["force"][k] = float(m.see.force[ch][0, j]); out["D"][k] = float(m.see.D[ch][0, j])
    return out


def _alternations(x, rel=1e-9):
    """Number of sign changes of the step-to-step difference (period-2 chatter flips it every substep); steps smaller
    than rel x max |x| are ignored."""
    d = x.diff()
    d = d[d.abs() > rel * x.abs().max()]
    return int((d[1:] * d[:-1] < 0).sum())


def test_k9_config_switch():
    assert M53.human_model_parameters()["series_elastic"]["cap_semi_implicit"] is True
    for mc in (M52,):                                                       # v4.0-v5.2 configs: key absent = off
        assert "cap_semi_implicit" not in mc.human_model_parameters()["series_elastic"]
    m, _ = _model(M53); assert m.see.cap_semi_implicit is True
    m, _ = _model(M52); assert m.see.cap_semi_implicit is False


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_k9_held_ankle_reaches_and_holds_cap(sign):
    """Held ankle at 0 deg, saturating command, 240 Hz, 10 s. Tolerance 1e-3 of the cap: the cap itself depends on the CE
    velocity, which decays to 0 only asymptotically (the tendon creeps); chatter is a > 30 % swing, so 1e-3 separates them."""
    r = _held_ankle(True, sign=sign)
    late = slice(int(2 * 240), None)                                        # after 2 s (> 20 tau)
    assert float(((r["tau"][late] - r["cap"][late]).abs() / r["cap"][late]).max()) < 1e-3
    assert _alternations(r["tau"][late]) == 0                               # no period-2 oscillation
    if sign > 0:                                                            # before K9 (same K7 / K8): dip near 8 s
        r0 = _held_ankle(False, sign=sign)
        assert float((r0["tau"][late] / r0["cap"][late]).min()) < 0.7


def test_k9_control_rate_with_perturbation():
    """Command held over 8-substep control steps (30 Hz), 0.5 deg joint kick at 8 s (where v5.3 without K9 fell into chatter).
    Recovery is smooth (one minimum, no direction flips after it) and back within 1e-3 of the cap 1 s later (time constant ~0.25 s:
    K7 lag plus tendon); without K9 the same run drops to 0.62 x cap."""
    r = _held_ankle(True, decimation=8, perturb_at_s=8.0)
    kick = int(8.0 * 240)
    assert _alternations(r["tau"][kick + 2:]) <= 1                          # one minimum, then a monotone recovery
    after = slice(int(9.0 * 240), None)
    assert float(((r["tau"][after] - r["cap"][after]).abs() / r["cap"][after]).max()) < 1e-3
    assert float((r["tau"][kick:] / r["cap"][kick:]).min()) > 0.9


def test_k9_walking_like_motion_smooth():
    """Ankle 10 deg amplitude at 1 Hz (stride-like), saturating plantarflexion command: the torque follows the cap smoothly.
    Bound: per-substep change <= the change of the cap itself plus the tendon stiffness times the joint step (no extra jumps),
    and few direction changes per cycle (a smooth curve; chatter flips every substep)."""
    amp = math.radians(10.0)
    motion = lambda t: amp * math.sin(2 * math.pi * t)                   # noqa: E731
    r = _held_ankle(True, motion=motion, seconds=6.0)
    steady = slice(int(2 * 240), None)
    tau, cap = r["tau"][steady], r["cap"][steady]
    k_lin = 450.0                                                           # PF tendon linear stiffness of the resource (asserted below)
    m, _ = _model(M53); assert m.see.channels["PF"].k_nm_per_rad == pytest.approx(k_lin)
    dq_max = amp * 2 * math.pi / 240
    assert float(tau.diff().abs().max()) <= float(cap.diff().abs().max()) + k_lin * dq_max
    # <= 4 per 1 s cycle over 4 cycles, ignoring steps < 1e-3 x cap: where the CE velocity crosses 0 (the kink of the
    # force-velocity curve at the isometric floor) the torque wiggles by ~0.05 % of the cap for ~5 substeps per cycle
    assert _alternations(tau, rel=1e-3) <= 4 * 4
    r0 = _held_ankle(False, motion=motion, seconds=6.0, lag=None, mc=M52)  # v5.2 for the record: chatters
    assert _alternations(r0["tau"][steady]) > 100


@pytest.mark.parametrize("sign", (1.0, -1.0))
@pytest.mark.parametrize("freq_hz,amp_deg", ((1.0, 10.0), (3.0, 20.0), (5.0, 20.0)))
def test_k9_tendon_force_balance_and_energy(sign, freq_hz, amp_deg):
    """Ankle sinusoid with a saturating command, peak joint velocity 1.1 / 6.6 / 11 rad/s. Every substep: CE force = tendon
    force T(D) + c_T (D - D_prev) / dt (1e-9 N m; the reviewer's case broke it by up to 3.6 N m when the secant cap went
    negative). Over the run: CE work on the tendon = tendon energy change + damping loss + backward-Euler loss, the last one
    in [0, sum k dD^2 / 2] (no energy created, none destroyed beyond the integrator's own dissipation)."""
    from protomotions.robot_configs.human_model.common.series_elastic import tendon_energy, tendon_torque
    amp = math.radians(amp_deg)
    motion = lambda t: amp * math.sin(2 * math.pi * freq_hz * t)          # noqa: E731
    r = _held_ankle(True, sign=sign, motion=motion, seconds=3.0)
    m, _ = _model(M53); ch = m.see.channels["PF" if sign > 0 else "DF"]
    k, toe, cT, dt = ch.k_nm_per_rad, ch.toe_rad, ch.damping_nms_per_rad, 1 / 240
    D, F = r["D"], r["force"]
    dD = D[1:] - D[:-1]
    balance = F[1:] - (tendon_torque(D[1:], k, toe) + cT * dD / dt)
    assert float(balance.abs().max()) < 1e-9
    work = float((F[1:] * dD).sum())
    E = tendon_energy(D, k, toe)
    loss = work - float(E[-1] - E[0]) - float((cT * dD * dD / dt).sum())
    assert -1e-9 <= loss <= float((0.5 * k * dD * dD).sum()) + 1e-9


def test_k9_force_balance_random_ankle_motion():
    """Reviewer's case (R3): 64 envs, ankle velocities N(0, 4 rad/s) and commands N(0, 2.5 rad) redrawn every 8 substeps,
    ankle within +-0.6 rad. Before the fix the secant cap went negative and the tendon force balance broke by 2.75 N m (first
    at substep 10); now CE force = T(D) + c_T (D - D_prev) / dt to 1e-9 N m and the force stays in [0, cap]."""
    from protomotions.robot_configs.human_model.common.series_elastic import tendon_torque
    g = torch.Generator().manual_seed(3)
    n = 64
    m, names = _model(M53, envs=n)
    kp, kd = _gains(names)
    sim = FakeSim(names, kp, kd, envs=n)
    ai = [names.index("L_Ankle_y"), names.index("R_Ankle_y")]
    q = torch.zeros(n, len(names), dtype=torch.float64)
    D_prev = {c: torch.zeros(n, 2, dtype=torch.float64) for c in m.see.channels}
    for step in range(400):
        if step % 8 == 0:
            cmd = torch.zeros(n, len(names), dtype=torch.float64); cmd[:, ai] = 2.5 * torch.randn(n, 2, generator=g, dtype=torch.float64)
            vel = 4.0 * torch.randn(n, 2, generator=g, dtype=torch.float64)
        q[:, ai] = (q[:, ai] + vel / 240).clamp(-0.6, 0.6)
        sim.q = q.clone(); sim.qd = torch.zeros_like(q); sim.qd[:, ai] = vel
        _implicit(m, sim, cmd)
        for c, ch in m.see.channels.items():
            D = m.see.D[c]
            bal = tendon_torque(D, ch.k_nm_per_rad, ch.toe_rad) + ch.damping_nms_per_rad * (D - D_prev[c]) * 240
            assert float((bal - m.see.force[c]).abs().max()) < 1e-9, (step, c)
            assert float(m.see.force[c].min()) >= 0
            D_prev[c] = D.clone()
        cols = [names.index(j) for j in m.see.joints]
        assert bool((m.see.force["PF"] <= sim.human_positive_caps[:, cols] + 1e-9).all())
        assert bool((m.see.force["DF"] <= sim.human_negative_caps[:, cols] + 1e-9).all())


def test_k9_tendon_passive_over_cycle():
    """Over whole cycles of the periodic motion the work the CE does on the tendon (force x stretch change) is not less than
    the tendon energy change: the tendon element creates no energy (only the damping can take some)."""
    motion = lambda t: math.radians(10.0) * math.sin(2 * math.pi * t)    # noqa: E731
    r = _held_ankle(True, motion=motion, seconds=6.01)
    a, b = 2 * 240, 6 * 240                                                 # 4 whole cycles
    work = float((r["force"][a + 1:b + 1] * r["D"][a + 1:b + 1].sub(r["D"][a:b])).sum())
    d_energy = float(r["energy"][b] - r["energy"][a])
    assert work >= d_energy - 1e-9
    assert abs(d_energy) < 1e-3 * float(r["energy"][a:b].max())             # periodic: back to the same stored energy
