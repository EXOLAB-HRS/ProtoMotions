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
def test_tau_from_knee_cap_and_rtd():
    lag = load_profile("human_model_v5_3")["command_lag"]
    cap = B53.knee_extension_cap_nm(load_profile("human_model_v5_3"))
    assert cap == lag["calibration"]["cap_nm"]
    assert lag["time_constant_s"] == pytest.approx(cap / RTD, rel=1e-12)
    assert 0.08 < lag["time_constant_s"] < 0.10 and 160 < cap < 180         # 0.0911 s, 169.25 N m (human MVT 171.2)
    assert B53.CALIBRATION_POSTURE_RAW_DEG == {"R_Knee_y": 95.0, "R_Hip_y": -80.0}
    m, names = _model(M53, see=False)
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


def test_isometric_rtd_peak_at_salvaggio_posture():
    fps = 2048.0                                             # Salvaggio torque sampling rate
    trace, cap, tau = _step_trace(fps, 2048)
    torque = torch.cat([torch.zeros(1, dtype=torch.float64), -trace])       # extension torque magnitude, from rest
    rtd = float((torque.diff() * fps).max())
    assert rtd == pytest.approx(RTD, rel=0.01)
    assert float(torque[-1]) == pytest.approx(cap, rel=1e-3)               # saturates at the cap (1 s = 11 tau)
    assert float(torque.max()) <= cap * (1 + 1e-12)
    # at the training rate (240 Hz) the first-substep chord is cap (1 - exp(-dt / tau)) / dt (2.3 % below cap / tau)
    trace240, cap240, _ = _step_trace(240.0, 3)
    chord = -float(trace240[0]) * 240.0
    assert chord == pytest.approx(cap240 * (1 - math.exp(-1 / 240 / tau)) * 240, rel=1e-9)


def test_first_order_shape():
    _, cap, tau = _step_trace(2048.0, 1)
    fps = 100.0 / tau                                        # exactly 100 substeps per tau
    trace, cap, _ = _step_trace(fps, 300)
    frac = -trace / cap
    assert float(frac[99]) == pytest.approx(1 - math.exp(-1), rel=1e-9)     # 63.2 % at t = tau
    assert float(frac[199]) == pytest.approx(1 - math.exp(-2), rel=1e-9)
    assert bool((frac.diff() > 0).all())                                    # monotone rise, no overshoot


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
    mid = m._lag_command[:, k].clone()
    m.reset(torch.tensor([0]))
    c = sim.q.clone(); c[:, k] += 0.1
    _implicit(m, sim, c)
    assert float(m._lag_command[0, k]) == pytest.approx(float(c[0, k]), rel=1e-12)       # env 0: starts at the new command
    alpha = 1 - math.exp(-1 / 240 / m.command_lag_s)
    assert float(m._lag_command[1, k]) == pytest.approx(float(mid[1] + alpha * (c[1, k] - mid[1])), rel=1e-12)  # env 1 filters on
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
    need = B53.neutral_required_scale_deg(M53.pd_table())
    v52 = M52.pd_table()
    short = sorted(n for n, r in need.items() if max(r.values()) > v52[n]["scale_deg"])
    assert short == sorted(K8_DOFS)                                         # v5.2 falls short exactly here
    for n in K8_DOFS:
        req, new = max(need[n].values()), M53.pd_table()[n]["scale_deg"]
        step = 10.0 ** (math.floor(math.log10(new)) - 2)
        assert req <= new < req + step                                      # smallest at 3 significant digits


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


def _alternations(x):
    """Number of sign changes of the step-to-step difference (period-2 chatter flips it every substep)."""
    d = x.diff()
    d = d[d.abs() > 1e-9 * x.abs().max()]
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
    assert _alternations(tau) <= 4 * 4                                      # <= 4 per 1 s cycle over 4 cycles
    r0 = _held_ankle(False, motion=motion, seconds=6.0, lag=None, mc=M52)  # v5.2 for the record: chatters
    assert _alternations(r0["tau"][steady]) > 100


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
