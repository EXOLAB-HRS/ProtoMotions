"""CPU tests of the kneefix options (2026-12-22, human-plant-v2 output/261223/e02_teacher_v54_gv2t_kneefix).

1. VicSteering.v4_kpass_min_angle_deg on the stub simulator: off = bit-identical to the base commit's file; ramp 0 / half / full;
   HC_VIC_FIXED = full; other joints unchanged; k_eff keeps the real k_pass; ramp counter in the env state;
2. the real law with the real v5.4 passive model replayed on the recorded states of the parent (f2noarm epoch 850, 1.0 m/s): the old law
   reproduces the recorded gains; knee stiffness at -6 / 0 / +2 / +10 deg; torque step the parent would feel (printed, -s);
3. AMP advantage mask; 4. head-less discriminator observation.
"""
import importlib.util
import math
import os
import pathlib
import subprocess
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from protomotions.agents.amp.agent import AMP
from protomotions.agents.amp.config import AMPParametersConfig
from protomotions.envs.control import vic_steering as vs
from protomotions.envs.control.human_target_vic import HumanTargetVicSteering
from protomotions.envs.obs import amp_local
from protomotions.tests import test_v54_vic as tv
from protomotions.tests.test_v54_focus3 import _agent, _streams

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE_COMMIT = "769b05d"
ROLLOUT = "/home/ghlee/human-plant-v2/output/261220/e11_teacher_auto_eval/data/rollouts/f2noarm_e850_ss_s7_v10"
AMASS = os.environ.get("V50_MOTION", "/home/ghlee/human-controller/output/261216/e03_amass_pack_v50_r3_nosoft/data/amass_pack_v50_r3_nosoft.pt")
JOINTS, J = tv.JOINTS, tv.J
KNEE = [i for i, j in enumerate(JOINTS) if j.endswith("Knee_y")]
REST = [i for i in range(J) if i not in KNEE]
ON = dict(v4_kpass_min_angle_deg={"Knee_y": 5.0})


def _base_vs():
    src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:protomotions/envs/control/vic_steering.py"], text=True)
    spec = importlib.util.spec_from_loader("vic_steering_base", loader=None)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["vic_steering_base"] = mod
    exec(compile(src, "vic_steering_base.py", "exec"), mod.__dict__)
    return mod


def _model_v54():
    """HumanJointModel of v5.4 as the simulator builds it (float32)."""
    from protomotions.robot_configs.factory import robot_config
    from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
    from protomotions.robot_configs.human_model.common.integration import apply_metadata, selected_model_parameters
    from protomotions.robot_configs.human_model.common.profile import load_profile
    rc = robot_config("human_model_v5_4")
    apply_metadata(rc)
    return HumanJointModel(load_profile("human_model_v5_4"), rc.kinematic_info.dof_names, "cpu", **selected_model_parameters(rc)), rc


def _law(n, fixed=True, module=vs, **kw):
    """Steering object with the recipe's VIC settings, the real v5.4 body and passive model, ready for pre_physics_extra_action."""
    from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import VIC_CONT
    model, rc = _model_v54()
    names = list(rc.kinematic_info.dof_names)
    ndof = len(names)
    cfg = module.VicSteeringConfig(**{**VIC_CONT, "v4_imp_see_series": False, "v4_metab_ce": False, "tar_speed_max": 1.6, "body_mass": 63.314, **kw})
    z = lambda: torch.zeros(n, ndof)
    sim = NS(_common_p_gains=z(), _common_d_gains=z(), vic_ff_prior=z(), vic_ff_res_target=z(), vic_ff_res=z(), vic_prior_kgap=z(),
             vic_prior_bgap=z(), data_conversion=None, human_active_torques=z(), _human_joint_model=model)
    sim.q, sim.qd, sim.load, sim.root_v = z(), z(), torch.ones(n, 2), torch.ones(n, 3)
    sim._get_simulator_dof_state = lambda: tv._Dof(sim.q, sim.qd)
    sim.get_robot_state = lambda: NS(rigid_body_vel=sim.root_v[:, None], rigid_body_pos=torch.zeros(n, 3, 3))
    self = object.__new__(HumanTargetVicSteering if module is vs else module.VicSteering)
    self.config, self.env = cfg, NS(simulator=sim, dt=1 / 30, progress_buf=torch.full((n,), 10))
    info = rc.control.control_info
    self._idx, self._leg = torch.tensor([names.index(j) for j in JOINTS]), torch.tensor([0 if j.startswith("L_") else 1 for j in JOINTS])
    g = lambda k: torch.tensor([float(getattr(info[j], k)) for j in JOINTS])
    self._k_old, self._b_old, self._tau_max = g("stiffness"), g("damping"), g("effort_limit")
    self._tar_speed = torch.full((n,), 1.0)
    self.alpha, self.beta, self._fixed = 1.0, 0.0, fixed
    self._steps, self._fall_acc, self._fall_sum, self._fall_base, self._fall_ema, self._held = 0, 0, 0.0, None, None, 0
    self._beta_hold_m, self._gain_log_path, self._sim_ready, self._fresh_stance = torch.zeros(J), None, True, False
    self._write_gains = self._log = lambda: None
    self._log_cache = {}
    self._sag, self._bw, self._mean_k = torch.arange(6), 63.314 * 9.81, torch.zeros(3, J)
    self._stance, self._fresh = torch.ones(n, 2, dtype=torch.bool), torch.ones(n, dtype=torch.bool)
    ranges = dict(vs.HUMAN_RANGES, **vs.HUMAN_RANGES_FRONTAL)
    self._lk_h, self._lb_h, self._half = torch.zeros(J, 3), torch.zeros(J, 3), torch.zeros(J, 3)
    for i, j in enumerate(JOINTS):
        for s in range(3):
            (lo, hi), (blo, bhi) = ranges[j[2:]]["k"][s], ranges[j[2:]]["b"][s]
            self._lk_h[i, s], self._lb_h[i, s] = 0.5 * (math.log(lo) + math.log(hi)), 0.5 * (math.log(blo) + math.log(bhi))
            self._half[i, s] = 0.5 * (math.log(hi) - math.log(lo)) + math.log(cfg.band_widen)
    self._lk, self._lb = torch.log(self._k_old).expand(n, J).clone(), torch.log(self._b_old).expand(n, J).clone()
    self._v4_leg_load = lambda contact: sim.load
    self._init_v4(n, torch.device("cpu"), ranges)
    return self, sim


def _step(self, sim, extra=None, q_ref=None):
    n = len(sim.q)
    self.pre_physics_extra_action(torch.zeros(n, 2 * J) if extra is None else extra, sim.q.clone() if q_ref is None else q_ref)
    return sim._common_p_gains[:, self._idx].clone(), sim._common_d_gains[:, self._idx].clone()


def _random_run(module, steps=12, n=64, **kw):
    g = torch.Generator().manual_seed(2)
    self, sim = _law(n, module=module, **kw)
    out = []
    for _ in range(steps):
        sim.q = (0.25 * torch.randn(n, sim.q.shape[1], generator=g)).clamp(min=math.radians(-10.0))        # knee limit -10 deg
        sim.qd, sim.load = 2 * torch.randn(n, sim.q.shape[1], generator=g), 1.2 * torch.rand(n, 2, generator=g)
        kp, kd = _step(self, sim, torch.randn(n, 2 * J, generator=g), 0.3 * torch.randn(n, sim.q.shape[1], generator=g))
        out.append(torch.cat([kp, kd, self._imp[:, None], self._band[:, None], self._cocon[:, None], self._effort[:, None], self._metab[:, None],
                              sim.vic_ff_res_target], -1))
    return self, torch.stack(out)


# ---------------------------------------------------------------------------------------------------- 1. law
def test_off_bit_identical_to_base():
    base = _base_vs()
    new, a = _random_run(vs)
    old, b = _random_run(base)
    assert torch.equal(a, b)
    assert new.vic_state_dict() == old.vic_state_dict() and new._kpm_cols is None
    assert not [k for k in new.log_values() if "kpass" in k] and set(new._train_metrics) == set(old._train_metrics)
    c = vs.VicSteeringConfig()
    assert c.v4_kpass_min_angle_deg == {} and c.v4_kpass_min_angle_ramp_steps == 0


def test_only_the_knee_changes_and_true_kpass_in_the_prior():
    _, off = _random_run(vs)
    _, on = _random_run(vs, **ON)
    kd = [J + i for i in REST]
    assert torch.equal(on[..., REST], off[..., REST]) and torch.equal(on[..., kd], off[..., kd])          # other joints: kp and kd
    assert (on[..., KNEE] >= off[..., KNEE]).all() and (on[..., KNEE] > off[..., KNEE] + 1).any()
    self, sim = _law(1, **ON)
    sim.q[:] = 0.0
    sim.q[0, self._idx[KNEE]] = math.radians(-6.0)
    kp, kd_ = _step(self, sim)
    true_k, true_b = vs.vic4_passive_diag(self._v4_model, sim.q, self._idx)
    lk_c = torch.log(torch.tensor([math.sqrt(lo * hi) for lo, hi in (dict(vs.HUMAN_RANGES, **vs.HUMAN_RANGES_FRONTAL)[j[2:]]["k"][1] for j in JOINTS)]))
    band = (vs.vic4_dead_zone(torch.log(kp + true_k), lk_c, self._v4_h[:, 1]) / math.log(2.0)).clamp(max=4.0)
    assert abs(float(self._band[0]) - float(band.mean())) < 1e-4                                          # k_eff = kp + REAL k_pass
    # above 5 deg nothing changes
    for d in (5.0, 10.0, 40.0):
        (a, sa), (b, sb) = _law(1, **ON), _law(1)
        for s in (sa, sb):
            s.q[0, self._idx[KNEE]] = math.radians(d) + 1e-6
        x, y = _step(a, sa), _step(b, sb)
        assert torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])
    with pytest.raises(ValueError):
        _law(1, v4_kpass_min_angle_deg={"Hip_y": 5.0})


def test_ramp_fixed_and_state(monkeypatch):
    from protomotions.envs.base_env.env import BaseEnv
    N = 3200
    ramp = dict(ON, v4_kpass_min_angle_ramp_steps=N)

    def gains(self, sim):
        sim.q[:] = 0.0
        sim.q[:, self._idx[KNEE]] = math.radians(-6.0)
        self._fresh[:] = True
        kp, kd = _step(self, sim)
        return kp[0, KNEE], kd[0, KNEE]
    old, new = gains(*_law(1)), gains(*_law(1, **ON))
    assert (new[0] > 20 * old[0]).all()
    for steps, r in ((0, 0.0), (N // 2, 0.5), (N, 1.0), (2 * N, 1.0)):
        self, sim = _law(1, fixed=False, **ramp)
        self._kpm_steps = steps
        assert self.kpass_min_angle_blend() == r
        kp, kd = gains(self, sim)
        assert torch.allclose(kp, (1 - r) * old[0] + r * new[0], rtol=1e-5) and torch.allclose(kd, (1 - r) * old[1] + r * new[1], rtol=1e-5)
        if r in (0.0, 1.0):
            assert torch.equal(kp, (old if r == 0 else new)[0])
        assert self._kpm_steps == steps + 1 and abs(float(self.log_values()["vic_kpass/blend"]) - r) < 1e-6
    fixed, sim = _law(1, fixed=True, **ramp)                                          # evaluation: full from the first step
    assert torch.equal(gains(fixed, sim)[0], new[0]) and fixed.kpass_min_angle_blend() == 1.0
    # the switch the evaluation sets reaches _fixed
    monkeypatch.setenv("HC_VIC_FIXED", "1.0,0.0")
    assert vs.vic_fixed_from_env() == (1.0, 0.0)
    src = pathlib.Path(vs.__file__).read_text()
    assert src.index("self._fixed = fixed is not None") < src.index("self._init_v4(n, dev, ranges)")
    # resume through the env checkpoint; a parent state without the counter starts at 0
    self, sim = _law(1, fixed=False, **ramp)
    for _ in range(7):
        gains(self, sim)
    st = BaseEnv.get_state_dict(NS(motion_manager=None, _reward_curriculum=None, control_manager=NS(components={"steering": self})))
    assert st["vic_schedule"]["steering"]["kpass_min_angle_steps"] == 7
    res, _ = _law(1, fixed=False, **ramp)
    env2 = NS(motion_manager=None, _reward_curriculum=None, control_manager=NS(components={"steering": res}))
    BaseEnv.load_state_dict(env2, st)
    assert res._kpm_steps == 7
    st["vic_schedule"]["steering"].pop("kpass_min_angle_steps")
    BaseEnv.load_state_dict(env2, st)
    assert res._kpm_steps == 0


# ---------------------------------------------------------------------------------------------------- 2. recorded states
def _load():
    f = lambda p: [torch.load(x, map_location="cpu", weights_only=False) for x in sorted(pathlib.Path(ROLLOUT).glob(p))]
    c, g = f("chunk_*.pt"), f("gv1_chunk_*.pt")
    cat = lambda ch, k: torch.cat([x[k] for x in ch]).float()
    return dict(q=cat(g, "q"), qd=cat(g, "qd"), extra=cat(c, "vic_extra"), kp=cat(c, "vic_kp"), speed=cat(c, "cmd_speed"), root_v=cat(c, "root_vel"),
                drive=cat(g, "tau_drive"), elastic=cat(g, "tau_elastic"), grf=torch.cat([x["grf_sub"][:, :, :, 0, 2] for x in c]).float(), fz=cat(g, "foot_grf_w")[..., 2])


def _replay(d, s_const=None, **kw):
    """kp, kd [T, N, J] of the law on the recorded state sequence (s_const: constant stiffness output instead of the policy's)."""
    T, n = d["q"].shape[:2]
    self, sim = _law(n, **kw)
    load = (d["grf"][:, :, [0, 2]] + d["grf"][:, :, [1, 3]]).clamp(min=0) / self._bw
    load = torch.cat([load[:1], load[:-1]])                      # row t: state before step t, contact force after it
    kps, kds, w = [], [], []
    for t in range(T):
        sim.q, sim.qd, sim.load, sim.root_v = d["q"][t], d["qd"][t], load[t], d["root_v"][t]
        self._tar_speed = d["speed"][t]
        ex = d["extra"][t].clone()
        if s_const is not None:
            ex[:, :J] = {-1: -20.0, 0: 0.0, 1: 20.0}[s_const]                          # tanh(+-20) = +-1
        kp, kd = _step(self, sim, ex)
        kps.append(kp); kds.append(kd); w.append(self._v4_load.clone())
    return self, torch.stack(kps), torch.stack(kds), torch.stack(w)


@pytest.mark.skipif(not os.path.isdir(ROLLOUT), reason="rollout not on this machine")
def test_recorded_states():
    d = _load()
    T = len(d["q"])
    law, k0, b0, load = _replay(d)
    rec = d["kp"][..., law._idx]
    err = (torch.log(k0.clamp_min(1e-3)) - torch.log(rec.clamp_min(1e-3))).abs()[5:]
    print(f"\nreplayed old law against the recorded gains: |ln k - ln k_rec| knee median {err[..., KNEE].median():.2e} p95 {err[..., KNEE].flatten().quantile(.95):.2e},"
          f" all joints p95 {err.flatten()[::7].quantile(.95):.2e}")
    assert err[..., KNEE].flatten().quantile(0.95) < 1e-3
    law1, k1, b1, _ = _replay(d, **ON)
    assert torch.equal(k0[..., REST], k1[..., REST]) and torch.equal(b0[..., REST], b1[..., REST])
    ki = law._idx[KNEE]
    q, qd = d["q"][..., ki], d["qd"][..., ki]
    deg = torch.rad2deg(q)
    t = torch.arange(T)[:, None, None].expand_as(deg)
    walk, stance = t >= 300, load > 0.2                                              # [T, N, 2] full-stance load weight
    st = walk & stance
    print(f"stance samples {int(st.sum())}; knee flexion in stance p5 / 50 / 95 {[round(x, 2) for x in deg[st].quantile(torch.tensor([.05, .5, .95])).tolist()]} deg")
    kpt = vs.vic4_passive_diag(law._v4_model, d["q"].flatten(0, 1), law._idx)[0].view(T, -1, J)[..., KNEE]
    S = {s: (_replay(d, s)[1][..., KNEE], _replay(d, s, **ON)[1][..., KNEE]) for s in (-1, 0, 1)}
    print("knee k_p (N m/rad) old / new on recorded stance states with the knee within 0.5 deg of the angle (other angles as recorded; where none, knee set):")
    for a in (-6.0, 0.0, 2.0, 10.0):
        m = st & ((deg - a).abs() < 0.5)
        row = [f"s {s:+d}: {S[s][0][m].median():.2f} / {S[s][1][m].median():.2f}" for s in (-1, 0, 1)] if int(m.sum()) else ["no samples"]
        print(f"  {a:+.0f} deg n {int(m.sum())} k_pass {kpt[m].median() if int(m.sum()) else float('nan'):.0f} | " + " | ".join(row))
    # same, knee placed at the angle in every recorded stance posture (mid-stance leg), other joints as recorded
    pick = torch.nonzero(st.all(-1) | (st[..., 0]), as_tuple=False)[::97]
    P = d["q"][pick[:, 0], pick[:, 1]]
    print("knee k_p with the left knee placed at the angle in", len(P), "recorded stance postures (load 1, old / new):")
    table = {}
    for a in (-6.0, 0.0, 2.0, 10.0):
        row = []
        for s in (-1, 0, 1):
            v = []
            for kw in ({}, ON):
                law_, sim = _law(len(P), **kw)
                sim.q = P.clone(); sim.q[:, ki[0]] = math.radians(a); sim.load[:] = 1.0
                ex = torch.zeros(len(P), 2 * J); ex[:, :J] = 20.0 * s
                kp, kd = _step(law_, sim, ex)
                v += [kp[:, KNEE[0]].median().item(), kd[:, KNEE[0]].median().item()]
            row.append(f"s {s:+d}: k {v[0]:.2f} / {v[2]:.2f}  b {v[1]:.3f} / {v[3]:.3f}")
            table[(a, s)] = v
        print(f"  {a:+.0f} deg | " + " | ".join(row))
    for s in (-1, 0, 1):
        assert table[(10.0, s)][0] == table[(10.0, s)][2]
    assert table[(-6.0, 0)][0] < 1.0 < table[(-6.0, 0)][2] and table[(-6.0, 1)][2] > table[(-6.0, 0)][2] > table[(-6.0, -1)][2]
    # policy's real target from the recorded PhysX drive torque: mean over 8 substeps of kp (q* - q) - kd qd at the substep ends
    qm, vm = q[:-1] + 9 / 16 * (q[1:] - q[:-1]), qd[:-1] + 9 / 16 * (qd[1:] - qd[:-1])
    qref = (d["drive"][:-1][..., ki] + b0[:-1][..., KNEE] * vm) / k0[:-1][..., KNEE] + qm
    m = st[:-1] & (k0[:-1][..., KNEE] > 0.5)
    pct = torch.tensor([.01, .05, .25, .5, .75, .95, .99])
    f = lambda x: [round(v, 2) for v in x.quantile(pct).tolist()]
    print(f"knee target from tau_drive in stance (deg) p1 .. p99 {f(torch.rad2deg(qref[m]))}, inside the target range [-10, 150]: {((qref[m] > math.radians(-10.2)) & (qref[m] < math.radians(150))).float().mean():.4f}")
    e = qref - q[:-1]
    old = k0[:-1][..., KNEE] * e - b0[:-1][..., KNEE] * qd[:-1]
    new = k1[:-1][..., KNEE] * e - b1[:-1][..., KNEE] * qd[:-1]
    print(f"  stance: old kp {f(k0[:-1][..., KNEE][m])} new kp {f(k1[:-1][..., KNEE][m])}")
    print(f"  stance: new kp x (q* - q) {f((k1[:-1][..., KNEE] * e)[m])} N m; |new - old PD torque| {f((new - old).abs()[m])} N m; signed {f((new - old)[m])}")
    print(f"  per 1 of 100 ramp epochs: |jump| / 100 p50 / p99 {f((new - old).abs()[m] / 100)[3]} / {f((new - old).abs()[m] / 100)[6]} N m; recorded knee tau_elastic in stance {f(d['elastic'][:-1][..., ki][m])} N m")
    q0 = (t[:-1] >= 60) & (t[:-1] < 90) & stance[:-1]                                # quiet standing before the walk command (2-3 s)
    print(f"  standing 2-3 s: knee {f(deg[:-1][q0])} deg, new kp {f(k1[:-1][..., KNEE][q0])}, target {f(torch.rad2deg(qref[q0]))} deg, |jump| {f((new - old).abs()[q0])} N m")
    sw = walk[:-1] & ~stance[:-1]
    print(f"  swing: |new - old kp| p99 {(k1 - k0)[:-1][..., KNEE][sw].abs().quantile(.99):.3f} N m/rad")
    assert torch.isfinite(new).all()


# ---------------------------------------------------------------------------------------------------- 3. advantage mask
def test_mask():
    t, d = _streams()
    g = torch.Generator().manual_seed(4)
    mask = (torch.rand(t.shape, generator=g) > 0.3).float()
    t = torch.where(mask > 0, t, 0.1 * t)                                         # standing samples: other scales in both streams
    d = torch.where(mask > 0, d, 30 * d)
    P = lambda **k: AMPParametersConfig(discriminator_reward_w=0.2, **k)
    assert AMPParametersConfig().advantage_mask_key is None

    def run(p, m=None, **k):
        a = _agent(AMP, t, d, p, task_w=0.8)
        if m is not None:
            a.experience_buffer.amp_walk_mask = m
        return a, a.compute_advantages()["advantages"]
    off, r_off = run(P())
    assert torch.allclose(r_off, 0.8 * t + 0.2 * d, atol=1e-5) and "adv_norm/amp_mask_mean" not in off._stream_log
    for m in (mask, mask[..., None]):                                             # [T, N] and [T, N, 1]
        a, r = run(P(advantage_mask_key="amp_walk_mask"), m)
        assert torch.allclose(r, 0.8 * t + 0.2 * d * mask, atol=1e-5)
        assert torch.equal(a.experience_buffer.disc_returns, off.experience_buffer.disc_returns)      # critic target unmasked
    a, r = run(P(advantage_mask_key="amp_walk_mask", advantage_stream_balance=True), mask[..., None])
    amp, on = r - 0.8 * t, mask > 0
    rs = AMP.robust_scale
    share = float(rs(amp[on]) / (rs(amp[on]) + rs(0.8 * t[on])))
    print("masked balance: share", round(share, 4), {k: round(v, 3) for k, v in a._stream_log.items()})
    assert abs(share - 0.2) < 0.005 and abs(a._stream_log["adv_norm/balance_amp_share"] - 0.2) < 1e-4
    assert float(amp[~on].abs().max()) < 1e-6 and torch.equal(a.experience_buffer.disc_returns, off.experience_buffer.disc_returns)
    # all-zero mask: no AMP, finite, gain memory kept
    keep = a._amp_gain_ema
    a.experience_buffer.amp_walk_mask = torch.zeros_like(mask)
    r = a.compute_advantages()["advantages"]
    assert torch.allclose(r, 0.8 * t) and a._amp_gain_ema == keep and all(math.isfinite(v) for v in a._stream_log.values())
    a, r = run(P(advantage_mask_key="amp_walk_mask", advantage_stream_balance=True), torch.zeros_like(mask))
    assert torch.allclose(r, 0.8 * t) and a._amp_gain_ema is None
    with pytest.raises(KeyError, match="amp_walk_mask"):
        run(P(advantage_mask_key="amp_walk_mask"))
    with pytest.raises(ValueError, match="shape"):
        run(P(advantage_mask_key="amp_walk_mask"), mask[..., None].expand(-1, -1, 2))


def test_mask_from_the_experience_buffer_and_steering():
    from protomotions.agents.utils.data import ExperienceBuffer
    import inspect
    from protomotions.envs.control.human_target_steering import HumanTargetSteering
    b = ExperienceBuffer(5, 3, device=torch.device("cpu"))
    b.register_key("amp_walk_mask", shape=(1,))
    b.update_data("amp_walk_mask", 1, torch.ones(5, 1))
    a = AMP.__new__(AMP)
    a.config, a.experience_buffer = NS(amp_parameters=AMPParametersConfig(advantage_mask_key="amp_walk_mask")), b
    assert a.amp_advantage_mask(torch.zeros(3, 5)).sum(1).tolist() == [0.0, 5.0, 0.0]
    a.config.amp_parameters.advantage_mask_key = "nope"
    with pytest.raises(KeyError, match="nope"):
        a.amp_advantage_mask(torch.zeros(3, 5))
    assert "ctx.steering.amp_walk_mask = (self._tar_speed >= self.config.cadence_min_speed).float()[:, None]" in inspect.getsource(HumanTargetSteering.populate_context)


# ---------------------------------------------------------------------------------------------------- 4. head-less discriminator
def test_nohead_79_env_equals_motion_lib():
    if not pathlib.Path(AMASS).is_file():
        pytest.skip("AMASS pack not found")
    from protomotions.components.motion_lib import MotionLib, MotionLibConfig
    from protomotions.robot_configs.factory import robot_config
    ki = robot_config("human_model_v5_4").kinematic_info
    b, dn = list(ki.body_names), list(ki.dof_names)
    pairs, drop = amp_local.chain_option_ids(b, dn, amp_local.HUMAN_MODEL_V5_CHAIN_NOARM_NOHEAD_BODY_PAIRS, amp_local.HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES)
    keys = amp_local.key_body_ids_from_names(b, amp_local.HUMAN_MODEL_V5_KEY_BODIES_NOARM_NOHEAD)
    assert [(b[x], b[y]) for x, y in pairs] == [("Pelvis", "Chest")] and [b[k] for k in keys] == ["L_Ankle", "R_Ankle"]
    assert len(drop) == 45 and drop == amp_local.chain_option_ids(b, dn, amp_local.HUMAN_MODEL_V5_CHAIN_NOARM_BODY_PAIRS, amp_local.HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES)[1]
    assert 2 * amp_local.amp_local_frame_dim(59, 2, False, 1, 45) + 1 == 79
    ml = MotionLib(MotionLibConfig(motion_file=AMASS), device="cpu")
    dt, n = 1 / 30, 32
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, ml.num_motions(), (n,), generator=g)
    tm = ml.motion_lengths[ids] * (0.1 + 0.8 * torch.rand(n, generator=g))
    opt = dict(key_body_ids=keys, include_dof_vel=False, chain_body_pairs=pairs, drop_dof_ids=drop)
    e = amp_local.compute_amp_local_obs_from_motion_lib(ml, ids, tm, dt=dt, **opt)
    s0, s1 = ml.get_motion_state(ids, tm), ml.get_motion_state(ids, (tm - dt).clamp(min=0.0))
    F = ("rigid_body_pos", "rigid_body_rot", "rigid_body_vel", "rigid_body_ang_vel", "dof_pos", "dof_vel")

    def env_obs(cur):
        return amp_local.compute_amp_local_obs_from_state(**{k: cur[k] for k in F}, ground_heights=torch.zeros(n), **{f"historical_{k}": getattr(s1, k)[:, None] for k in F},
                                                          historical_ground_heights=torch.zeros(n, 1), **opt)
    cur = {k: getattr(s0, k).clone() for k in F}
    a = env_obs(cur)
    assert e.shape == (n, 78) and torch.equal(a, e) and torch.isfinite(e).all()
    for k in ("rigid_body_pos", "rigid_body_rot"):                                        # moving the head changes nothing
        cur[k][:, b.index("Head")] = cur[k][:, 0]
    assert torch.equal(env_obs(cur), a)
