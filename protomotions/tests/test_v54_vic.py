"""CPU tests of the VIC on the v5.4 human-target teacher (2026-12-20, human_target_vic.py, recipes v54_ft_vic_r1 / v54_ft_posesym_vic_r1).

Written before the combined class: VIC off = the fixed-PD teacher exactly, s = b = 0 at the end law = the documented human-centre
mapping, 79 actor outputs, HC_VIC_FIXED for evaluation, schedule state in the env checkpoint, plant passive stiffness of the v5.x
body (per-component exponent ceiling)."""
import dataclasses
import math
from types import SimpleNamespace as NS

import pytest
import torch

from protomotions.envs.control import vic_steering as vs
from protomotions.envs.control.human_target_steering import HumanTargetSteering, HumanTargetSteeringConfig
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering, HumanTargetSymSteeringConfig
from protomotions.envs.control.human_target_vic import (HumanTargetSymVicSteering, HumanTargetSymVicSteeringConfig,
                                                         HumanTargetVicSteering, HumanTargetVicSteeringConfig)

JOINTS = vs.VicSteeringConfig.vic_joints
J = len(JOINTS)


# ---------------------------------------------------------------- structure
def test_config_has_both_parents_fields_with_teacher_defaults():
    names = {f.name for f in dataclasses.fields(HumanTargetVicSteeringConfig)}
    assert {f.name for f in dataclasses.fields(HumanTargetSteeringConfig)} <= names
    assert {f.name for f in dataclasses.fields(vs.VicSteeringConfig)} <= names
    c = HumanTargetVicSteeringConfig()
    assert c.v4_moment_source == "solver" and c.body_mass == 63.314          # the teacher's values for the shared names
    assert c._target_.endswith("human_target_vic.HumanTargetVicSteering") and c.vic_law == "v2"
    s = HumanTargetSymVicSteeringConfig()
    assert {f.name for f in dataclasses.fields(HumanTargetSymSteeringConfig)} <= {f.name for f in dataclasses.fields(type(s))}
    assert s._target_.endswith("HumanTargetSymVicSteering")


def test_method_order():
    mro = HumanTargetVicSteering.__mro__
    assert mro.index(HumanTargetSteering) < mro.index(vs.VicSteering) < mro.index(vs.CadenceGaitPercentSteering)
    mro = HumanTargetSymVicSteering.__mro__
    assert mro[1] is HumanTargetSymSteering and mro[2] is HumanTargetVicSteering
    assert HumanTargetSymVicSteering._update_symmetry is HumanTargetSymSteering._update_symmetry
    assert HumanTargetVicSteering.update_gait is HumanTargetSteering.update_gait                     # teacher gait events
    assert HumanTargetVicSteering.pre_physics_extra_action is vs.VicSteering.pre_physics_extra_action


def test_setup_sim_and_log_values_take_both(monkeypatch):
    calls = []
    monkeypatch.setattr(HumanTargetSteering, "_setup_sim", lambda self: calls.append("ht"))
    monkeypatch.setattr(vs.VicSteering, "_setup_sim", lambda self: calls.append("vic"))
    self = object.__new__(HumanTargetVicSteering)
    self._setup_sim()
    assert calls == ["ht", "vic"]
    self._log_cache, self._train_metrics = {"v50/a": 1}, {"env/vic_gait/b": 2}
    assert self.log_values() == {"v50/a": 1, "env/vic_gait/b": 2}


def test_action_size_79():
    from protomotions.envs.base_env.env import BaseEnv
    env = NS(simulator=NS(num_act=59), control_manager=NS(components={"steering": NS(extra_action_dim=2 * J)}))
    assert BaseEnv.get_action_size(env) == 79
    from protomotions.robot_configs.factory import robot_config
    from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 as b
    rc = robot_config("human_model_v5_4")
    cfg = NS(model=NS(actor=NS(num_out=59, mu_model=NS(num_out=59), logstd_slices=None)))
    b.vic_actor(cfg, rc)
    assert rc.number_of_actions == 59 and cfg.model.actor.num_out == 79 and cfg.model.actor.mu_model.num_out == 79
    assert cfg.model.actor.logstd_slices == [[59, 69, -1.2]]


# ---------------------------------------------------------------- gains (stub simulator, as test_vic_v4)
class _Dof:
    def __init__(self, q, qd):
        self.dof_pos, self.dof_vel = q, qd

    def convert_to_common(self, _):
        return self


def _stub(alpha, beta, n=4, k_pass=0.0, **kw):
    ndof = J + 2
    cfg = vs.VicSteeringConfig(vic_joints=JOINTS, vic_law="v4", delta_tau_up_s=0.05, delta_tau_down_s=0.15, frontal_human_ref=True,
                               v4_band_margin=1.0, v4_late_anchor=False, v4_prior_substep=True, tau_res_scale=0.33, **kw)
    z = lambda: torch.zeros(n, ndof)
    sim = NS(_common_p_gains=z(), _common_d_gains=z(), vic_ff_prior=z(), vic_ff_res_target=z(), vic_ff_res=z(), vic_prior_kgap=z(),
             vic_prior_bgap=z(), data_conversion=None, human_active_torques=z())
    sim._human_joint_model = NS(a=torch.zeros(1, ndof), offset=torch.full((1,), -50.0), energy_scale=torch.zeros(1), exp_cap=1e6,
                                rest=torch.zeros(ndof), k_negative=torch.full((ndof,), k_pass), k_positive=torch.full((ndof,), k_pass),
                                spring_cap=1e9, damping=torch.zeros(ndof))
    g = torch.Generator().manual_seed(1)
    sim.q, sim.qd = 0.3 * torch.randn(n, ndof, generator=g), torch.randn(n, ndof, generator=g)
    sim._get_simulator_dof_state = lambda: _Dof(sim.q, sim.qd)
    sim.get_robot_state = lambda: NS(rigid_body_vel=torch.ones(n, 3, 3), rigid_body_pos=torch.zeros(n, 3, 3))
    env = NS(simulator=sim, dt=1 / 30, progress_buf=torch.full((n,), 10))
    self = object.__new__(HumanTargetVicSteering)
    self.config, self.env = cfg, env
    self._idx, self._leg = torch.arange(J), torch.tensor([0 if j.startswith("L_") else 1 for j in JOINTS])
    self._k_old = torch.tensor([146.3, 99.3, 78.9, 146.3, 99.3, 78.9, 113.7, 113.7, 13.7, 13.7])      # v5.4 PD table (rounded)
    self._b_old = self._k_old / 10
    self._tau_max = torch.tensor([180.8, 200.0, 150.0, 180.8, 200.0, 150.0, 81.0, 81.0, 30.0, 30.0])
    self._tar_speed = torch.full((n,), 1.0)
    self.alpha, self.beta, self._fixed = alpha, beta, True
    self._beta_hold_m = torch.zeros(J)
    self._gain_log_path, self._sim_ready, self._fresh_stance = None, True, False
    self._write_gains = lambda: None
    self._log = lambda: None
    self._advance_schedule = lambda: None
    self._sag, self._bw, self._mean_k = torch.arange(6), 63.3 * 9.81, torch.zeros(3, J)
    self._stance = torch.ones(n, 2, dtype=torch.bool)
    self._fresh = torch.ones(n, dtype=torch.bool)
    ranges = dict(vs.HUMAN_RANGES, **vs.HUMAN_RANGES_FRONTAL)
    self._lk_h, self._lb_h, self._half = torch.zeros(J, 3), torch.zeros(J, 3), torch.zeros(J, 3)
    for i, j in enumerate(JOINTS):
        for s in range(3):
            (lo, hi), (blo, bhi) = ranges[j[2:]]["k"][s], ranges[j[2:]]["b"][s]
            self._lk_h[i, s], self._lb_h[i, s] = 0.5 * math.log(lo * hi), 0.5 * math.log(blo * bhi)
            self._half[i, s] = 0.5 * math.log(hi / lo) + math.log(cfg.band_widen)
    self._lk, self._lb = torch.log(self._k_old).expand(n, J).clone(), torch.log(self._b_old).expand(n, J).clone()
    self._v4_leg_load = lambda contact: sim.load
    self._init_v4(n, torch.device("cpu"), ranges)
    sim.load = torch.ones(n, 2)
    return self, sim


def _act(n, s, b):
    return torch.cat([torch.full((n, J), float(s)) if not torch.is_tensor(s) else s, torch.full((n, J), float(b))], -1)


def test_vic_off_is_the_fixed_pd_teacher():
    """alpha = 0, beta = 1 (start of the warm start, or HC_VIC_FIXED=0,1): written gains = the teacher's PD table for ANY s, no gap
    prior, and b = 0 gives no feed-forward target: the plant sees the fixed-PD teacher."""
    for s in (0.0, 0.9, -0.9, torch.randn(4, J) * 3):
        self, sim = _stub(alpha=0.0, beta=1.0)
        self.pre_physics_extra_action(_act(4, s, 0.0), torch.randn(4, J + 2))
        assert torch.equal(sim._common_p_gains[:, :J], self._k_old.expand(4, J))
        assert torch.allclose(sim._common_d_gains[:, :J], self._b_old.expand(4, J), rtol=1e-6)
        assert torch.equal(sim.vic_ff_res_target, torch.zeros_like(sim.vic_ff_res_target))
        assert float(sim.vic_prior_kgap.abs().max()) < 1e-4 and float(sim.vic_prior_bgap.abs().max()) < 1e-5
        assert torch.equal(sim.vic_ff_prior, torch.zeros_like(sim.vic_ff_prior))


def test_beta1_substep_prior_keeps_teacher_torque_while_alpha_moves():
    """alpha 0.4 (gains part-way to the human law), beta 1: drive + substep gap prior = teacher PD torque at any substep state."""
    from protomotions.robot_configs.human_model.common.dynamics import _vic_prior_substep
    self, sim = _stub(alpha=0.4, beta=1.0)
    self.pre_physics_extra_action(_act(4, torch.randn(4, J), 0.0), torch.zeros(4, J + 2))
    kp, kd = sim._common_p_gains[:, :J], sim._common_d_gains[:, :J]
    assert not torch.allclose(kp, self._k_old.expand(4, J))
    cmd, q, qd = torch.randn(4, J), torch.randn(4, J), torch.randn(4, J)
    tau = kp * (cmd - q) - kd * qd + _vic_prior_substep(sim.vic_ff_prior[:, :J], sim.vic_prior_kgap[:, :J], sim.vic_prior_bgap[:, :J], cmd, q, qd)
    assert torch.allclose(tau, self._k_old * (cmd - q) - self._b_old * qd, atol=1e-3)


def test_s_b_zero_at_end_law_is_the_human_centre():
    """alpha 1, beta 0, s = b = 0, loaded legs (stance): k_tot = k_c (HMV-ImpRef stance centre), k_p = max(k_c - k_pass, 0.02 k_c),
    b_tot = b_c, no feed-forward; s = +-1 reaches exactly the ends of the human range (H = h, v4_band_margin 1)."""
    ranges = dict(vs.HUMAN_RANGES, **vs.HUMAN_RANGES_FRONTAL)
    kc = torch.tensor([math.sqrt(lo * hi) for lo, hi in (ranges[j[2:]]["k"][1] for j in JOINTS)])
    bc = torch.tensor([math.sqrt(lo * hi) for lo, hi in (ranges[j[2:]]["b"][1] for j in JOINTS)])
    for k_pass in (0.0, 40.0):
        self, sim = _stub(alpha=1.0, beta=0.0, k_pass=k_pass)
        self.pre_physics_extra_action(_act(4, 0.0, 0.0), torch.zeros(4, J + 2))
        want = torch.maximum(kc - k_pass, 0.02 * kc)
        assert torch.allclose(sim._common_p_gains[:, :J], want.expand(4, J), rtol=1e-5)
        assert torch.allclose(sim._common_d_gains[:, :J], bc.expand(4, J), rtol=1e-5)          # b_pass = 0 in the stub
        assert torch.equal(sim.vic_ff_res_target, torch.zeros_like(sim.vic_ff_res_target))
        assert float(sim.vic_prior_kgap.abs().max()) == 0.0
    for s, end in ((20.0, 1), (-20.0, 0)):                       # tanh(+-20) = +-1; fresh step: filter starts at the command
        self, sim = _stub(alpha=1.0, beta=0.0)
        self.pre_physics_extra_action(_act(4, s, 0.0), torch.zeros(4, J + 2))
        edge = torch.tensor([ranges[j[2:]]["k"][1][end] for j in JOINTS], dtype=torch.float)
        assert torch.allclose(sim._common_p_gains[:, :J], edge.expand(4, J), rtol=1e-4)


def test_feed_forward_scale_is_contract():
    self, sim = _stub(alpha=1.0, beta=0.0)
    self.pre_physics_extra_action(_act(4, 0.0, 20.0), torch.zeros(4, J + 2))      # tanh(20) = 1
    assert torch.allclose(sim.vic_ff_res_target[:, :J], (0.33 * self._tau_max).expand(4, J))


# ---------------------------------------------------------------- evaluation switch and schedule state
def test_hc_vic_fixed(monkeypatch):
    monkeypatch.delenv("HC_VIC_FIXED", raising=False)
    assert vs.vic_fixed_from_env() is None
    monkeypatch.setenv("HC_VIC_FIXED", "1,0")
    assert vs.vic_fixed_from_env() == (1.0, 0.0)
    for bad in ("1", "1;0", "1.5,0", "1,0,0"):
        monkeypatch.setenv("HC_VIC_FIXED", bad)
        with pytest.raises(ValueError):
            vs.vic_fixed_from_env()
    # a fixed schedule does not move and is not overwritten by a restored checkpoint state
    self, _ = _stub(alpha=1.0, beta=0.0)
    del self._advance_schedule
    cfg = self.config
    self._steps, self._fall_acc, self._fall_sum, self._fall_base, self._fall_ema, self._held = 0, 0, 0.0, None, None, 0
    self.env.terminate_buf = torch.zeros(4, dtype=torch.bool)
    for _ in range(cfg.baseline_steps + 50):
        vs.VicSteering._advance_schedule(self)
    assert (self.alpha, self.beta) == (1.0, 0.0)
    self.load_vic_state_dict(dict(alpha=0.2, beta=1.0, steps=7, fall_base=0.1, fall_ema=0.1, fall_sum=1.0, held=3))
    assert (self.alpha, self.beta, self._steps) == (1.0, 0.0, 7)


def test_schedule_moves_and_round_trips_through_the_env_state():
    from protomotions.envs.base_env.env import BaseEnv
    self, _ = _stub(alpha=0.0, beta=1.0)
    del self._advance_schedule
    self._fixed = False
    self._steps, self._fall_acc, self._fall_sum, self._fall_base, self._fall_ema, self._held = 0, 0, 0.0, None, None, 0
    for _ in range(self.config.baseline_steps + 90):
        vs.VicSteering._advance_schedule(self)
    assert self.alpha == pytest.approx(90 / 9000) and self.beta == 1.0
    env = NS(motion_manager=None, _reward_curriculum=None, control_manager=NS(components={"steering": self, "other": NS()}))
    st = BaseEnv.get_state_dict(env)
    assert set(st) == {"vic_schedule"} and st["vic_schedule"]["steering"]["steps"] == self.config.baseline_steps + 90
    fresh, _ = _stub(alpha=0.0, beta=1.0)
    fresh._fixed = False
    env2 = NS(motion_manager=None, _reward_curriculum=None, control_manager=NS(components={"steering": fresh}))
    BaseEnv.load_state_dict(env2, st)
    assert fresh.alpha == self.alpha and fresh._steps == self._steps and fresh._fall_base == self._fall_base
    no_vic = NS(motion_manager=None, _reward_curriculum=None, control_manager=NS(components={"steering": NS()}))
    assert BaseEnv.get_state_dict(no_vic) == {}                                       # teacher run: env state unchanged
    BaseEnv.load_state_dict(no_vic, {})


# ---------------------------------------------------------------- plant passive part on the v5.4 body
def _v54_model():
    from protomotions.robot_configs.factory import robot_config
    from protomotions.robot_configs.human_model.common.dynamics import HumanJointModel
    from protomotions.robot_configs.human_model.common.integration import apply_metadata, selected_model_parameters
    from protomotions.robot_configs.human_model.common.profile import load_profile
    rc = robot_config("human_model_v5_4")
    apply_metadata(rc)
    m = HumanJointModel(load_profile("human_model_v5_4"), rc.kinematic_info.dof_names, "cpu", **selected_model_parameters(rc))
    for a in ("a", "offset", "energy_scale", "rest", "k_negative", "k_positive", "z_max"):
        setattr(m, a, getattr(m, a).double())
    return m, list(rc.kinematic_info.dof_names)


def test_passive_part_follows_the_v54_force_law():
    """k_pass = -d tau_elastic / dq (diagonal) and tau_pass = tau_elastic of HumanJointModel.elastic_torque on v5.4, which has the
    per-component exponent ceiling (v5.1 J3): the old global-cap code was off by up to 500 N m/rad here."""
    m, names = _v54_model()
    assert m.has_component_ceiling
    idx = torch.tensor([names.index(j) for j in JOINTS])
    q = ((torch.rand(300, len(names), generator=torch.Generator().manual_seed(0)) - 0.5) * 1.2).double().requires_grad_(True)
    tau = m.elastic_torque(q)
    diag = torch.stack([-torch.autograd.grad(tau[:, j].sum(), q, retain_graph=True)[0][:, j] for j in idx.tolist()], -1)
    k, _ = vs.vic4_passive_diag(m, q.detach(), idx)
    assert torch.allclose(k, diag, rtol=1e-9, atol=1e-8)
    assert torch.allclose(vs.vic4_passive_torque(m, q.detach(), idx), tau.detach()[:, idx], atol=1e-9)


# ---------------------------------------------------------------- recipes
def test_recipes():
    from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 as b
    from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1 as ab
    v = b.VIC
    assert (v["vic_law"], v["v4_band_margin"], v["tau_res_scale"], v["alpha_init"], v["beta_init"], v["schedule"]) == ("v4", 1.0, 0.33, 0.0, 1.0, True)
    assert (v["alpha_steps"], v["beta_steps"], v["v4_prior_substep"], v["v4_passive"]) == (9000, 9000, True, True)
    assert {k: w for k, (_, _, w) in b.VIC_REWARDS.items()} == {"vic_imp_prior": 0.1, "vic_cocontraction": 0.03}
    assert ab.VIC is b.VIC and ab._a.__name__.endswith("v54_ft_posesym_r1")
    cfg = NS(control_components={"steering": HumanTargetSymSteeringConfig(cadence_f0_slope=0.824)}, reward_components={})
    b.add_vic(cfg, HumanTargetSymVicSteeringConfig)
    st = cfg.control_components["steering"]
    assert isinstance(st, HumanTargetSymVicSteeringConfig) and st.cadence_f0_slope == 0.824 and st.vic_law == "v4"
    assert st.sym_joints == HumanTargetSymSteeringConfig().sym_joints and set(cfg.reward_components) == set(b.VIC_REWARDS)
