"""CPU tests of the gv2t focus follow-ups (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets).

1. focus terms (human_target_focus.py): the three gated focus scores equal an independent recomputation from the parent terms'
   stride features and target tables (numpy: speed interpolation, cadence widening, 0.5 K + 0.5 linear with span 8, leg mean, gate);
   attribute names do not collide; the combined class puts the focus mixin first and every method calls super();
2. ws344 adapter option ws_arm_shift_scale_schedule: default (None) output identical to the committed adapter before the option
   (git HEAD~ text loaded as a module), and the multiplier ramps 1 -> 0 over the schedule's env steps.
"""
import hashlib
import importlib.util
import inspect
import os
import re
import subprocess
import types

import numpy as np
import pytest
import torch

from protomotions.envs import ws344_adapter
from protomotions.envs.control import (cadence_gait_prior, cadence_steering, gait_symmetry, human_target_focus, human_target_sagittal,
                                       human_target_steering, human_target_sym, human_target_upper, human_target_vic, human_target_vicgap,
                                       human_target_wsref, human_target_wsref_r2, vic_steering)
from protomotions.envs.control.human_target_focus import (FOCUS, FOCUS_IDX, HumanTargetFocusSteering,
                                                          HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering,
                                                          HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig, focus_leg_scores)
from protomotions.envs.control.human_target_sagittal import SAG_FEATS, HumanTargetSagittalSteering
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering
from protomotions.envs.control.human_target_upper import FEATS, HumanTargetUpperSteering

E02 = "/home/ghlee/human-plant-v2/output/261221/e02_teacher_v54_gv2_targets"
SAG = f"{E02}/data/sagittal_targets_design_r1.npz"
UPPER = "/home/ghlee/human-plant-v2/output/261220/e09_teacher_v54_upper_body/data/upper_targets_vc_design_r2.npz"
PM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAP = os.path.join(PM, "examples/experiments/steering/data/ws344_v36_to_v54_map.json")
have_targets = all(os.path.isfile(f) for f in (SAG, UPPER))


# ---------------------------------------------------------------------------------------------------- 1. focus terms
def _np_score(z, span=8.0):
    return 0.5 / (1 + z ** 2 / 2) + 0.5 * np.clip(1 - np.abs(z) / span, 0, 1)


def test_feature_names_and_columns():
    assert FOCUS_IDX == {"knee_landing_focus": (SAG_FEATS.index("knee_loading_peak"), SAG_FEATS.index("knee_at_landing")),
                         "head_focus": (FEATS.index("head_pitch_rom"), FEATS.index("head_roll_rom")),
                         "thorax_focus": (FEATS.index("thorax_tilt_rom"), FEATS.index("thorax_lean_mean"))}
    z = torch.tensor([[[0.0, 3.0, 9.0], [-2.0, 0.5, 1.0]]])
    got = focus_leg_scores(z, (0, 1), 0.5, 8.0).numpy()
    assert np.allclose(got, _np_score(z.numpy()[..., :2]).mean(-1), atol=1e-6)
    # steeper than the parent span: slope per SD on the linear part 0.5 / 8 vs 0.5 / 16
    a, b = focus_leg_scores(torch.tensor([[[3.0, 3.0]]]), (0, 1)), focus_leg_scores(torch.tensor([[[4.0, 4.0]]]), (0, 1))
    assert float(a - b) > 0.5 / 8


class _Parent(HumanTargetUpperSteering, HumanTargetSagittalSteering):
    """Stand-in for the gv2t parents: compute_scores sets _sg_z / _u_z with the REAL sagittal / upper z code."""

    def compute_scores(self):
        _, self._sg_z = self.sagittal_leg_scores()
        _, self._u_z = self.upper_leg_scores()
        return {}


class _Focus(HumanTargetFocusSteering, _Parent):
    pass


def _stub(n, rng, speed):
    s = _Focus.__new__(_Focus)
    s.config = HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig(upper_shape=False)
    s._tar_speed = torch.tensor(speed, dtype=torch.float32)
    ratio = torch.tensor(rng.uniform(0.8, 1.2, n), dtype=torch.float32)
    s.target_ratio = lambda: ratio
    d = np.load(SAG)
    T = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32))
    s._sg_T = {k: T(k) for k in ("speed", "feat_mean", "feat_sd")}
    u = np.load(UPPER)
    U = lambda k: torch.tensor(np.asarray(u[k], dtype=np.float32))
    s._U = {k: U(k) for k in ("speed", "feat_mean", "feat_sd", "sh_shape", "sh_shape_sd")}
    s._sg_feat = torch.tensor(rng.normal(0, 1, (n, 2, len(SAG_FEATS))) * d["feat_sd"][1] * 3 + d["feat_mean"][1], dtype=torch.float32)
    s._u_feat = torch.tensor(rng.normal(0, 1, (n, 2, len(FEATS) - 1)) * u["feat_sd"][0, :-1] * 3 + u["feat_mean"][0, :-1], dtype=torch.float32)
    s._arm_lag = torch.tensor(rng.normal(2, 5, (n, 2)), dtype=torch.float32)
    s._sg_ok = torch.tensor(rng.random((n, 2)) > 0.2)
    s._u_ok = torch.tensor(rng.random((n, 2)) > 0.2)
    s._valid = torch.tensor(rng.random((n, 2)) > 0.2)
    s._walk = s._tar_speed >= s.config.cadence_min_speed
    s._startup = torch.tensor(rng.random(n) > 0.7) & s._walk
    s._match = torch.tensor(rng.uniform(0.5, 1.0, n), dtype=torch.float32)
    s._no_steps = torch.tensor(rng.random(n) > 0.9)
    return s, d, u


def _np_targets(speed_tab, mean, sd, v, ratio, gain, low, low_tol, clamp_ends):
    x = np.clip(v, speed_tab[0], speed_tab[-1]) if clamp_ends else v
    mu = np.stack([np.array([np.interp(xi, speed_tab, mean[:, j]) for j in range(mean.shape[1])]) for xi in x])
    sdv = np.stack([np.array([np.interp(xi, speed_tab, sd[:, j]) for j in range(sd.shape[1])]) for xi in x])
    k = (1 + gain * np.abs(ratio - 1)) * np.where(v < low, low_tol, 1.0)
    return mu, sdv * k[:, None]


@pytest.mark.skipif(not have_targets, reason="target files not on this machine")
def test_focus_equals_recomputation_from_parent_features():
    rng = np.random.default_rng(7)
    n = 64
    speed = rng.uniform(0.3, 1.6, n)
    s, d, u = _stub(n, rng, speed)
    out = s.compute_scores()
    c = s.config
    ratio = s.target_ratio().numpy()
    v = speed.astype(np.float32)
    # sagittal z (speed linear between 0.8 / 1.0 / 1.4, clamped at the ends; x1.5 below 0.65 m/s)
    mu, tol = _np_targets(d["speed"], d["feat_mean"], d["feat_sd"], v, ratio, c.ratio_tolerance_gain, 0.65,
                          human_target_steering.LOW_SPEED_TOL, True)
    z_sg = (s._sg_feat.numpy() - mu[:, None]) / tol[:, None]
    # upper z (1.0 / 1.4 m/s, clamped; x1.5 below 0.85 m/s); lag column = the opposite-leg arm lag (flip)
    mu_u, tol_u = _np_targets(u["speed"], u["feat_mean"], u["feat_sd"], v, ratio, c.ratio_tolerance_gain, 0.85,
                              human_target_steering.LOW_SPEED_TOL, True)
    xu = np.concatenate([s._u_feat.numpy(), s._arm_lag.flip(-1).numpy()[..., None]], -1)
    z_u = (xu - mu_u[:, None]) / tol_u[:, None]
    zsrc = {"sagittal": z_sg, "upper": z_u}
    oksrc = {"sagittal": s._sg_ok.numpy(), "upper": s._u_ok.numpy()}
    for k, (src, feats) in FOCUS.items():
        cols = [(SAG_FEATS if src == "sagittal" else FEATS).index(f) for f in feats]
        leg = _np_score(zsrc[src][..., cols], 8.0).mean(-1)                                   # [N, 2]
        valid = s._valid.numpy() & oksrc[src]
        r = np.where(valid, leg, s._startup.numpy()[:, None].astype(np.float32)).mean(-1)
        r = r * s._match.numpy() * (~s._no_steps.numpy())
        want = np.where(s._walk.numpy(), r, 1.0)
        assert np.allclose(out[k].numpy(), want, atol=2e-5), (k, np.abs(out[k].numpy() - want).max())
    # the parent z itself matches (the focus reuses it, nothing recomputed differently)
    assert np.allclose(s._sg_z.numpy(), z_sg, atol=1e-4) and np.allclose(s._u_z.numpy(), z_u, atol=1e-4)


@pytest.mark.skipif(not have_targets, reason="target files not on this machine")
def test_focus_log_accumulator(monkeypatch, capsys):
    rng = np.random.default_rng(3)
    n = 8
    s, _, _ = _stub(n, rng, np.full(n, 1.2))
    s._sg_ok[:] = True; s._u_ok[:] = True
    s.env = types.SimpleNamespace(progress_buf=torch.full((n,), 300), dt=1 / 30)
    s.walk_stats_warmup_s = 3.0
    s._log_cache = {}
    s._fc_acc = torch.zeros(1 + len(FOCUS) + 6, dtype=torch.float64)
    monkeypatch.setattr(_Parent, "step", lambda self: None, raising=False)
    monkeypatch.setattr(_Parent, "epoch_log", lambda self, epoch: None, raising=False)
    out = s.compute_scores()
    s._fc_last = {k: out[k] for k in FOCUS}
    s.step()
    s.epoch_log(5)
    txt = capsys.readouterr().out
    assert "[v50_focus] epoch 5" in txt
    for k in FOCUS:
        assert abs(float(s._log_cache[f"v50/focus_{k}"]) - float(out[k].mean())) < 1e-5
    assert abs(float(s._log_cache["v50/focus_absz_head_pitch_rom"]) - float(s._u_z[..., FEATS.index("head_pitch_rom")].abs().mean())) < 1e-5


def _assigned(module):
    return set(re.findall(r"self\.(_\w+)\s*(?:\[[^\]]*\])?\s*(?:[+\-*/|&]?=)(?!=)", inspect.getsource(module)))


def test_no_attribute_collisions():
    new = _assigned(human_target_focus) - {"_log_cache"}
    for m in [vic_steering, human_target_steering, human_target_sym, human_target_vic, gait_symmetry, cadence_gait_prior, cadence_steering,
              human_target_upper, human_target_vicgap, human_target_wsref, human_target_wsref_r2, human_target_sagittal]:
        clash = new & _assigned(m)
        assert not clash, f"focus vs {m.__name__}: {sorted(clash)}"


def test_combined_mro_and_config():
    mro = [c.__name__ for c in HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering.__mro__]
    assert mro[1:3] == ["HumanTargetFocusSteering", "HumanTargetWsGroupUpperFrontalSagittalVicSteering"]
    for meth in ("__init__", "compute_scores", "step", "epoch_log"):
        assert "super()." in inspect.getsource(HumanTargetFocusSteering.__dict__[meth])
    c = HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig()
    assert c._target_.endswith("human_target_focus.HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering")
    assert (c.focus_span, c.focus_linear_mix) == (8.0, 0.5)
    for f in ("ws_groups", "upper_targets_file", "frontal_targets_file", "sagittal_targets_file", "vic_law", "sym_joints"):
        assert hasattr(c, f), f


# ---------------------------------------------------------------------------------------------------- 2. adapter schedule
def _committed_adapter():
    """ws344_adapter.py as committed before the schedule option (a3cd44c), loaded as a separate module."""
    src = subprocess.check_output(["git", "-C", PM, "show", "a3cd44c:protomotions/envs/ws344_adapter.py"], text=True)
    assert "ws_arm_shift_scale_schedule" not in src
    spec = importlib.util.spec_from_loader("ws344_adapter_a3cd44c", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, "ws344_adapter_a3cd44c.py", "exec"), mod.__dict__)
    return mod


def _env(n, steps):
    return types.SimpleNamespace(progress_buf=torch.tensor(steps), dt=1 / 30)


@pytest.mark.skipif(not os.path.isfile(MAP), reason="map file missing")
def test_default_identical_to_committed_adapter(monkeypatch):
    monkeypatch.delenv("HC_WS_ARM_SHIFT_MULT", raising=False)
    old = _committed_adapter()
    g = torch.Generator().manual_seed(0)
    n = 16
    a = torch.randn(n, 59, generator=g) * 1.5
    st, dp = torch.rand(59, generator=g) * 100, torch.rand(59, generator=g) * 5
    env1, env2 = _env(n, list(range(0, 160, 10))), _env(n, list(range(0, 160, 10)))
    for e1, e2 in ((env1, env2), (None, None)):
        r_new = ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=e1)
        r_new2 = ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=e1, ws_arm_shift_scale_schedule=None)
        r_old = old.v36_workshop_pd_action(a, MAP, st, dp, env=e2)
        for k in r_old:
            assert torch.equal(r_new[k], r_old[k]) and torch.equal(r_new2[k], r_old[k]), k
    assert not hasattr(env1, "_ws_shift_env_steps")


@pytest.mark.skipif(not os.path.isfile(MAP), reason="map file missing")
def test_shift_schedule_ramps_to_zero(capsys, monkeypatch):
    monkeypatch.delenv("HC_WS_ARM_SHIFT_MULT", raising=False)
    g = torch.Generator().manual_seed(1)
    n, N = 8, 80
    a = torch.randn(n, 59, generator=g)
    st, dp = torch.ones(59), torch.ones(59)
    env = _env(n, [120] * n)                               # past the 2 s reset ramp: per-env ramp 1
    ramp = ws344_adapter.arm_ramp(env, MAP)
    for clock in (0, 8, 40, 72, 80, 160):
        env.hc_train_step_count = clock                    # set by the agent before each training rollout step
        m_want = max(0.0, 1.0 - clock / N)
        for _ in range(3):                                 # repeated calls (eval rollout, distill path) do not advance the ramp
            got = ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=env, ws_arm_shift_scale_schedule=N)["processed_action"]
            want = ws344_adapter.clip_new(ws344_adapter.map_old_to_new(ws344_adapter.old_targets(a, MAP, ramp * m_want), MAP), MAP)
            assert torch.allclose(got, want, atol=1e-6), clock
    # at multiplier 0 the shifted DOFs carry no shift (only the atanh-limit clamp)
    q0 = ws344_adapter.old_targets(a, MAP, torch.zeros(n))
    d = ws344_adapter._dev(MAP, a.device)
    off, sc = d["old_offset"], d["old_scale"]
    t = torch.tanh(a)
    plain = torch.minimum(torch.maximum(off + sc * torch.where(d["shifted"], t.clamp(-0.995, 0.995), t), d["lo"]), d["hi"])
    assert torch.allclose(q0, plain, atol=1e-6)
    out = capsys.readouterr().out
    assert "[ws344_shift] calls 1 env-steps 0 arm-shift multiplier 1.0000" in out
    noclk = _env(n, [120] * n)                             # no agent clock and no override: refused (never a silent full shift)
    with pytest.raises(RuntimeError, match="HC_WS_ARM_SHIFT_MULT"):
        ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=noclk, ws_arm_shift_scale_schedule=N)
    with pytest.raises(ValueError):
        ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=None, ws_arm_shift_scale_schedule=N)


def test_agent_clock_restored_from_checkpoint():
    """Resume: BaseAgent.load_parameters puts the checkpoint's step_count on the env clock, so the ramp continues."""
    from protomotions.agents.base_agent.agent import BaseAgent
    env = types.SimpleNamespace()
    ag = types.SimpleNamespace(env=env, config=types.SimpleNamespace(normalize_rewards=False),
                               model=types.SimpleNamespace(load_state_dict=lambda sd: None))
    BaseAgent.load_parameters(ag, dict(epoch=120, step_count=7_864_320, model={}))
    assert ag.step_count == 7_864_320 and env.hc_train_step_count == 7_864_320
    assert abs(ws344_adapter.arm_shift_multiplier(env, 4, 15_000_000) - (1 - 7_864_320 / 15e6)) < 1e-12
    src = inspect.getsource(BaseAgent)
    i = src.index("self.env.hc_train_step_count = self.step_count     # 2026-12-21")
    assert "self.env.step(actor_output[\"action\"])" in src[i:i + 300]        # set right before the training rollout step


# ---------------------------------------------------------------------------------------------------- 3. F5 linear slopes (gv2t_all)
def test_split_score_default_identical_and_linear_part():
    from protomotions.envs.control.human_target_steering import HumanTargetSteeringConfig, split_score
    g = torch.Generator().manual_seed(4)
    zs, zo = torch.randn(32, 2, 7, generator=g) * 3, torch.randn(32, 2, 4, generator=g) * 3
    k = lambda z: 1.0 / (1.0 + 0.5 * (z ** 2).mean(-1))
    orig = (2 * k(zs) + k(zo)) / 3                                          # the expression before the option
    assert torch.equal(split_score(zs, zo), orig) and torch.equal(split_score(zs, zo, 0.0, 8.0), orig)
    kl = lambda z: 0.5 * k(z) + 0.5 * (1 - (z ** 2).mean(-1).sqrt() / 8).clamp(0, 1)
    assert torch.allclose(split_score(zs, zo, 0.5, 8.0), (2 * kl(zs) + kl(zo)) / 3, atol=1e-7)
    far = torch.full((1, 1, 7), 6.0)
    assert float(split_score(far * 0.9, far[..., :4] * 0.9, 0.5) - split_score(far, far[..., :4], 0.5)) > 0.02   # slope left at 6 SD
    c = HumanTargetSteeringConfig.__dataclass_fields__
    assert c["split_score_linear_mix"].default == 0.0 and c["split_score_span"].default == 8.0


def test_head_angular_default_identical_and_linear_part():
    from protomotions.envs.rewards.locomotion_quality import head_angular_stability
    g = torch.Generator().manual_seed(5)
    w = torch.randn(64, 26, 3, generator=g) * 2
    orig = torch.exp(-w[:, 25, :2].square().sum(-1) / 0.5 ** 2)
    assert torch.equal(head_angular_stability(w, 25, 0.5), orig) and torch.equal(head_angular_stability(w, 25, 0.5, 0.0, 8.0), orig)
    z = w[:, 25, :2].norm(dim=-1) / 0.5
    assert torch.allclose(head_angular_stability(w, 25, 0.5, 0.5, 8.0), 0.5 * orig + 0.5 * (1 - z / 8).clamp(0, 1), atol=1e-6)


@pytest.mark.skipif(not os.path.isfile(MAP), reason="map file missing")
def test_eval_override(monkeypatch, capsys):
    """Evaluation without an agent: HC_WS_ARM_SHIFT_MULT gives the trained multiplier and wins over the clock; recipes without the
    schedule ignore it (output = the committed adapter's)."""
    g = torch.Generator().manual_seed(2)
    n, N = 6, 80
    a = torch.randn(n, 59, generator=g)
    st, dp = torch.ones(59), torch.ones(59)
    env = _env(n, [120] * n)
    ramp = ws344_adapter.arm_ramp(env, MAP)
    want = lambda m: ws344_adapter.clip_new(ws344_adapter.map_old_to_new(ws344_adapter.old_targets(a, MAP, ramp * m), MAP), MAP)
    monkeypatch.setenv("HC_WS_ARM_SHIFT_MULT", "0")
    got = ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=env, ws_arm_shift_scale_schedule=N)["processed_action"]
    assert torch.allclose(got, want(0.0), atol=1e-6)                                    # no clock needed, no shift
    assert not torch.allclose(want(0.0), want(1.0))                                     # the shift does change the targets
    assert "override HC_WS_ARM_SHIFT_MULT" in capsys.readouterr().out
    env.hc_train_step_count = 0                                                         # override wins over a clock too
    env._ws_shift_calls = 0
    got = ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=env, ws_arm_shift_scale_schedule=N)["processed_action"]
    assert torch.allclose(got, want(0.0), atol=1e-6)
    monkeypatch.setenv("HC_WS_ARM_SHIFT_MULT", "0.25")
    got = ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=_env(n, [120] * n), ws_arm_shift_scale_schedule=N)["processed_action"]
    assert torch.allclose(got, want(0.25), atol=1e-6)
    monkeypatch.setenv("HC_WS_ARM_SHIFT_MULT", "1.5")
    with pytest.raises(ValueError):
        ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=_env(n, [120] * n), ws_arm_shift_scale_schedule=N)
    monkeypatch.setenv("HC_WS_ARM_SHIFT_MULT", "0")                                     # no schedule (C): ignored, committed output
    old = _committed_adapter()
    e1, e2 = _env(n, [120] * n), _env(n, [120] * n)
    r_new = ws344_adapter.v36_workshop_pd_action(a, MAP, st, dp, env=e1)
    r_old = old.v36_workshop_pd_action(a, MAP, st, dp, env=e2)
    assert all(torch.equal(r_new[k], r_old[k]) for k in r_old)
