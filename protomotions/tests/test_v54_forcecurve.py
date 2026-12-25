"""CPU tests of the fore-aft force curve term (human_target_force.py, 2026-12-25). Same pieces as test_v54_kneecurve.py:
1. recorded rollouts: the force read now against the validator's fore-aft curve of the same stride at the percent the term uses;
2. scores = independent recomputation (numpy); the parent's knee_curve is unchanged; people's curve scores 1, no force and reversed force do not;
3. names, MRO, log."""
import glob
import inspect
import sys
import types

import numpy as np
import pytest
import torch

from protomotions.envs.control import human_target_focus3, human_target_force, human_target_knee, human_target_steering
from protomotions.envs.control.human_target_focus3 import HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering as Focus3Steering
from protomotions.envs.control.human_target_force import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering as ForceSteering,
                                                          HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteeringConfig as ForceConfig, FC_LOG)
from protomotions.envs.control.human_target_knee import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteering as KneeSteering
from protomotions.tests import test_v54_focus3 as f3
from protomotions.tests import test_v54_kneecurve as kc
from protomotions.tests.test_v54_sagittal import BODY_MASS, HT, _assigned, _gv2, have_gv2


@pytest.mark.skipif(not (have_gv2 and f3.have), reason="data not on this machine")
@pytest.mark.parametrize("tag", ["kaN2_e850_ss_s7_v10", "kaN1_e700_ss_s7_v14"])
def test_recorded_rollout_matches_validator(tag, monkeypatch):
    if not glob.glob(f"{f3.ROLLOUTS}/{tag}/chunk_*.pt"):
        pytest.skip("rollout not on this machine")
    *_, RIO = _gv2()
    ro = RIO.load_rollout(f"{f3.ROLLOUTS}/{tag}")
    by_leg = {}
    for (e, side, a), v in f3._validator(ro).items():
        by_leg.setdefault((e, side), []).append((a, v))
    got = {s: [] for s in "LR"}

    def on_step(s, t):
        if t < 330 or t % 5:
            return
        s._pct = (t - s._leg_onset) / s._leg_stride.clamp_min(1.0)
        _, pf = KneeSteering.knee_curve_index(s)
        force = s.env.simulator.foot_force_w
        fx = (force[..., :2] * s._tar_dir[:, None]).sum(-1) / (BODY_MASS * 9.81)               # HumanTargetSteering: _frc[..., 0]
        for e in range(0, ro.n_env, 4):
            for l, side in enumerate("LR"):
                r = next((v for a, v in by_leg.get((e, side), ()) if abs(a - float(s._sg_tc[e, l])) < 0.05), None)
                if r is None or float(s._pct[e, l]) > 0.97:
                    continue
                got[side].append((float(fx[e, l]), r[1]["grf_fore"][int(pf[e, l])]))

    f3._online(ro, monkeypatch, on_step)
    for side, x in got.items():
        x = np.array(x); d = np.abs(x[:, 0] - x[:, 1]); r = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        print(f"  {tag} {side} n {len(x)} r {r:+.3f} |diff| median {np.median(d):.4f} p95 {np.percentile(d, 95):.4f} BW")
        assert r > 0.8 and np.median(d) < 0.01, side                                            # same sign and unit; the validator low-passes


def _stub(v, rng):
    s0 = kc._stub(v, rng)
    s = ForceSteering.__new__(ForceSteering)
    s.__dict__.update(s0.__dict__)
    s.config = ForceConfig()
    s._frc = torch.tensor(rng.normal(0, 0.15, (len(v), 2, 5)), dtype=torch.float32)
    s._load_force_curve(np.load(HT), torch.device("cpu"))
    return s, s0


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_scores_equal_recomputation(monkeypatch):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    rng = np.random.default_rng(11)
    (s, s0), d = _stub(rng.uniform(0.32, 1.78, 256), rng), np.load(HT)
    out = s.compute_scores()
    assert set(out) == {"knee_curve", "force_curve"} and torch.equal(out["knee_curve"], s0.compute_scores()["knee_curve"])
    U = lambda z: 0.5 / (1 + z ** 2 / 2) + 0.5 * np.clip(1 - abs(z) / 8, 0, 1)
    off = 0
    for e in range(256):
        v, leg = float(s._tar_speed[e]), []
        x = np.clip(v, 0.6, 1.8); near = int(np.argmin(np.abs(d["speed"] - x)))
        fac = (1.5 if v < 0.55 else d["factor_kinetic"][near]) * (1 + 2 * abs(float(s.target_ratio()[e]) - 1))
        for l in (0, 1):
            T = float(s._leg_stride[e, l]); t = float(s._leg_onset[e, l]) - float(s._sg_tc[e, l]) + float(s._pct[e, l]) * T
            p = int(np.floor(np.clip(t / T, 0, 1) * 100 + 0.5))
            z = (float(s._frc[e, l, 0]) - np.interp(x, d["speed"], d["grf_mean"][:, p, 0])) / (d["grf_tol"][p, 0] * fac)
            leg.append(U(z) if s._valid[e, l] else float(s._startup[e]))
        want = np.mean(leg) * float(s._match[e]) * (not s._no_steps[e]) if s._walk[e] else 1.0
        off += abs(float(out["force_curve"][e]) - want) > 1e-3
    assert off == 0 and 0 < int(s._walk.sum()) < 256


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_people_score_one_and_no_force_does_not(monkeypatch, capsys):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    monkeypatch.setattr(Focus3Steering, "step", lambda self: None, raising=False)
    monkeypatch.setattr(Focus3Steering, "epoch_log", lambda self, epoch: None, raising=False)
    rng, d = np.random.default_rng(12), np.load(HT)
    s, _ = _stub(np.full(400, 1.0), rng)
    s.target_ratio = lambda: torch.ones(400)
    s._valid[:] = True; s._match[:] = 1; s._no_steps[:] = False
    s._pct = torch.rand(400, 2); s._leg_stride[:] = 33.0
    _, p = s.knee_curve_index()
    people = torch.tensor(d["grf_mean"][6, :, 0], dtype=torch.float32)[p]
    score = lambda f: (s._frc.__setitem__((..., 0), f), float(s.compute_scores()["force_curve"].mean()))[1]
    one, half, none, back = score(people), score(0.5 * people), score(0.0 * people), score(-people)
    print(f"1.0 m/s, whole stride: people {one:.3f}, half {half:.3f}, no force {none:.3f}, reversed {back:.3f}")
    assert abs(one - 1) < 1e-3 and one > half + 0.05 > half > none + 0.05 > none > back + 0.05
    s.env = types.SimpleNamespace(progress_buf=torch.full((400,), 300), dt=1 / 30)
    s.walk_stats_warmup_s, s._log_cache = 3.0, {}
    score(people); s.step(); s.step(); s.epoch_log(4)
    L = {k: float(v) for k, v in s._log_cache.items() if "force" in k}
    assert "[v50_forcecurve] epoch 4" in capsys.readouterr().out and set(L) == {f"v50/forcecurve_{k}" for k in FC_LOG}
    assert L["v50/forcecurve_braking"] < -0.05 and L["v50/forcecurve_push"] > 0.05 and abs(L["v50/forcecurve_score"] - 1) < 1e-3
    assert float(s._fx_acc.abs().sum()) == 0


def test_names_and_mro():
    """No attribute a curve module assigns may be assigned by ANY other module of the full class chain (12-25: _fc_acc / _fc_last of
    human_target_focus were overwritten; the first version of this test compared three modules only)."""
    mods = {c.__module__: sys.modules[c.__module__] for c in ForceSteering.__mro__ if c is not object}
    assert "protomotions.envs.control.human_target_focus" in mods and len(mods) > 8
    for mine in (human_target_force, human_target_knee):
        for name, m in mods.items():
            if m is not mine:
                assert not (_assigned(mine) & _assigned(m)) - {"_log_cache"}, (mine.__name__, name, _assigned(mine) & _assigned(m))
    assert ForceSteering.__mro__[1] is KneeSteering
    for meth in ("__init__", "compute_scores", "step", "epoch_log"):
        assert "super()." in inspect.getsource(ForceSteering.__dict__[meth])
    c = ForceConfig()
    assert c._target_ == f"{human_target_force.__name__}.{ForceSteering.__name__}"
    assert (c.force_curve_span, c.force_curve_linear_mix, c.knee_curve_span, c.knee_curve_linear_mix) == (8.0, 0.5, 8.0, 0.5)


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_stand_score(monkeypatch, capsys):
    """2026-12-26 force_curve_stand_score: only a zero command that has lasted STAND_GRACE_S is scored; walking values are unchanged."""
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    monkeypatch.setattr(Focus3Steering, "epoch_log", lambda self, epoch: None, raising=False)
    monkeypatch.setattr(Focus3Steering, "reset", lambda self, ids: None, raising=False)
    rng = np.random.default_rng(13)
    v = np.r_[rng.uniform(0.32, 1.78, 60), 0.2, np.zeros(5)]                       # walking | slow ramp | standing
    s, _ = _stub(v, rng); w = 60; n = len(v)
    s._log_cache = {}; s._frc[..., 2] = 0.5
    vel = torch.zeros(n, 3); dt = 1 / 30
    s.env = types.SimpleNamespace(dt=dt, progress_buf=torch.full((n,), 200), simulator=types.SimpleNamespace(get_root_state=lambda: types.SimpleNamespace(root_vel=vel)))
    s._walk = s._tar_speed >= s.config.cadence_min_speed
    off = s.compute_scores()["force_curve"]
    assert (off[w:] == 1).all() and s._st_acc.sum() == 0                                                     # default: constant 1, nothing counted
    s.config.force_curve_stand_score = True
    s._frc[w + 2] = 0.0; s._frc[w + 2, 0, 2] = 1.0                                                           # one foot in the air
    vel[w + 3, 0] = 0.1; vel[w + 4, 1] = -2.0; s._frc[w + 5, 1, 2] = 0.2; vel[:w] = 1.2
    on = s.compute_scores()["force_curve"]
    assert torch.equal(on[:w], off[:w]) and on[w] == 1                                                        # walking and the ramp unchanged
    want = [1.0, 0.5, 0.5 + 0.25 * np.exp(-1) + 0.25 * 0.8, 0.5, 0.5 * 0.5 + 0.5]
    assert np.allclose(on[w + 1:].numpy(), want, atol=1e-5)
    s.epoch_log(3); assert "[v50_stand] epoch 3" in capsys.readouterr().out and abs(float(s._log_cache["v50/stand_foot_off"]) - 0.2) < 1e-6
    # a stop: neutral during the grace time, then scored; a reset at rest is scored at once
    speed = s._tar_speed.clone(); s._tar_speed[w + 2] = 0.5; s._walk[w + 2] = True; s.compute_scores()
    s._tar_speed[:] = speed; s._walk[w + 2] = False
    grace = round(human_target_force.STAND_GRACE_S / dt)
    for k in range(1, grace + 2):
        s.env.progress_buf += 1
        assert float(s.compute_scores()["force_curve"][w + 2]) == (1.0 if k <= grace else 0.5), k
    s._command_step[w + 2] = float(s.env.progress_buf[0]); s.env.progress_buf[w + 2] = 0; ForceSteering.reset(s, torch.tensor([w + 2]))
    assert float(s.compute_scores()["force_curve"][w + 2]) == 0.5
