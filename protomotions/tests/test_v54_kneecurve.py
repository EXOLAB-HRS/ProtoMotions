"""CPU tests of the knee curve term (human_target_knee.py, 2026-12-24, human-plant-v2 output/261224/e04_teacher_v54_gv2t_kneecurve).
1. recorded rollouts: the knee angle and net moment read now against the validator's curve of the same stride at the percent the term uses;
2. scores = independent recomputation (numpy) from the target file; people's curve scores 1; a flexing moment where people extend does not;
3. names, MRO, log."""
import glob
import inspect
import types

import numpy as np
import pytest
import torch

from protomotions.envs.control import human_target_focus3, human_target_knee, human_target_steering
from protomotions.envs.control.human_target_knee import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteering as KneeSteering,
                                                         HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteeringConfig as KneeConfig, KC_LOG)
from protomotions.envs.control.human_target_focus3 import HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering as Focus3Steering
from protomotions.tests import test_v54_focus3 as f3
from protomotions.tests.test_v54_sagittal import HT, _assigned, _gv2, have_gv2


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
    find = lambda e, side, tc: next((v for a, v in by_leg.get((e, side), ()) if abs(a - tc) < 0.05), None)
    got = {(k, s): [] for k in ("knee", "mom_knee") for s in "LR"}

    def on_step(s, t):
        if t < 330 or t % 5:
            return
        s._pct = (t - s._leg_onset) / s._leg_stride.clamp_min(1.0)
        ps, pf = KneeSteering.knee_curve_index(s)
        for e in range(0, ro.n_env, 4):
            for l, side in enumerate("LR"):
                r = find(e, side, float(s._sg_tc[e, l]))
                if r is None or float(s._pct[e, l]) > 0.97:
                    continue
                got[("knee", side)].append((float(s._sig[e, l, 1]), r[1]["knee"][int(ps[e, l])], r[1]["knee"][max(int(ps[e, l]) - 3, 0)]))
                got[("mom_knee", side)].append((float(s._sig[e, l, 8]), r[1]["mom_knee"][int(pf[e, l])], r[1]["mom_knee"][max(int(pf[e, l]) - 3, 0)]))

    f3._online(ro, monkeypatch, on_step)
    for (k, side), x in got.items():
        x = np.array(x); d = np.abs(x[:, 0] - x[:, 1]); early = np.abs(x[:, 0] - x[:, 2]); r = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        print(f"  {tag} {k:8s} {side} n {len(x)} r {r:+.3f} |diff| median {np.median(d):.3g} p95 {np.percentile(d, 95):.3g}; 3 % earlier: median {np.median(early):.3g} p95 {np.percentile(early, 95):.3g}")
        assert r > (0.95 if k == "knee" else 0.8) and np.median(d) < (1.5 if k == "knee" else 0.08), (k, side)      # pct uses the LAST stride's length
        assert k != "knee" or np.percentile(d, 95) < np.percentile(early, 95)


def _stub(v, rng):
    n = len(v)
    s = KneeSteering.__new__(KneeSteering)
    s.config = KneeConfig()
    s._tar_speed = torch.tensor(v, dtype=torch.float32)
    ratio = torch.tensor(rng.uniform(0.8, 1.2, n), dtype=torch.float32)
    s.target_ratio = lambda: ratio
    s._leg_stride = torch.tensor(rng.integers(28, 45, (n, 2)), dtype=torch.float32)
    s._leg_onset = torch.full((n, 2), 100.0)
    s._sg_tc = s._leg_onset - torch.tensor(rng.random((n, 2)), dtype=torch.float32)
    s._pct = torch.tensor(rng.integers(0, 40, (n, 2)), dtype=torch.float32) / s._leg_stride
    s._sig = torch.tensor(rng.normal(0, 1, (n, 2, 15)), dtype=torch.float32)
    s._sig[..., 1] = s._sig[..., 1] * 15 + 15
    s._sig[..., 8] *= 0.3
    s._valid = torch.tensor(rng.random((n, 2)) > 0.2)
    s._walk = s._tar_speed >= s.config.cadence_min_speed
    s._startup = torch.tensor(rng.random(n) > 0.7) & s._walk
    s._match = torch.tensor(rng.uniform(0.5, 1.0, n), dtype=torch.float32)
    s._no_steps = torch.tensor(rng.random(n) > 0.9)
    s._load_knee_curve(np.load(HT), torch.device("cpu"))
    return s


def _target(s, d, e, l):
    v = float(s._tar_speed[e])
    x, T = np.clip(v, 0.6, 1.8), float(s._leg_stride[e, l])
    t = float(s._leg_onset[e, l]) - float(s._sg_tc[e, l]) + float(s._pct[e, l]) * T           # steps since the 40 N crossing, force sample
    ps, pf = (int(np.floor(np.clip(q / T, 0, 1) * 100 + 0.5)) for q in (t + 1, t))
    I = lambda k, p: np.interp(x, d["speed"], d[k][:, p, 1])
    near = int(np.argmin(np.abs(d["speed"] - x)))
    w = 1 + 2 * abs(float(s.target_ratio()[e]) - 1)
    fa, fk = ((1.5, 1.5) if v < 0.55 else (d["factor_angle"][near], d["factor_kinetic"][near]))
    return (I("angle_mean", ps), d["angle_tol_total"][ps, 1] * fa * w, I("moment_mean", pf), d["moment_tol_total"][pf, 1] * fk * w)


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_scores_equal_recomputation(monkeypatch):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    rng = np.random.default_rng(7)
    s, d = _stub(rng.uniform(0.32, 1.78, 256), rng), np.load(HT)
    out = s.compute_scores()["knee_curve"].numpy()
    U = lambda z: 0.5 / (1 + z ** 2 / 2) + 0.5 * np.clip(1 - abs(z) / 8, 0, 1)
    off = 0
    for e in range(256):
        leg = []
        for l in (0, 1):
            a, ta, m, tm = _target(s, d, e, l)
            x = 0.5 * U((float(s._sig[e, l, 1]) - a) / ta) + 0.5 * U((float(s._sig[e, l, 8]) - m) / tm)
            leg.append(x if s._valid[e, l] else float(s._startup[e]))
        want = np.mean(leg) * float(s._match[e]) * (not s._no_steps[e]) if s._walk[e] else 1.0      # below cadence_min_speed: 1
        off += abs(out[e] - want) > 1e-3
    assert off == 0 and 0 < int(s._walk.sum()) < 256
    s._tar_speed[:] = 0.0; s._walk[:] = False
    assert (s.compute_scores()["knee_curve"] == 1).all()                      # standing command: constant, as every gait term


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_people_score_one_and_locked_knee_does_not(monkeypatch, capsys):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    monkeypatch.setattr(Focus3Steering, "step", lambda self: None, raising=False)
    monkeypatch.setattr(Focus3Steering, "epoch_log", lambda self, epoch: None, raising=False)
    rng, d = np.random.default_rng(8), np.load(HT)
    s = _stub(np.full(200, 1.0), rng)
    s.target_ratio = lambda: torch.ones(200)
    s._valid[:] = True; s._match[:] = 1; s._no_steps[:] = False
    ps, pf = s.knee_curve_index()
    s._sig[..., 1] = torch.tensor(d["angle_mean"][6, :, 1])[ps]; s._sig[..., 8] = torch.tensor(d["moment_mean"][6, :, 1])[pf]
    assert abs(float(d["speed"][6]) - 1.0) < 1e-6 and torch.allclose(s.compute_scores()["knee_curve"], torch.ones(200), atol=1e-3)
    s._pct = torch.full((200, 2), 0.10); s._leg_stride[:] = 33.0; s._sg_tc[:] = 100.0
    score = lambda q, m: (s._sig.__setitem__((..., 1), torch.tensor(q)), s._sig.__setitem__((..., 8), torch.tensor(m)), float(s.compute_scores()["knee_curve"].mean()))[2]
    locked, half, human = score(-2.0, 0.30), score(5.0, 0.08), score(11.0, -0.15)
    print(f"10 % of the stride, 1.0 m/s: locked knee {locked:.3f}, half way {half:.3f}, people {human:.3f}")
    assert locked < half - 0.1 < half < human - 0.1 and human > 0.95
    s.env = types.SimpleNamespace(progress_buf=torch.full((200,), 300), dt=1 / 30)
    s.walk_stats_warmup_s, s._log_cache = 3.0, {}
    s.step(); s.step(); s.epoch_log(4)
    L = {k: float(v) for k, v in s._log_cache.items()}
    assert "[v50_kneecurve] epoch 4" in capsys.readouterr().out and set(L) == {f"v50/kneecurve_{k}" for k in KC_LOG}
    assert abs(L["v50/kneecurve_loading_angle"] - 11.0) < 1e-3 and abs(L["v50/kneecurve_loading_moment"] + 0.15) < 1e-4 and abs(L["v50/kneecurve_score"] - human) < 1e-4
    assert float(s._kc_acc.abs().sum()) == 0


def test_names_and_mro():
    new = _assigned(human_target_knee)
    assert not (new & (_assigned(human_target_focus3) | _assigned(human_target_steering))) - {"_log_cache"}
    assert KneeSteering.__mro__[1] is Focus3Steering
    for meth in ("__init__", "compute_scores", "step", "epoch_log"):
        assert "super()." in inspect.getsource(KneeSteering.__dict__[meth])
    c = KneeConfig()
    assert c._target_ == f"{human_target_knee.__name__}.{KneeSteering.__name__}" and (c.knee_curve_span, c.knee_curve_linear_mix) == (8.0, 0.5)
