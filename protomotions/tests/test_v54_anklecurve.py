"""CPU tests of the ankle curve term (human_target_ankle.py, 2026-12-25). Same pieces as test_v54_kneecurve.py:
1. recorded rollouts: ankle angle and net moment read now against the validator's curves of the same stride at the percent the term uses;
2. scores = independent recomputation (numpy), for the class with and without the thorax term; the parents' scores are unchanged; people's curve
   scores 1, C2's late push-off and a locked ankle do not;
3. names, MRO, log."""
import glob
import inspect
import sys
import types

import numpy as np
import pytest
import torch

from protomotions.envs.control import human_target_ankle, human_target_force, human_target_knee, human_target_thorax
from protomotions.envs.control import human_target_ankle as ha
from protomotions.envs.control.human_target_focus3 import HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering as Focus3Steering
from protomotions.envs.control.human_target_knee import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteering as KneeSteering
from protomotions.tests import test_v54_focus3 as f3
from protomotions.tests import test_v54_forcecurve as fc
from protomotions.tests import test_v54_thoraxcurve as tc
from protomotions.tests.test_v54_sagittal import HT, _assigned, _gv2, have_gv2

B = "HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForce"
VARIANTS = {"plain": (getattr(ha, B + "AnkleVicSteering"), getattr(ha, B + "AnkleVicSteeringConfig"), fc),
            "thorax": (getattr(ha, B + "ThoraxAnkleVicSteering"), getattr(ha, B + "ThoraxAnkleVicSteeringConfig"), tc)}


@pytest.mark.skipif(not (have_gv2 and f3.have), reason="data not on this machine")
@pytest.mark.parametrize("tag", ["kaC2_e850_ss_s7_v10", "kaC1_e850_ss_s7_v14"])
def test_recorded_rollout_matches_validator(tag, monkeypatch):
    if not glob.glob(f"{f3.ROLLOUTS}/{tag}/chunk_*.pt"):
        pytest.skip("rollout not on this machine")
    *_, RIO = _gv2()
    ro = RIO.load_rollout(f"{f3.ROLLOUTS}/{tag}")
    by_leg = {}
    for (e, side, a), v in f3._validator(ro).items():
        by_leg.setdefault((e, side), []).append((a, v))
    got = {(k, s): [] for k in ("ankle", "mom_ankle") for s in "LR"}

    def on_step(s, t):
        if t < 330 or t % 5:
            return
        s._pct = (t - s._leg_onset) / s._leg_stride.clamp_min(1.0)
        ps, pf = KneeSteering.knee_curve_index(s)
        for e in range(0, ro.n_env, 4):
            for l, side in enumerate("LR"):
                r = next((v for a, v in by_leg.get((e, side), ()) if abs(a - float(s._sg_tc[e, l])) < 0.05), None)
                if r is None or float(s._pct[e, l]) > 0.97:
                    continue
                got[("ankle", side)].append((float(s._sig[e, l, 2]), r[1]["ankle"][int(ps[e, l])]))
                got[("mom_ankle", side)].append((float(s._sig[e, l, 9]), r[1]["mom_ankle"][int(pf[e, l])]))

    f3._online(ro, monkeypatch, on_step)
    for (k, side), x in got.items():
        x = np.array(x); d = np.abs(x[:, 0] - x[:, 1]); r = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        print(f"  {tag} {k:9s} {side} n {len(x)} r {r:+.3f} |diff| median {np.median(d):.3g} p95 {np.percentile(d, 95):.3g}")
        assert r > 0.9 and np.median(d) < (1.5 if k == "ankle" else 0.08), (k, side)                    # deg, N m/kg; pct uses the LAST stride's length


def _stub(variant, v, rng):
    cls, cfg, mod = VARIANTS[variant]
    s0, _ = mod._stub(v, rng)
    s = cls.__new__(cls)
    s.__dict__.update(s0.__dict__)
    s.config = cfg()
    s._sig = s0._sig = s0._sig.clone()
    s._sig[..., 2] *= 12; s._sig[..., 9] = s._sig[..., 9] * 0.5 - 0.4
    s._load_ankle_curve(np.load(HT), torch.device("cpu"))
    return s, s0


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_scores_equal_recomputation(variant, monkeypatch):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    rng = np.random.default_rng(31)
    (s, s0), d = _stub(variant, rng.uniform(0.32, 1.78, 256), rng), np.load(HT)
    out, ref = s.compute_scores(), s0.compute_scores()
    assert set(out) - set(ref) == {"ankle_curve"} and len(ref) == (3 if variant == "thorax" else 2) and all(torch.equal(out[k], ref[k]) for k in ref)
    U = lambda z: 0.5 / (1 + z ** 2 / 2) + 0.5 * np.clip(1 - abs(z) / 8, 0, 1)
    off = 0
    for e in range(256):
        v, leg = float(s._tar_speed[e]), []
        x = np.clip(v, 0.6, 1.8); near = int(np.argmin(np.abs(d["speed"] - x)))
        wide = 1 + 2 * abs(float(s.target_ratio()[e]) - 1)
        fa, fk = (1.5, 1.5) if v < 0.55 else (d["factor_angle"][near], d["factor_kinetic"][near])
        for l in (0, 1):
            T = float(s._leg_stride[e, l]); t = float(s._leg_onset[e, l]) - float(s._sg_tc[e, l]) + float(s._pct[e, l]) * T
            ps, pf = (int(np.floor(np.clip(q / T, 0, 1) * 100 + 0.5)) for q in (t + 1, t))
            za = (float(s._sig[e, l, 2]) - np.interp(x, d["speed"], d["angle_mean"][:, ps, 2])) / (d["angle_tol_total"][ps, 2] * fa * wide)
            zm = (float(s._sig[e, l, 9]) - np.interp(x, d["speed"], d["moment_mean"][:, pf, 2])) / (d["moment_tol_total"][pf, 2] * fk * wide)
            leg.append(0.5 * U(za) + 0.5 * U(zm) if s._valid[e, l] else float(s._startup[e]))
        want = np.mean(leg) * float(s._match[e]) * (not s._no_steps[e]) if s._walk[e] else 1.0
        off += abs(float(out["ankle_curve"][e]) - want) > 1e-3
    assert off == 0 and 0 < int(s._walk.sum()) < 256


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_people_score_one_and_late_pushoff_does_not(monkeypatch, capsys):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    monkeypatch.setattr(Focus3Steering, "step", lambda self: None, raising=False)
    monkeypatch.setattr(Focus3Steering, "epoch_log", lambda self, epoch: None, raising=False)
    rng, d = np.random.default_rng(32), np.load(HT)
    s, _ = _stub("plain", np.full(2000, 1.0), rng)
    s.target_ratio = lambda: torch.ones(2000)
    s._valid[:] = True; s._match[:] = 1; s._no_steps[:] = False
    s._pct = torch.rand(2000, 2); s._leg_stride[:] = 33.0
    ps, pf = s.knee_curve_index()
    a, m = (torch.tensor(d[k][6, :, 2], dtype=torch.float32) for k in ("angle_mean", "moment_mean"))
    assert abs(float(d["speed"][6]) - 1.0) < 1e-6

    def score(ang, mom):
        s._sig[..., 2], s._sig[..., 9] = ang, mom
        return float(s.compute_scores()["ankle_curve"].mean())
    late = lambda k: a[(ps - k).clamp_min(0)]
    one, l2, l4, flat, weak, back = score(a[ps], m[pf]), score(late(2), m[pf]), score(late(4), m[pf]), score(0 * a[ps], m[pf]), score(a[ps], 0.5 * m[pf]), score(a[ps], -m[pf])
    print(f"1.0 m/s, whole stride: people {one:.3f}, angle 2 % late {l2:.3f}, 4 % late {l4:.3f}, ankle held at 0 deg {flat:.3f}, half moment {weak:.3f}, reversed {back:.3f}")
    assert abs(one - 1) < 1e-3 and one > l2 + 0.02 > l4 + 0.02 and one > flat + 0.05 and one > weak + 0.05 > back + 0.05
    s.env = types.SimpleNamespace(progress_buf=torch.full((2000,), 300), dt=1 / 30)
    s.walk_stats_warmup_s, s._log_cache = 3.0, {}
    score(a[ps], m[pf]); s.step(); s.step(); s.epoch_log(4)
    L = {k: float(v) for k, v in s._log_cache.items() if "ankle" in k}
    assert "[v50_anklecurve] epoch 4" in capsys.readouterr().out and set(L) == {f"v50/anklecurve_{k}" for k in ha.AK_LOG}
    assert abs(L["v50/anklecurve_score"] - 1) < 1e-3 and -5 < L["v50/anklecurve_pushoff_angle"] < 1 and 0 < L["v50/anklecurve_swing_angle"] < 4
    assert float(s._ak_acc.abs().sum()) == 0


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_names_and_mro(variant):
    """no attribute a curve module assigns may be assigned by any other module of the full class chain"""
    cls, cfg, _ = VARIANTS[variant]
    mods = {c.__module__: sys.modules[c.__module__] for c in cls.__mro__ if c is not object}
    assert "protomotions.envs.control.human_target_focus" in mods and len(mods) > 8 and (human_target_thorax.__name__ in mods) == (variant == "thorax")
    for mine in (human_target_ankle, human_target_force, human_target_knee) + ((human_target_thorax,) if variant == "thorax" else ()):
        for name, m in mods.items():
            if m is not mine:
                assert not (_assigned(mine) & _assigned(m)) - {"_log_cache"}, (mine.__name__, name, _assigned(mine) & _assigned(m))
    defined = {k for k in ha.AnkleCurveMixin.__dict__ if not k.startswith("__")} - {"compute_scores", "step", "epoch_log"}
    assert not [k for k in defined if any(k in c.__dict__ for c in cls.__mro__[2:])]                                 # new method names shadow nothing
    assert cls.__mro__[1] is ha.AnkleCurveMixin and cls.__mro__[2].__name__ == B + ("Thorax" if variant == "thorax" else "") + "VicSteering"
    for meth in ("__init__", "compute_scores", "step", "epoch_log"):
        assert meth not in cls.__dict__ and "super()." in inspect.getsource(ha.AnkleCurveMixin.__dict__[meth])
    c = cfg()
    assert c._target_ == f"{human_target_ankle.__name__}.{cls.__name__}"
    assert (c.ankle_curve_span, c.ankle_curve_linear_mix, c.force_curve_span, c.knee_curve_span) == (8.0, 0.5, 8.0, 8.0)
