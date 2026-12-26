"""CPU tests of the thorax curve term (human_target_thorax.py, 2026-12-25). Same pieces as test_v54_forcecurve.py:
1. recorded rollouts: thorax-pelvis rotation (sign: ipsi shoulder forward) and thorax tilt read now against the validator's curves of the same
   stride at the percent the term uses;
2. scores = independent recomputation (numpy); the parents' knee_curve / force_curve are unchanged; people's curve scores 1, twice the
   rotation, no rotation and the mirrored rotation do not;
3. names, MRO, log."""
import glob
import hashlib
import inspect
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

import protomotions
from protomotions.envs.control import human_target_force, human_target_knee, human_target_thorax
from protomotions.envs.control.human_target_focus3 import HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering as Focus3Steering
from protomotions.envs.control.human_target_force import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceVicSteering as ForceSteering
from protomotions.envs.control.human_target_knee import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeVicSteering as KneeSteering
from protomotions.envs.control.human_target_thorax import (HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering as ThoraxSteering,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteeringConfig as ThoraxConfig,
                                                           TC_LAB, TC_LAB_LOG, TC_LEAN_MEAN, TC_LOG, TC_ROT, TC_TILT)
from protomotions.tests import test_v54_focus3 as f3
from protomotions.tests import test_v54_forcecurve as fc
from protomotions.tests.test_v54_sagittal import HT, _assigned, _gv2, have_gv2

LAB = "robot_configs/human_model/human_model_v5_4/thorax_rotation_targets.json"
LAB_RAW = (Path(protomotions.__file__).resolve().parent / LAB).read_bytes()
LAB_SHA, LAB_D = hashlib.sha256(LAB_RAW).hexdigest(), json.loads(LAB_RAW)


@pytest.mark.skipif(not (have_gv2 and f3.have), reason="data not on this machine")
@pytest.mark.parametrize("tag", ["kaC2_e850_ss_s7_v10", "kaC1_e850_ss_s7_v14"])
def test_recorded_rollout_matches_validator(tag, monkeypatch):
    if not glob.glob(f"{f3.ROLLOUTS}/{tag}/chunk_*.pt"):
        pytest.skip("rollout not on this machine")
    F, _, _, RIO = _gv2()
    ro = RIO.load_rollout(f"{f3.ROLLOUTS}/{tag}")
    by_leg = {}
    for (e, side, a), v in f3._validator(ro).items():
        cv = dict(v[1], trunk_rotation=F.derived_curves(dict(curves=v[1], side=side))["trunk_rotation"])       # the curve behind thorax_pelvis_rotation_rom
        by_leg.setdefault((e, side), []).append((a, (v[0], cv)))
    got = {(k, s): [] for k in ("rot", "tilt") for s in "LR"}
    side_sign = torch.tensor([-1.0, 1.0])
    ht = np.load(HT)
    shape, tol = ht["trunk_shape"], ht["trunk_tol_shape"]
    z = []

    def on_step(s, t):
        if t < 330 or t % 5:
            return
        s._pct = (t - s._leg_onset) / s._leg_stride.clamp_min(1.0)
        ps, _ = KneeSteering.knee_curve_index(s)
        s._tx_side = side_sign
        rot, tilt = ThoraxSteering.thorax_curve_now(s)
        for e in range(0, ro.n_env, 4):
            for l, side in enumerate("LR"):
                r = next((v for a, v in by_leg.get((e, side), ()) if abs(a - float(s._sg_tc[e, l])) < 0.05), None)
                if r is None or float(s._pct[e, l]) > 0.97 or not bool(s._u_ok[e, l]):
                    continue
                p = int(ps[e, l])
                got[("rot", side)].append((float(rot[e, l]), r[1]["trunk_rotation"][p]))
                got[("tilt", side)].append((float(tilt[e, l]), r[1]["thorax_tilt"][p] - r[1]["thorax_tilt"][:100].mean()))
                z.append((abs(float(rot[e, l]) - shape[p, 2]) / np.hypot(tol[p, 2], ht["trunk_tol_offset"][2]), abs(float(tilt[e, l]) - shape[p, 3]) / tol[p, 3]))

    f3._online(ro, monkeypatch, on_step)
    for (k, side), x in got.items():
        x = np.array(x); d = np.abs(x[:, 0] - x[:, 1]); r = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        print(f"  {tag} {k:5s} {side} n {len(x)} r {r:+.3f} |diff| median {np.median(d):.3f} p95 {np.percentile(d, 95):.3f} deg")
        assert r > (0.97 if k == "rot" else 0.7) and np.median(d) < 1.0, (k, side)      # tilt: the mean is the LAST stride's, the range is small
    print(f"  {tag} mean |z| against people's curve: rotation {np.mean(z, 0)[0]:.2f}, tilt {np.mean(z, 0)[1]:.2f}")


def _stub(v, rng):
    s0, _ = fc._stub(v, rng)
    s = ThoraxSteering.__new__(ThoraxSteering)
    s.__dict__.update(s0.__dict__)
    s.config = ThoraxConfig()
    n = len(v)
    s._u_now = torch.tensor(rng.normal(0, 8, (n, 1, 9)), dtype=torch.float32).repeat(1, 2, 1)          # trunk channels are the same on both sides
    s._u_feat = torch.tensor(rng.normal(3, 2, (n, 2, 10)), dtype=torch.float32)
    s._u_ok = torch.tensor(rng.random((n, 2)) > 0.1)
    s._load_thorax_curve(np.load(HT), torch.device("cpu"))
    return s, s0


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_scores_equal_recomputation(monkeypatch):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    rng = np.random.default_rng(21)
    (s, s0), d = _stub(rng.uniform(0.32, 1.78, 256), rng), np.load(HT)
    out, ref = s.compute_scores(), s0.compute_scores()
    assert set(out) == {"knee_curve", "force_curve", "thorax_curve"} and all(torch.equal(out[k], ref[k]) for k in ref)
    U = lambda z: 0.5 / (1 + z ** 2 / 2) + 0.5 * np.clip(1 - abs(z) / 8, 0, 1)
    names = [str(x) for x in d["trunk_names"]]
    jr, jl = names.index("rotation_ipsi_shoulder_fwd"), names.index("lean_world")
    off = 0
    for e in range(256):
        v, leg = float(s._tar_speed[e]), []
        fac = (1 + 2 * abs(float(s.target_ratio()[e]) - 1)) * (1.5 if v < 0.85 else 1.0)
        for l, sg in ((0, -1.0), (1, 1.0)):
            T = float(s._leg_stride[e, l]); t = float(s._leg_onset[e, l]) - float(s._sg_tc[e, l]) + float(s._pct[e, l]) * T + 1
            p = int(np.floor(np.clip(t / T, 0, 1) * 100 + 0.5))
            zr = (sg * float(s._u_now[e, l, 2]) - d["trunk_shape"][p, jr]) / (np.hypot(d["trunk_tol_shape"][p, jr], d["trunk_tol_offset"][jr]) * fac)
            zt = (float(s._u_now[e, l, 0]) - float(s._u_feat[e, l, 0]) - d["trunk_shape"][p, jl]) / (d["trunk_tol_shape"][p, jl] * fac)
            leg.append(0.5 * U(zr) + 0.5 * U(zt) if s._valid[e, l] and s._u_ok[e, l] else float(s._startup[e]))
        want = np.mean(leg) * float(s._match[e]) * (not s._no_steps[e]) if s._walk[e] else 1.0
        off += abs(float(out["thorax_curve"][e]) - want) > 1e-3
    assert off == 0 and 0 < int(s._walk.sum()) < 256


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_people_score_one_and_twice_the_rotation_does_not(monkeypatch, capsys):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    monkeypatch.setattr(Focus3Steering, "step", lambda self: None, raising=False)
    monkeypatch.setattr(Focus3Steering, "epoch_log", lambda self, epoch: None, raising=False)
    rng, d = np.random.default_rng(22), np.load(HT)
    s, _ = _stub(np.full(400, 1.0), rng)
    s.target_ratio = lambda: torch.ones(400)
    s._valid[:] = True; s._u_ok[:] = True; s._match[:] = 1; s._no_steps[:] = False
    s._u_now, s._u_feat = s._u_now.clone(), s._u_feat.clone()
    s._u_feat[..., TC_LEAN_MEAN] = 4.0
    s._pct = torch.rand(400, 2); s._leg_stride[:] = 33.0
    p, _ = s.knee_curve_index()
    rot, tilt = (torch.tensor(d["trunk_shape"][:, j], dtype=torch.float32)[p] for j in (2, 3))
    side = torch.tensor([-1.0, 1.0])

    def score(kr, kt):
        s._u_now[..., TC_ROT], s._u_now[..., TC_TILT] = kr * rot * side, 4.0 + kt * tilt
        return float(s.compute_scores()["thorax_curve"].mean())
    one, more, twice, none, mirrored, sway = score(1, 1), score(1.5, 1), score(2, 1), score(0, 1), score(-1, 1), score(1, 4)
    print(f"1.0 m/s, whole stride: people {one:.3f}, rotation x1.5 {more:.3f}, x2 {twice:.3f}, none {none:.3f}, mirrored {mirrored:.3f}, tilt range x4 {sway:.3f}")
    assert abs(one - 1) < 1e-3 and one > more + 0.05 > more > twice + 0.05 and abs(none - twice) < 1e-3 and none > mirrored + 0.05 and one > sway + 0.05
    s.env = types.SimpleNamespace(progress_buf=torch.full((400,), 300), dt=1 / 30)
    s.walk_stats_warmup_s, s._log_cache = 3.0, {}
    score(1, 1); s.step(); s.step(); s.epoch_log(4)
    L = {k: float(v) for k, v in s._log_cache.items() if "thorax" in k}
    assert "[v50_thoraxcurve] epoch 4" in capsys.readouterr().out and set(L) == {f"v50/thoraxcurve_{k}" for k in TC_LOG}
    assert abs(L["v50/thoraxcurve_score"] - 1) < 1e-3 and 3.0 < L["v50/thoraxcurve_abs_rot"] < 5.0 and L["v50/thoraxcurve_absz_rot"] < 1e-3
    assert float(s._tx_acc.abs().sum()) == 0


def test_names_and_mro():
    """no attribute a curve module assigns may be assigned by any other module of the full class chain"""
    mods = {c.__module__: sys.modules[c.__module__] for c in ThoraxSteering.__mro__ if c is not object}
    assert "protomotions.envs.control.human_target_upper" in mods and "protomotions.envs.control.human_target_focus" in mods and len(mods) > 9
    for mine in (human_target_thorax, human_target_force, human_target_knee):
        for name, m in mods.items():
            if m is not mine:
                assert not (_assigned(mine) & _assigned(m)) - {"_log_cache"}, (mine.__name__, name, _assigned(mine) & _assigned(m))
    defined = {k for k in ThoraxSteering.__dict__ if not k.startswith(("__", "_abc_"))} - {"compute_scores", "step", "epoch_log", "reset", "update_gait"}
    assert not [k for k in defined if any(k in c.__dict__ for c in ThoraxSteering.__mro__[1:])]                       # new method names shadow nothing
    assert ThoraxSteering.__mro__[1] is ForceSteering
    for meth in ("__init__", "compute_scores", "step", "epoch_log", "reset", "update_gait"):
        assert "super()." in inspect.getsource(ThoraxSteering.__dict__[meth])
    c = ThoraxConfig()
    assert c._target_ == f"{human_target_thorax.__name__}.{ThoraxSteering.__name__}"
    assert (c.thorax_curve_span, c.thorax_curve_linear_mix, c.force_curve_span, c.knee_curve_span) == (8.0, 0.5, 8.0, 8.0)
    assert c.thorax_curve_lab_file is None and c.thorax_curve_lab_sha256 is None


@pytest.mark.skipif(not (have_gv2 and f3.have), reason="data not on this machine")
@pytest.mark.parametrize("tag", ["kaT1_last_ss_s7_v10", "kaT2_last_ss_s7_v14"])
def test_lab_rotation_matches_validator(tag, monkeypatch):
    """thorax rotation about its last whole-stride mean, read online, against the validator's thorax_rotation curve of the same stride (its own mean removed)"""
    if not glob.glob(f"{f3.ROLLOUTS}/{tag}/chunk_*.pt"):
        pytest.skip("rollout not on this machine")
    ro = _gv2()[3].load_rollout(f"{f3.ROLLOUTS}/{tag}")
    by_leg, got = {}, {"L": [], "R": []}
    for (e, side, a), v in f3._validator(ro).items():
        by_leg.setdefault((e, side), []).append((a, v[1]["thorax_rotation"]))

    def on_step(s, t):
        if not hasattr(s, "_tx_lab"):
            s._tx_side = torch.tensor([-1.0, 1.0])
            ThoraxSteering._load_thorax_lab(s, LAB, LAB_SHA, torch.device("cpu"))
            s.thorax_lab_now = types.MethodType(ThoraxSteering.thorax_lab_now, s)
        ThoraxSteering._thorax_lab_accumulate(s, s._landed_now, s._landed_now & (s._leg_strides >= 2))
        if t < 330 or t % 5:
            return
        s._pct = (t - s._leg_onset) / s._leg_stride.clamp_min(1.0)
        ps, _ = KneeSteering.knee_curve_index(s)
        x = s.thorax_lab_now() - s._tx_lab_mean
        for e in range(0, ro.n_env, 4):
            for l, side in enumerate("LR"):
                r = next((v for a, v in by_leg.get((e, side), ()) if abs(a - float(s._sg_tc[e, l])) < 0.05), None)
                if r is not None and float(s._pct[e, l]) <= 0.97 and bool(s._tx_lab_ok[e, l]):
                    got[side].append((float(x[e, l]), r[int(ps[e, l])] - r[:100].mean()))

    f3._online(ro, monkeypatch, on_step)
    for side, x in got.items():
        x = np.array(x); d = np.abs(x[:, 0] - x[:, 1]); r = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        print(f"  {tag} {side} n {len(x)} r {r:+.3f} |diff| median {np.median(d):.3f} p95 {np.percentile(d, 95):.3f} deg, range online {np.ptp(x[:, 0]):.1f} deg")
        assert len(x) > 200 and r > 0.9 and np.median(d) < 1.0, side


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_lab_scores_equal_recomputation(monkeypatch, capsys):
    monkeypatch.setattr(Focus3Steering, "compute_scores", lambda self: {}, raising=False)
    monkeypatch.setattr(Focus3Steering, "step", lambda self: None, raising=False)
    monkeypatch.setattr(Focus3Steering, "epoch_log", lambda self, epoch: None, raising=False)
    rng = np.random.default_rng(23)
    (s, _), d = _stub(rng.uniform(0.32, 1.78, 256), rng), np.load(HT)
    off_scores = s.compute_scores()
    s._load_thorax_lab(LAB, LAB_SHA, torch.device("cpu"))
    s._sg_head, yaw = 5, torch.tensor(rng.normal(0, 6, (256, 1)), dtype=torch.float32)
    s._f3_ring = torch.zeros(256, human_target_thorax.SG_RING, 2, len(human_target_thorax.F3_CH)); s._f3_ring[:, 5, :, TC_LAB] = yaw
    s._tx_lab_mean[:] = torch.tensor(rng.normal(0, 3, (256, 2)), dtype=torch.float32); s._tx_lab_ok[:] = torch.tensor(rng.random((256, 2)) > 0.1)
    out = s.compute_scores()
    assert all(torch.equal(out[k], off_scores[k]) for k in ("knee_curve", "force_curve")) and not torch.equal(out["thorax_curve"], off_scores["thorax_curve"])
    U = lambda z: 0.5 / (1 + z ** 2 / 2) + 0.5 * np.clip(1 - abs(z) / 8, 0, 1)
    off = 0
    for e in range(256):
        v, leg = float(s._tar_speed[e]), []
        fac = (1 + 2 * abs(float(s.target_ratio()[e]) - 1)) * (1.5 if v < 0.85 else 1.0)
        M, S = (np.array([np.interp(np.clip(v, 0.8, 1.4), LAB_D["speed"], [c[p] for c in LAB_D[k]]) for p in range(101)]) for k in ("mean", "sd"))
        for l, sg in ((0, -1.0), (1, 1.0)):
            T = float(s._leg_stride[e, l]); t = float(s._leg_onset[e, l]) - float(s._sg_tc[e, l]) + float(s._pct[e, l]) * T + 1
            p = int(np.floor(np.clip(t / T, 0, 1) * 100 + 0.5))
            zr = (sg * float(s._u_now[e, l, 2]) - d["trunk_shape"][p, 2]) / (np.hypot(d["trunk_tol_shape"][p, 2], d["trunk_tol_offset"][2]) * fac)
            zt = (float(s._u_now[e, l, 0]) - float(s._u_feat[e, l, 0]) - d["trunk_shape"][p, 3]) / (d["trunk_tol_shape"][p, 3] * fac)
            zl = (sg * float(yaw[e, 0]) - float(s._tx_lab_mean[e, l]) - M[p]) / (S[p] * fac)
            ok = s._valid[e, l] and s._u_ok[e, l] and s._tx_lab_ok[e, l]
            leg.append((U(zr) + U(zt) + U(zl)) / 3 if ok else float(s._startup[e]))
        want = np.mean(leg) * float(s._match[e]) * (not s._no_steps[e]) if s._walk[e] else 1.0
        off += abs(float(out["thorax_curve"][e]) - want) > 1e-3
    assert off == 0 and 0 < int(s._walk.sum()) < 256
    s.env = types.SimpleNamespace(progress_buf=torch.full((256,), 300), dt=1 / 30)
    s.walk_stats_warmup_s, s._log_cache = 3.0, {}
    s.step(); s.epoch_log(4)
    L = {k for k in s._log_cache if "thorax" in k}
    assert L == {f"v50/thoraxcurve_{k}" for k in TC_LOG + TC_LAB_LOG} and "lab rotation" in capsys.readouterr().out


def test_lab_curve_people_score_and_accumulation():
    """a body that follows people's curve about any mean scores z = 0 after one whole stride; refused with a wrong SHA; reset clears"""
    s = ThoraxSteering.__new__(ThoraxSteering)
    n, T = 3, 40
    s._tar_speed, s.config, s._tx_side = torch.tensor([0.8, 1.2, 1.4]), ThoraxConfig(), torch.tensor([-1.0, 1.0])
    s._load_thorax_lab(LAB, LAB_SHA, torch.device("cpu"))
    s._sg_head, s._f3_ring = 0, torch.zeros(n, human_target_thorax.SG_RING, 2, len(human_target_thorax.F3_CH))
    s.target_ratio = lambda: torch.ones(n)
    M = np.array(LAB_D["mean"]); want = np.stack([M[1], 0.5 * (M[1] + M[2]), M[2]]); off = np.array([3.0, -5.0, 0.0])
    zs = []
    for t in range(3 * T):                                                      # right leg lands every T steps; yaw = + right shoulder forward
        pct = (t % T) / T
        yaw = np.array([np.interp(100 * pct, np.arange(101), w) for w in want]) + off
        s._f3_ring[:, 0, :, TC_LAB] = torch.tensor(yaw, dtype=torch.float32)[:, None]
        landed = torch.zeros(n, 2, dtype=torch.bool); landed[:, 1] = t % T == 0
        s._thorax_lab_accumulate(landed, landed & (t >= T))
        s.knee_curve_index = lambda p=int(round(100 * pct)): (torch.full((n, 2), p), None)
        if t >= T:
            zs.append(s.thorax_lab_z()[:, 1])
    z = torch.stack(zs)
    assert s._tx_lab_ok[:, 1].all() and not s._tx_lab_ok[:, 0].any() and z.abs().max() < 0.25, z.abs().max()
    assert np.allclose(s._tx_lab_mean[:, 1].numpy(), off, atol=0.1)
    with pytest.raises(RuntimeError):
        s._load_thorax_lab(LAB, "0" * 64, torch.device("cpu"))
