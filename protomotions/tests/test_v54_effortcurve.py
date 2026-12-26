"""CPU tests of the effort curve term (human_target_effort.py, 2026-12-26).
1. recorded rollouts: hip moment, hip power and ankle power read now, both legs, against the curves of the same stride (features.derived_curves): pairing "validator" against the
   validator's own, pairing "step" against those with the state moved to the middle of the control step (where the step-mean moment is);
2. scores = independent recomputation (numpy); knee_curve / force_curve / thorax_curve unchanged; people score 1, more hip extension work or a wrong sign less;
3. left / right: swapping the legs swaps the leg scores; mirrored joint signs are the parent's (checked in 1. on both legs);
4. target file, names, MRO, log."""
import copy
import glob
import hashlib
import inspect
import json
from pathlib import Path
import types

import numpy as np
import pytest
import torch

import protomotions
from protomotions.envs.control import human_target_effort, human_target_focus3, human_target_force, human_target_knee, human_target_steering, human_target_thorax
from protomotions.envs.control.human_target_effort import (EF_CURVES, EF_LOG, EF_SHARE, EF_WORK_FROM, EF_WORKS,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteering as EffortSteering,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortVicSteeringConfig as EffortConfig)
from protomotions.envs.control.human_target_sagittal import SG_RING
from protomotions.envs.control.human_target_thorax import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxVicSteering as ThoraxSteering
from protomotions.tests import test_v54_focus3 as f3
from protomotions.tests.test_v54_sagittal import _assigned, _gv2, have_gv2

FILE = "robot_configs/human_model/human_model_v5_4/effort_curve_targets.json"
RAW = (Path(protomotions.__file__).resolve().parent / FILE).read_bytes()
SHA, D = hashlib.sha256(RAW).hexdigest(), json.loads(RAW)
DT = 1 / 30


@pytest.mark.skipif(not (have_gv2 and f3.have), reason="data not on this machine")
@pytest.mark.parametrize("pairing", ["validator", "step"])
@pytest.mark.parametrize("tag", ["kaT4_last_ss_s7_v10", "kaT4_last_ss_s7_v14"])
def test_recorded_rollout_matches_validator(tag, pairing, monkeypatch):
    if not glob.glob(f"{f3.ROLLOUTS}/{tag}/chunk_*.pt"):
        pytest.skip("rollout not on this machine")
    F, S, _, RIO = _gv2()
    from gait_val import convention as C
    ro = RIO.load_rollout(f"{f3.ROLLOUTS}/{tag}")
    ref = ro
    if pairing == "step":
        ref = copy.copy(ro); ref.dof_pos = np.asarray(ro.dof_pos, float).copy(); ref.dof_pos[:-1] = 0.5 * (ref.dof_pos[:-1] + ref.dof_pos[1:])
    ang, tt, by_leg = {s: C.leg_angles_deg(ro.dof_pos, ro.dof_names, s, ro.body) for s in "LR"}, np.arange(ro.T) * ro.dt, {}
    for (e, side, a), (_, curves, T) in f3._validator(ref).items():
        c = F.derived_curves(dict(curves=curves, T=T * ro.dt, side=side))
        Ts, pw = T * ro.dt, [c["pow_hip"], c["pow_knee"], c["pow_ankle"]]
        if pairing == "step":                                                     # work: the angle read half a step later (no averaging of two samples, which would smooth it)
            t0 = a * ro.dt + ro.dt / 2
            pw = [c[m] * np.gradient(np.radians(F.lowpass_periodic(S.resample(tt, ang[side][q][:, e], t0, t0 + Ts), Ts)), Ts / 100)
                  for m, q in (("mom_hip", "hip_flexion"), ("mom_knee", "knee_flexion"), ("mom_ankle", "ankle_dorsiflexion"))]
        by_leg.setdefault((e, side), []).append((a, [c["mom_hip"], c["pow_hip"], c["pow_ankle"], [float(np.trapz(np.clip(sg * np.asarray(pw[j]), 0, None)) * Ts / 100) for j, sg in EF_WORK_FROM]]))
    got = {(k, s): [] for k in EF_CURVES for s in "LR"}

    def on_step(s, t):
        if t < 330 or t % 5:
            return
        s._pct = (t - s._leg_onset) / s._leg_stride.clamp_min(1.0)
        s.config.effort_curve_pairing = pairing
        x, (_, p) = EffortSteering.effort_now(s), EffortSteering.knee_curve_index(s)
        for e in range(0, ro.n_env, 4):
            for l, side in enumerate("LR"):
                r = next((v for a, v in by_leg.get((e, side), ()) if abs(a - float(s._sg_tc[e, l])) < 0.05), None)
                if r is None or float(s._pct[e, l]) > 0.97:
                    continue
                for i, k in enumerate(EF_CURVES):
                    got[(k, side)].append((float(x[e, l, i]), r[i][int(p[e, l])]))

    landing, work = {}, []

    def strides(s, t):                                                             # joint work of each whole stride, as update_gait asks for it
        now = torch.full((ro.n_env, 2), float(t))
        if "tc" in landing and bool(s._landed_now.any()):
            s.config.effort_curve_pairing = pairing
            w = EffortSteering.stride_work(s, (now - landing["tc"]).clamp(0, SG_RING - 3), (now - s._sg_tc).clamp(0, 1))
            for e, l in torch.nonzero(s._landed_now & (landing["n"] >= 1)).tolist():
                c = next((v for a, v in by_leg.get((e, "LR"[l]), ()) if abs(a - float(landing["tc"][e, l])) < 0.05), None)
                if c is not None:
                    work.append((w[e, l].tolist(), c[3]))
        landing.update(tc=s._sg_tc.clone(), n=s._leg_strides.clone())
        on_step(s, t)

    f3._online(ro, monkeypatch, strides)
    work = np.array(work)                                                          # [strides, 2, 4]
    for i, k in enumerate(EF_WORKS):
        x, y = work[:, 0, i], work[:, 1, i]; d = np.abs(x - y)
        print(f"  {tag} {pairing} {k}: {len(work)} strides, here {x.mean():.4f} validator's functions {y.mean():.4f} J/kg, |diff| max {d.max():.4f}")
        assert len(work) > 100 and abs(x.mean() / y.mean() - 1) < 0.02 and np.percentile(d, 95) < 0.03 * y.mean(), k
    for (k, side), x in got.items():
        x = np.array(x); d = np.abs(x[:, 0] - x[:, 1]); r = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        print(f"  {tag} {pairing} {k:12s} {side} n {len(x)} r {r:+.3f} |diff| median {np.median(d):.3f} p95 {np.percentile(d, 95):.3f} (SD of the curve {x[:, 1].std():.3f})")
        lo, med = (0.95, 0.15) if k == "hip_moment" else (0.9, 0.15) if pairing == "validator" else (0.88, 0.2)     # "step": one-step difference, noisier than two; that noise is signal_rms in the tolerance
        assert r > lo and np.median(d) < med * x[:, 1].std(), (k, side)          # percent uses the LAST stride's length, as in training


def _stub(v, rng, pairing="validator"):
    n = len(v)
    s = EffortSteering.__new__(EffortSteering)
    s.config = EffortConfig(effort_curve_file=FILE, effort_curve_sha256=SHA, effort_curve_pairing=pairing)
    s.env = types.SimpleNamespace(progress_buf=torch.full((n,), 300), dt=DT)
    s._tar_speed = torch.tensor(v, dtype=torch.float32)
    ratio = torch.tensor(rng.uniform(0.8, 1.2, n), dtype=torch.float32)
    s.target_ratio = lambda: ratio
    s._leg_stride = torch.tensor(rng.integers(28, 45, (n, 2)), dtype=torch.float32)
    s._leg_onset = torch.full((n, 2), 100.0)
    s._sg_tc = s._leg_onset - torch.tensor(rng.random((n, 2)), dtype=torch.float32)
    s._pct = torch.tensor(rng.integers(0, 40, (n, 2)), dtype=torch.float32) / s._leg_stride
    s._sig = torch.tensor(rng.normal(0, 0.5, (n, 2, 15)), dtype=torch.float32)
    s._sg_head = 1                                                                 # the ring wraps around: 1, 0, 99
    s._sg_kin = torch.tensor(rng.normal(0, 3, (n, SG_RING, 2, 3)), dtype=torch.float32)
    s._valid = torch.tensor(rng.random((n, 2)) > 0.2)
    s._walk = s._tar_speed >= s.config.cadence_min_speed
    s._startup = torch.tensor(rng.random(n) > 0.7) & s._walk
    s._match = torch.tensor(rng.uniform(0.5, 1.0, n), dtype=torch.float32)
    s._no_steps = torch.tensor(rng.random(n) > 0.9)
    s._load_effort_curve(torch.device("cpu"))
    s._ef_work[:] = torch.tensor(rng.uniform(0, 0.5, (n, 2, 4)), dtype=torch.float32)
    s._ef_work_ok[:] = torch.tensor(rng.random((n, 2)) > 0.1)
    return s


U = lambda z: 0.5 / (1 + z ** 2 / 2) + 0.5 * np.clip(1 - abs(z) / 8, 0, 1)


@pytest.mark.parametrize("pairing", ["validator", "step"])
def test_scores_equal_recomputation(monkeypatch, pairing):
    monkeypatch.setattr(ThoraxSteering, "compute_scores", lambda self: {"knee_curve": 1}, raising=False)
    rng = np.random.default_rng(7)
    s = _stub(rng.uniform(0.2, 1.7, 256), rng, pairing)
    r = s.compute_scores()
    assert set(r) == {"knee_curve", "effort_curve"} and r["knee_curve"] == 1
    out, off = r["effort_curve"].numpy(), 0
    mean, tol = np.array(D["mean"]), np.sqrt(np.array(D["sd"]) ** 2 + np.array(D["signal_rms"])[..., None] ** 2)
    for e in range(256):
        v, leg = float(s._tar_speed[e]), []
        for l in (0, 1):
            t = float(s._leg_onset[e, l]) - float(s._sg_tc[e, l]) + float(s._pct[e, l]) * float(s._leg_stride[e, l])
            p = int(np.floor(np.clip(t / float(s._leg_stride[e, l]), 0, 1) * 100 + 0.5))
            q = s._sg_kin[e, [1, 0, 99], l].numpy()                                 # now, one step ago, two steps ago
            w = np.radians(q[0] - q[2]) / (2 * DT) if pairing == "validator" else np.radians(q[0] - q[1]) / DT
            m = s._sig[e, l, 7:10].numpy(); x = (m[0], m[0] * w[0], m[2] * w[2])
            k = (1 + 2 * abs(float(s.target_ratio()[e]) - 1)) * (1.5 if v < 0.65 else 1.0)
            y = [U((x[i] - np.interp(v, D["speed"], mean[:, i, p])) / (np.interp(v, D["speed"], tol[:, i, p]) * k)) for i in range(3)]
            wm, ws = np.array(D["work"]["mean"]), np.array(D["work"]["sd"])
            y += [U((float(s._ef_work[e, l, i]) - np.interp(v, D["speed"], wm[:, i])) / (np.interp(v, D["speed"], ws[:, i]) * k)) for i in range(4)]
            y = np.dot([1 / 12, 1 / 12, 1 / 6, 1 / 6, 1 / 4, 1 / 12, 1 / 6], y)
            leg.append(y if s._valid[e, l] and s._ef_work_ok[e, l] else float(s._startup[e]))
        want = np.mean(leg) * float(s._match[e]) * (not s._no_steps[e]) if s._walk[e] else 1.0
        off += abs(out[e] - want) > 1e-3
    assert off == 0 and 0 < int(s._walk.sum()) < 256


def _people(s, speed):
    """state that produces people's mean curve exactly at each leg's percent; returns the curve values [N, 2, 3]"""
    s.target_ratio = lambda: torch.ones(len(s._tar_speed))
    s._valid[:] = s._ef_work_ok[:] = True; s._match[:] = 1; s._no_steps[:] = False; s._ef_work[:] = torch.tensor(D["work"]["mean"][D["speed"].index(speed)])
    _, p = s.knee_curve_index()
    y = torch.tensor(D["mean"][D["speed"].index(speed)], dtype=torch.float32)[:, p].permute(1, 2, 0)
    return y


def _set(s, y):
    """hip moment, hip power, ankle power -> moment signals and angles two steps back"""
    s._sg_kin[:] = 0
    mh = torch.where(y[..., 0].abs() < 1e-4, torch.full_like(y[..., 0], 1e-4), y[..., 0])
    s._sig[..., 7], s._sig[..., 9] = y[..., 0], 1.0
    s._sg_kin[:, 1, :, 0] = torch.rad2deg(y[..., 1] / mh * 2 * DT); s._sg_kin[:, 1, :, 2] = torch.rad2deg(y[..., 2] * 2 * DT)
    return s.compute_scores()["effort_curve"]


def test_people_score_one_signs_and_sides(monkeypatch, capsys):
    monkeypatch.setattr(ThoraxSteering, "compute_scores", lambda self: {}, raising=False)
    monkeypatch.setattr(ThoraxSteering, "step", lambda self: None, raising=False)
    monkeypatch.setattr(ThoraxSteering, "epoch_log", lambda self, epoch: None, raising=False)
    s = _stub(np.full(200, 1.0), np.random.default_rng(8))
    y = _people(s, 1.0)
    assert torch.allclose(_set(s, y), torch.ones(200), atol=2e-2)
    s._pct = torch.full((200, 2), 0.05); s._leg_stride[:] = 33.0; s._sg_tc[:] = 100.0            # 5 %: hip extends (-) and generates
    y = _people(s, 1.0)
    assert (y[..., 0] < 0).all() and (y[..., 1] > 0).all()
    one = lambda f: float(_set(s, y * torch.tensor(f)).mean())
    people, more, opposite = one([1.0, 1.0, 1.0]), one([1.5, 3.0, 1.0]), one([-1.0, 1.0, 1.0])
    print(f"5 % of the stride: people {people:.3f}, hip power x 3 {more:.3f}, flexing hip {opposite:.3f}")
    assert people > 0.99 and more < people - 0.05 and opposite < people - 0.02
    s._pct = torch.full((200, 2), 0.55)                                                         # push-off: too little ankle power scores less
    y = _people(s, 1.0)
    assert (y[..., 2] > 1).all() and one([1.0, 1.0, 0.3]) < one([1.0, 1.0, 1.0]) - 0.04
    base, w = one([1.0, 1.0, 1.0]), torch.tensor(D["work"]["mean"][1])                          # work of the last stride, each number: too little and too much score less
    for i, share in enumerate(EF_SHARE[3:]):
        for f in (0.5, 1.5):
            s._ef_work[:] = w; s._ef_work[..., i] = f * w[i]
            assert float(s.compute_scores()["effort_curve"].mean()) < base - 0.2 * share, (EF_WORKS[i], f)
    s._ef_work[:] = w
    s._ef_work_ok[:, 0] = False; s._startup[:] = False                                          # no whole stride yet: that leg scores as in the parent's gate
    assert float(s.compute_scores()["effort_curve"].max()) <= 0.51
    # left / right: different legs, then the same values with the legs exchanged
    rng = np.random.default_rng(9); s = _stub(np.full(64, 1.2), rng); s._valid[:] = s._ef_work_ok[:] = True
    z = s.effort_curve_z(s.effort_now()); a = s.compute_scores()["effort_curve"]
    for k in ("_sig", "_pct", "_leg_stride", "_leg_onset", "_sg_tc", "_ef_work"):
        setattr(s, k, getattr(s, k).flip(1))
    s._sg_kin = s._sg_kin.flip(2)
    assert torch.equal(s.effort_curve_z(s.effort_now()), z.flip(1)) and torch.allclose(s.compute_scores()["effort_curve"], a, atol=1e-6)
    s.walk_stats_warmup_s, s._log_cache = 3.0, {}
    x = s.effort_now(); s.step(); s.step(); s.epoch_log(4)
    L = {k: float(v) for k, v in s._log_cache.items()}
    assert "[v50_effortcurve] epoch 4" in capsys.readouterr().out and set(L) == {f"v50/effortcurve_{k}" for k in (*EF_LOG, "hip_moment_10_30")}
    assert abs(L["v50/effortcurve_hip_positive_power"] - float(x[..., 1].clamp_min(0).mean())) < 1e-5
    w = (s._pct >= 0.1) & (s._pct <= 0.3)
    assert abs(L["v50/effortcurve_hip_moment_10_30"] - float(x[..., 0][w].mean())) < 1e-5 and float(s._ef_acc.abs().sum()) == 0


@pytest.mark.parametrize("pairing", ["validator", "step"])
def test_ankle_work_update_and_reset(monkeypatch, pairing):
    """a leg's work changes only when it lands after a whole stride that fits the ring; reset clears it"""
    s = _stub(np.full(6, 1.0), np.random.default_rng(3), pairing)
    t = torch.arange(SG_RING, dtype=torch.float32)
    s._sg_head = 0                                                                 # entry -k is k steps old: ankle angle 5 sin(phase) deg, moment 1 N m/kg
    ph = 2 * np.pi * (-t) / 30; s._sg_kin[:, (-torch.arange(SG_RING)) % SG_RING, :, 2] = (5 * torch.sin(ph))[None, :, None].expand(6, -1, 2); s._sg_kin[..., :2] = 0
    s._sg_frc = torch.zeros(6, SG_RING, 2, 6); s._sg_frc[..., 2] = 1.0
    s.env.progress_buf[:] = 300
    s._leg_strides = torch.tensor([[3, 3], [0, 3], [3, 3], [3, 3], [3, 3], [3, 3]])
    s._sg_tc = torch.full((6, 2), 269.5); s._sg_tc[2, 0] = 300.0 - SG_RING          # leg (2, 0): stride longer than the ring
    s._ef_work[:] = -1.0; s._ef_work_ok[:] = False
    land = torch.tensor([[1, 0], [1, 1], [1, 0], [0, 0], [1, 1], [0, 1]], dtype=torch.bool)

    def parent(self):
        self._leg_strides += land.long(); self._sg_tc = torch.where(land, torch.full_like(self._sg_tc, 299.5), self._sg_tc)
    monkeypatch.setattr(ThoraxSteering, "update_gait", parent, raising=False)
    monkeypatch.setattr(ThoraxSteering, "reset", lambda self, env_ids: None, raising=False)
    s.update_gait()
    want = torch.tensor([[1, 0], [0, 1], [0, 0], [0, 0], [1, 1], [0, 1]], dtype=torch.bool)
    assert torch.equal(s._ef_work_ok, want) and (s._ef_work[~want] == -1).all() and (s._ef_work[want][:, :3].abs() < 1e-6).all()
    x = 2 * np.radians(5)                                                           # moment 1, angle +-5 deg: positive work of one period = peak to peak angle (rad), less the 10 Hz filter's share
    assert torch.allclose(s._ef_work[want][:, 3], torch.full((int(want.sum()),), x), rtol=0.02), s._ef_work[want]
    s.reset(torch.tensor([0, 4]))
    assert not s._ef_work_ok[[0, 4]].any() and (s._ef_work[[0, 4]] == 0).all() and s._ef_work_ok[1, 1] and s._ef_work_ok[5, 1]
    s.reset(torch.tensor([], dtype=torch.long))


def test_file_names_and_mro():
    s = EffortSteering.__new__(EffortSteering)
    for bad in (dict(effort_curve_sha256="0" * 64), dict(effort_curve_sha256=SHA, effort_curve_pairing="x")):
        s.config = EffortConfig(effort_curve_file=FILE, **bad)
        with pytest.raises((RuntimeError, ValueError)):
            s._load_effort_curve(torch.device("cpu"))
    people = [x for v in D["people"].values() for x in v]
    assert min(len(v) for v in D["people"].values()) >= 10 and all(x.split(":")[0] in ("WBDS", "VC") for x in people)
    new = _assigned(human_target_effort)
    for m in (human_target_focus3, human_target_steering, human_target_knee, human_target_force, human_target_thorax):
        assert abs(sum(EF_SHARE) - 1) < 1e-12 and len(EF_SHARE) == 7 and not (new & _assigned(m)) - {"_log_cache"}
    assert EffortSteering.__mro__[1] is ThoraxSteering
    for meth in ("reset", "update_gait", "__init__", "compute_scores", "step", "epoch_log"):
        assert "super()." in inspect.getsource(EffortSteering.__dict__[meth])
    assert EffortConfig()._target_ == f"{human_target_effort.__name__}.{EffortSteering.__name__}"
