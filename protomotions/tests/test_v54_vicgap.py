"""CPU tests of the A+B continuation terms (human_target_vicgap.py, 2026-12-20, e10_teacher_v54_gap_runs): VU / VF / VUF classes,
frontal_targets score (validator definitions, zero penalty at the human mean, monotone, L/R mirror, no NaN, reset), VIC continuation."""
import math
import os
import sys
import types

import numpy as np
import pytest
import torch

from protomotions.envs.control.human_target_steering import HumanTargetSteering
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering
from protomotions.envs.control.human_target_upper import HumanTargetUpperSteering
from protomotions.envs.control.human_target_vic import HumanTargetVicSteering
from protomotions.envs.control.human_target_vicgap import (FR_CH, FR_RING, FRONTAL_FEATS, HumanTargetFrontalSteering,
                                                           HumanTargetFrontalSteeringConfig, HumanTargetFrontalVicSteering,
                                                           HumanTargetFrontalVicSteeringConfig, HumanTargetUpperFrontalVicSteering,
                                                           HumanTargetUpperFrontalVicSteeringConfig, HumanTargetUpperVicSteering,
                                                           HumanTargetUpperVicSteeringConfig, lowpass_periodic, stride_features)
from protomotions.envs.control.vic_steering import VicSteering

GV = "/home/ghlee/scratch/hp2_gait_rows/tools/validation/gait_val_v1"
TARGETS = "/home/ghlee/human-plant-v2/output/261220/e10_teacher_v54_gap_runs/data/frontal_targets_design_r1.npz"


def test_mro_and_configs():
    m = HumanTargetUpperFrontalVicSteering.__mro__
    order = [HumanTargetUpperSteering, HumanTargetFrontalSteering, HumanTargetSymSteering, HumanTargetVicSteering, HumanTargetSteering, VicSteering]
    assert [m.index(c) for c in order] == sorted(m.index(c) for c in order)
    for cls in (HumanTargetUpperVicSteering, HumanTargetFrontalVicSteering):
        assert HumanTargetSymSteering in cls.__mro__ and VicSteering in cls.__mro__
    c = HumanTargetUpperFrontalVicSteeringConfig()
    assert c._target_.endswith("human_target_vicgap.HumanTargetUpperFrontalVicSteering")
    for k in ("upper_span", "frontal_span", "sym_joints", "vic_law", "alpha_init", "targets_file"):
        assert hasattr(c, k)
    assert HumanTargetUpperVicSteeringConfig()._target_.endswith("HumanTargetUpperVicSteering")
    assert HumanTargetFrontalVicSteeringConfig()._target_.endswith("HumanTargetFrontalVicSteering")


def _gv():
    if GV not in sys.path:
        sys.path.insert(0, GV)
    from gait_val import features as F1
    return F1


@pytest.mark.skipif(not os.path.isdir(GV), reason="validator not on this machine")
def test_lowpass_and_features_match_validator():
    F1 = _gv()
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(4, 101)), -1)
    T = np.array([0.9, 1.1, 1.3, 2.0])
    ours = lowpass_periodic(torch.tensor(x), torch.tensor(T)).numpy()
    ref = np.stack([F1.lowpass_periodic(x[i], T[i]) for i in range(4)])
    assert np.allclose(ours, ref, atol=1e-9)
    curves = rng.normal(size=(3, 101, 5))
    stance = np.array([61.0, 58.4, 99.0])
    f = stride_features(torch.tensor(curves), torch.tensor(stance)).numpy()
    for i in range(3):
        c = curves[i]
        st = int(round(min(max(stance[i], 10.0), 95.0)))
        want = [np.ptp(c[:, 0]), np.ptp(c[:, 1]), np.ptp(c[:, 2]), c[:100, 2].mean(), c[:100, 3].mean(), np.max(c[: st // 2 + 1, 4])]
        assert np.allclose(f[i], want, atol=1e-12)


def _stub(feat_L, feat_R, speed=1.0, ratio=1.0):
    mu = torch.tensor([[8.5, 10.4, 15.2, 2.4, -2.7, 1.02], [8.6, 10.6, 14.7, 2.1, -2.5, 1.03], [10.5, 13.0, 16.2, 1.4, -3.3, 1.12]])
    sd = torch.tensor([[3.2, 3.8, 4.0, 1.9, 5.0, 0.034], [3.0, 3.35, 3.6, 1.8, 4.4, 0.04], [3.2, 4.65, 3.6, 1.85, 5.1, 0.077]])
    s = HumanTargetFrontalSteering.__new__(HumanTargetFrontalSteering)
    s.config = HumanTargetFrontalSteeringConfig()
    s._F = dict(speed=torch.tensor([0.8, 1.0, 1.4]), feat_mean=mu, feat_sd=sd)
    s._tar_speed = torch.tensor([speed])
    s.target_ratio = lambda: torch.tensor([ratio])
    s._f_feat = torch.tensor([[feat_L, feat_R]], dtype=torch.float32)
    return s, mu[1].tolist()


def test_zero_penalty_at_mean_monotone_and_slope_far_off():
    s, m = _stub([0] * 6, [0] * 6)
    s, _ = _stub(m, m)
    leg, z = s.frontal_leg_scores()
    assert torch.allclose(leg, torch.ones(1, 2), atol=1e-6) and float(z.abs().max()) < 1e-5
    prev = 1.0
    for rot_rom in (14.0, 20.0, 24.4, 35.0, 49.0):                 # pelvis rotation range growing away from people (A: 24.4 deg)
        x = list(m); x[1] = rot_rom
        s, _ = _stub(x, x)
        leg, z = s.frontal_leg_scores()
        assert float(leg[0, 0]) < prev
        prev = float(leg[0, 0])
    x = list(m); x[5] = 1.50                                       # GRF first peak of A: z 11.7, still on the linear part
    a, _ = _stub(x, x); x[5] = 1.45; b, _ = _stub(x, x)
    assert float(b.frontal_leg_scores()[0][0, 0] - a.frontal_leg_scores()[0][0, 0]) > 0.003
    x = list(m); x[4] = 17.6                                       # hip internal rotation mean of A (+ internal)
    y = list(m); y[4] = 2 * m[4] - 17.6                            # same distance on the other side of the mean
    a, b = _stub(x, x)[0].frontal_leg_scores()[0], _stub(y, y)[0].frontal_leg_scores()[0]
    assert torch.allclose(a, b, atol=1e-6) and float(a[0, 0]) < 0.95 and torch.isfinite(a).all()
    big, _ = _stub([1e4] * 6, [-1e4] * 6)
    assert torch.isfinite(big.frontal_leg_scores()[0]).all() and float(big.frontal_leg_scores()[0].min()) >= 0.0


def test_mirror_and_speed_tolerance():
    s, m = _stub([0] * 6, [0] * 6)
    off = list(m); off[1], off[4] = 30.0, 15.0
    l1 = _stub(m, off)[0].frontal_leg_scores()[0]
    l2 = _stub(off, m)[0].frontal_leg_scores()[0]
    assert torch.allclose(l1, l2.flip(-1)) and float(l1[0, 0]) > float(l1[0, 1])
    a = _stub(off, off, speed=1.0)[0].frontal_leg_scores()[0]
    b = _stub(off, off, speed=0.5)[0].frontal_leg_scores()[0]          # below 0.65 m/s: 1.5 x tolerance
    c = _stub(off, off, speed=1.0, ratio=1.3)[0].frontal_leg_scores()[0]   # unnatural cadence: wider
    assert torch.all(b > a) and torch.all(c > a)
    s, _ = _stub(m, m, speed=1.2)
    mu, _ = s._frontal_targets()
    assert torch.allclose(mu[0], (s._F["feat_mean"][1] + s._F["feat_mean"][2]) / 2, atol=1e-5)


def test_stride_accumulator_and_reset(monkeypatch):
    """update_gait: features of each leg's last whole stride from the ring (landing to landing), low-passed; reset clears."""
    n, period = 2, 30
    s = HumanTargetFrontalSteering.__new__(HumanTargetFrontalSteering)
    s.config = HumanTargetFrontalSteeringConfig()
    s.env = types.SimpleNamespace(dt=1 / 30)
    s._leg_strides = torch.zeros(n, 2, dtype=torch.long)
    s._leg_stride = torch.zeros(n, 2)
    s._stance_pct = torch.full((n, 2), 60.0)
    s._f_ring = torch.zeros(n, FR_RING, 2, len(FR_CH))
    s._f_i = -1
    s._f_feat = torch.zeros(n, 2, len(FRONTAL_FEATS))
    s._f_ok = torch.zeros(n, 2, dtype=torch.bool)
    t = {"k": 0}

    def fake_parent(self):
        k = t["k"]
        land = torch.tensor([[k % period == 0, (k + period // 2) % period == 0]] * n)
        self._leg_stride = torch.where(land, torch.full_like(self._leg_stride, period), self._leg_stride)
        self._leg_strides += land.long()

    def fake_now(self):
        ph = 2 * math.pi * t["k"] / period
        x = torch.zeros(n, 2, len(FR_CH))
        x[..., 0] = 4 * math.sin(ph)                          # obliquity range 8
        x[..., 1] = 12 * math.cos(ph)                         # rotation range 24
        x[..., 2] = 3 + 7 * math.sin(ph)                      # adduction mean 3, range 14
        x[:, 0, 3], x[:, 1, 3] = 17.0, -2.0                   # hip rotation mean: L 17, R -2
        x[..., 4] = 0.8 + 0.4 * max(0.0, math.sin(ph))        # vertical force
        return x

    monkeypatch.setattr(HumanTargetSteering, "update_gait", fake_parent)
    monkeypatch.setattr(HumanTargetFrontalSteering, "_frontal_now", fake_now)
    for k in range(4 * period + 1):
        t["k"] = k
        s.update_gait()
    assert bool(s._f_ok.all()) and torch.isfinite(s._f_feat).all()
    f = s._f_feat[0]
    assert torch.allclose(f[:, 0], torch.tensor([8.0, 8.0]), atol=0.15)
    assert torch.allclose(f[:, 1], torch.tensor([24.0, 24.0]), atol=0.4)
    assert torch.allclose(f[:, 2], torch.tensor([14.0, 14.0]), atol=0.3) and torch.allclose(f[:, 3], torch.tensor([3.0, 3.0]), atol=0.05)
    assert torch.allclose(f[:, 4], torch.tensor([17.0, -2.0]), atol=1e-4)
    assert bool((f[:, 5] > 0.8).all()) and bool((f[:, 5] <= 1.2 + 1e-4).all())
    monkeypatch.setattr(HumanTargetSymSteering, "reset", lambda self, ids: None)
    s.reset(torch.tensor([1]))
    assert not bool(s._f_ok[1].any()) and float(s._f_feat[1].abs().max()) == 0.0 and bool(s._f_ok[0].all())


@pytest.mark.skipif(not os.path.isfile(TARGETS), reason="e10 target file not on this machine")
def test_target_file():
    d = np.load(TARGETS)
    assert tuple(str(x) for x in d["feat_names"]) == FRONTAL_FEATS and np.allclose(d["speed"], [0.8, 1.0, 1.4])
    assert np.all(d["feat_sd"] > 0) and d["feat_mean"].shape == (3, 6)
    m = dict(zip(FRONTAL_FEATS, d["feat_mean"][1]))
    assert 5 < m["pelvis_rotation_rom"] < 15 and 0.95 < m["grf_vertical_peak1"] < 1.1 and -6 < m["hip_rotation_mean"] < 2
    src = __import__("json").loads(str(d["sources_json"]))
    assert "design" in src["rule"] and all(len(v) > 30 for v in src["subjects"].values())


def test_vic_continuation_dict():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 import VIC
    from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import VIC_CONT
    assert (VIC_CONT["alpha_init"], VIC_CONT["beta_init"], VIC_CONT["schedule"]) == (1.0, 0.0, False)
    assert {k: v for k, v in VIC_CONT.items() if VIC[k] != v} == {"alpha_init": 1.0, "beta_init": 0.0, "schedule": False}
