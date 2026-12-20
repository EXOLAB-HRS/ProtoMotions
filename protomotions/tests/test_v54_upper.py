"""CPU tests of the upper-body human-target score (human_target_upper.py, 2026-12-20, run ft-posesymA-to-upper-r1)."""
import math
import os
import sys
import types

import numpy as np
import pytest
import torch

from protomotions.envs.control.human_target_upper import (ARM_FEATS, FEATS, TRUNK_FEATS, HumanTargetUpperSteering,
                                                          HumanTargetUpperSteeringConfig, quat_to_mat, rot_z, upper_channels,
                                                          upper_score, yxz_deg)

GVA = "/home/ghlee/scratch/hp2_gait_rows/tools/validation/gait_val_v1_additions_261220"
TARGETS = "/home/ghlee/human-plant-v2/output/261220/e09_teacher_v54_upper_body/data/upper_targets_vc_design_r2.npz"
D = math.radians


def Ry(a):
    a = torch.as_tensor(a, dtype=torch.float32); c, s, o = torch.cos(a), torch.sin(a), torch.zeros_like(a)
    return torch.stack([c, o, s, o, o + 1, o, -s, o, c], -1).view(*a.shape, 3, 3)


def Rx(a):
    a = torch.as_tensor(a, dtype=torch.float32); c, s, o = torch.cos(a), torch.sin(a), torch.zeros_like(a)
    return torch.stack([o + 1, o, o, o, c, -s, o, s, c], -1).view(*a.shape, 3, 3)


def Rz(a):
    return rot_z(torch.as_tensor(a, dtype=torch.float32))


def chans(Rp, Rc, Rh, RuL, RuR, elbow=(0.0, 0.0), heading=0.0):
    t = lambda R: R.reshape(1, 3, 3)
    return upper_channels(t(Rp), t(Rc), t(Rh), torch.stack([t(RuL), t(RuR)], 1), torch.tensor([list(elbow)]),
                          torch.tensor([heading]))[0]


I = torch.eye(3)
CH = {k: i for i, k in enumerate(("thorax_tilt", "thorax_obl", "trunk_rot", "pelvis_rot", "head_pitch", "head_roll", "sh_flex", "sh_abd", "elbow"))}


def test_quat_and_euler():
    q = torch.tensor([0.0, math.sin(D(10)), 0.0, math.cos(D(10))])          # 20 deg about +y, xyzw
    assert torch.allclose(quat_to_mat(q), Ry(D(20)), atol=1e-6)
    R = Ry(D(12)) @ Rx(D(-7)) @ Rz(D(25))
    assert torch.allclose(yxz_deg(R), torch.tensor([12.0, -7.0, 25.0]), atol=1e-4)


def test_zero_pose_all_zero_and_signs():
    x = chans(I, I, I, I, I)
    assert torch.allclose(x, torch.zeros_like(x), atol=1e-5)
    x = chans(Ry(D(10)), Ry(D(20)), Ry(D(-15)), I, I)                      # pelvis 10 + trunk 10: thorax 20 forward; head back 15
    assert abs(x[0, CH["thorax_tilt"]] - 20) < 1e-4 and abs(x[0, CH["head_pitch"]] + 15) < 1e-4
    # arms relative to the CHEST: a flexed thorax with arms following it = no shoulder flexion
    x = chans(I, Ry(D(20)), I, Ry(D(20)), Ry(D(20)))
    assert torch.allclose(x[:, CH["sh_flex"]], torch.zeros(2), atol=1e-4)
    # Shoulder_y negative = elbow forward = flexion +; L abduction = +x rotation, R abduction = -x rotation (validator tests)
    x = chans(I, I, I, Ry(D(-40)), Ry(D(-40)))
    assert torch.allclose(x[:, CH["sh_flex"]], torch.tensor([40.0, 40.0]), atol=1e-4)
    x = chans(I, I, I, Rx(D(30)), Rx(D(-30)))
    assert torch.allclose(x[:, CH["sh_abd"]], torch.tensor([30.0, 30.0]), atol=1e-4)
    x = chans(I, I, I, I, I, elbow=(D(-25) * 180 / math.pi, -10.0))     # raw Elbow_y deg -> flexion = -Elbow_y
    assert torch.allclose(x[:, CH["elbow"]], torch.tensor([25.0, 10.0]), atol=1e-4)
    x = chans(Rz(D(5)), Rz(D(-8)), I, I, I)                                 # thorax turned -13 deg against the pelvis
    assert abs(abs(x[0, CH["trunk_rot"]]) - 13) < 1e-4 and abs(x[0, CH["pelvis_rot"]] - 5) < 1e-4


def test_heading_invariance():
    psi = D(37)
    Rp, Rc, Rh = Ry(D(8)) @ Rz(D(4)), Ry(D(25)) @ Rx(D(3)) @ Rz(D(-6)), Ry(D(40)) @ Rx(D(-5))
    RuL, RuR = Rc @ Ry(D(-30)) @ Rx(D(20)), Rc @ Ry(D(10)) @ Rx(D(-12))
    a = chans(Rp, Rc, Rh, RuL, RuR)
    W = Rz(psi)
    b = chans(W @ Rp, W @ Rc, W @ Rh, W @ RuL, W @ RuR, heading=psi)
    assert torch.allclose(a, b, atol=1e-3)


@pytest.mark.skipif(not os.path.isdir(GVA), reason="validator package not on this machine")
def test_matches_validator_convention():
    sys.path.insert(0, GVA)
    from gva import convention_x as CX
    g = torch.Generator().manual_seed(3)
    for _ in range(20):
        ang = (torch.rand(5, 3, generator=g) - 0.5) * D(60)
        Rp, Rc, Rh, RuL, RuR = (Ry(a[0]) @ Rx(a[1]) @ Rz(a[2]) for a in ang)
        RuL, RuR = Rc @ RuL, Rc @ RuR
        psi = float(torch.rand(1, generator=g) * 6 - 3)
        W = Rz(psi)
        x = chans(W @ Rp, W @ Rc, W @ Rh, W @ RuL, W @ RuR, elbow=(-20.0, -35.0), heading=psi)
        Hn = lambda R: (CX.rot_z(-psi) @ (W @ R).numpy().astype(float))
        for k, side in enumerate("LR"):
            ref = CX.upper_channels(Hn(Rc), Hn(Rh), {"L": Hn(RuL), "R": Hn(RuR)}, {"L": D(-20), "R": D(-35)}, 0.0, side)
            assert abs(float(x[k, CH["sh_flex"]]) - ref["sh_flex"]) < 1e-3
            assert abs(float(x[k, CH["sh_abd"]]) - ref["sh_abd"]) < 1e-3
            assert abs(float(x[k, CH["elbow"]]) - ref["elbow"]) < 1e-3
            assert abs(float(x[k, CH["thorax_tilt"]]) - ref["thorax_tilt"]) < 1e-3
            assert abs(abs(float(x[k, CH["thorax_obl"]])) - abs(ref["thorax_obl"])) < 1e-3
            assert abs(float(x[k, CH["head_pitch"]]) - ref["head_pitch"]) < 1e-3
            assert abs(abs(float(x[k, CH["head_roll"]])) - abs(ref["head_obl"])) < 1e-3
            pt, po, pr = CX.pelvis_ipsi_deg(Hn(Rp), side)
            U = np.array([[ref["thorax_tilt"], ref["thorax_obl"], ref["thorax_rot"]]])
            A = np.array([[pt, po, pr]])
            tr = CX.trunk_rel(U, A, CX.ipsi_l(side))[0, 2]
            assert abs(abs(float(x[k, CH["trunk_rot"]])) - abs(tr)) < 1e-3, (float(x[k, CH["trunk_rot"]]), tr)
            assert abs(abs(float(x[k, CH["pelvis_rot"]])) - abs(pr)) < 1e-3


def test_upper_score_keeps_slope_far_off():
    z = torch.tensor([0.0, 1.0, 4.0, 8.0, 12.4, 16.0, 20.0])
    s = upper_score(z, 0.5, 16.0)
    assert float(s[0]) == 1.0 and torch.all(s[1:5] < s[:4])
    assert float(s[4] - upper_score(torch.tensor(13.4), 0.5, 16.0)) > 0.5 / 16 * 0.99     # linear slope 1/32 per SD still there
    old = 0.5 * (1 / (1 + 0.5 * 12.4 ** 2)) + 0.5 * max(0.0, 1 - 12.4 / 4)                  # posture_means span 4: no linear part
    assert old < 0.007


def _stub(feat_L, feat_R, lag=(2.2, 2.2), speed=1.0):
    """HumanTargetUpperSteering without an env: targets = 1.0 / 1.4 m/s tables with fixed SDs, stride features given per leg."""
    F = len(FEATS)
    mu = torch.tensor([[4.5, 1.0, 1.27, 2.49, 2.2, 1.72, 1.3, -3.8, 11.2, 3.2, 2.2]] * 2)
    sd = torch.tensor([[2.7, 0.3, 0.49, 0.23, 0.34, 0.47, 0.46, 4.5, 3.7, 0.45, 3.3]] * 2)
    s = HumanTargetUpperSteering.__new__(HumanTargetUpperSteering)
    s.config = HumanTargetUpperSteeringConfig()
    s._U = dict(speed=torch.tensor([1.0, 1.4]), feat_mean=mu, feat_sd=sd, sh_shape=torch.zeros(2, 101), sh_shape_sd=torch.full((2, 101), 3.0))
    s._tar_speed = torch.tensor([speed])
    s.target_ratio = lambda: torch.ones(1)
    s._u_feat = torch.tensor([[feat_L, feat_R]], dtype=torch.float32)
    s._arm_lag = torch.tensor([[lag[1], lag[0]]])           # [:, leg] = arm opposite to that leg
    s._u_now = torch.zeros(1, 2, 9)
    s._u_now[..., 6] = s._u_feat[..., 7]                    # shoulder flexion now = its stride mean: zero shape error
    s._pct = torch.tensor([[0.3, 0.8]])
    s._leg_stride = torch.tensor([[33.0, 33.0]])
    assert mu.shape[1] == F
    return s, mu[0].tolist()


def test_zero_penalty_at_human_mean_and_penalties():
    s, m = _stub([0] * 10, [0] * 10)
    mean = m[:10]
    s, _ = _stub(mean, mean)
    leg, z = s.upper_leg_scores()
    assert torch.allclose(leg, torch.ones(1, 2), atol=1e-6) and float(z.abs().max()) < 1e-5
    raised = list(mean); raised[7], raised[8] = 51.0, 37.8                  # run A left arm: flexion 51, abduction 38 deg
    s, _ = _stub(raised, mean)
    leg, z = s.upper_leg_scores()
    assert float(leg[0, 0]) < 0.9 and math.isclose(float(leg[0, 1]), 1.0, abs_tol=1e-6)   # only the left stride / arm pays
    lean = list(mean); lean[0] = 31.0                                           # thorax 31 deg forward
    s, _ = _stub(lean, lean)
    leg, _ = s.upper_leg_scores()
    assert torch.all(leg < 0.98)
    s2, _ = _stub([v for v in lean], [v for v in lean]); s2._u_feat[..., 0] = 20.0
    assert torch.all(s2.upper_leg_scores()[0] > leg)                           # less lean scores higher (slope toward people)


def test_mirror_symmetry():
    s, m = _stub([0] * 10, [0] * 10)
    a = m[:10]; b = list(a); b[7], b[8], b[9] = 20.0, 30.0, 3.6
    s1, _ = _stub(a, b, lag=(2.2, -30.0))
    s2, _ = _stub(b, a, lag=(-30.0, 2.2))
    l1, l2 = s1.upper_leg_scores()[0], s2.upper_leg_scores()[0]
    assert torch.allclose(l1, l2.flip(-1), atol=1e-6) and float(l1[0, 0]) > float(l1[0, 1])


def test_low_speed_widens_tolerance():
    s, m = _stub([0] * 10, [0] * 10)
    lean = m[:10]; lean[0] = 20.0
    a, _ = _stub(lean, lean, speed=1.0)
    b, _ = _stub(lean, lean, speed=0.6)
    assert torch.all(b.upper_leg_scores()[0] > a.upper_leg_scores()[0])


@pytest.mark.skipif(not os.path.isfile(TARGETS), reason="e09 target file not on this machine")
def test_target_file_layout():
    assert "head_pitch_mean" not in FEATS and len(TRUNK_FEATS) == 7
    d = np.load(TARGETS)
    assert tuple(str(x) for x in d["feat_names"]) == FEATS and len(TRUNK_FEATS) + len(ARM_FEATS) == len(FEATS)
    assert d["feat_mean"].shape == (2, len(FEATS)) and d["sh_shape"].shape == (2, 101)
    assert np.allclose(d["speed"], [1.0, 1.4]) and np.all(d["feat_sd"] > 0)
    m = dict(zip(FEATS, d["feat_mean"][0]))
    assert 0 < m["thorax_lean_mean"] < 10 and -15 < m["shoulder_flexion_mean"] < 5 and 5 < m["shoulder_abduction_mean"] < 20


def test_stride_accumulator(monkeypatch):
    """update_gait: each leg's features = mean / range of the channels over its last whole stride (landing to landing)."""
    from protomotions.envs.control.human_target_steering import HumanTargetSteering
    n, period = 1, 30
    s = HumanTargetUpperSteering.__new__(HumanTargetUpperSteering)
    s._leg_strides = torch.zeros(n, 2, dtype=torch.long)
    t = {"k": 0}

    def fake_parent(self):
        k = t["k"]
        land = torch.tensor([[k % period == 0, (k + period // 2) % period == 0]])
        self._leg_strides += land.long()

    def fake_now(self):
        ph = 2 * math.pi * t["k"] / period
        x = torch.zeros(n, 2, 9)
        x[..., 0] = 5 + 3 * math.sin(ph)              # thorax tilt: mean 5, range 6
        x[..., 4] = -10 + 2 * math.cos(ph)            # head pitch: mean -10, range 4
        x[:, 0, 6], x[:, 1, 6] = 40 + 10 * math.sin(ph), -5 + 10 * math.sin(ph)    # L arm raised
        x[..., 7] = torch.tensor([30.0, 10.0])
        x[..., 8] = 20 + 12 * math.sin(ph)            # elbow range 24
        x[..., [1, 2, 3, 5]] = 1 + math.sin(ph)
        return x

    monkeypatch.setattr(HumanTargetSteering, "update_gait", fake_parent)
    monkeypatch.setattr(HumanTargetUpperSteering, "_upper_now", fake_now)
    C = 9
    s._u_sum, s._u_max, s._u_min, s._u_cnt = torch.zeros(n, 2, C), torch.full((n, 2, C), -1e6), torch.full((n, 2, C), 1e6), torch.zeros(n, 2)
    s._u_feat, s._u_now, s._u_ok = torch.zeros(n, 2, 10), torch.zeros(n, 2, C), torch.zeros(n, 2, dtype=torch.bool)
    for k in range(4 * period + 1):
        t["k"] = k
        s.update_gait()
    assert bool(s._u_ok.all())
    f = s._u_feat[0]
    assert torch.allclose(f[:, 0], torch.tensor([5.0, 5.0]), atol=0.05)
    assert torch.allclose(f[:, 1].exp(), torch.tensor([6.0, 6.0]), atol=0.1)
    assert torch.allclose(f[:, 5].exp(), torch.tensor([4.0, 4.0]), atol=0.1)                   # head pitch range (no mean feature)
    assert torch.allclose(f[:, 7], torch.tensor([40.0, -5.0]), atol=0.05) and torch.allclose(f[:, 8], torch.tensor([30.0, 10.0]), atol=1e-4)
    assert torch.allclose(f[:, 9].exp(), torch.tensor([24.0, 24.0]), atol=0.2)
