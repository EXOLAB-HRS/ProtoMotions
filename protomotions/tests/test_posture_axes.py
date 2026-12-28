"""CPU tests of the posture axes and knee stiffness terms (envs/control/human_target_posture.py, 2026-12-29, human-plant-v2 output/261229/e02_teacher_v54_gv2t_posture_knee)."""
import glob
import hashlib
import json
import math
from pathlib import Path
import types

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

import protomotions
from protomotions.envs.control import human_target_posture as hp
from protomotions.envs.control.human_target_headarm import HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteering as Upper
from protomotions.envs.control.human_target_upper import upper_score
from protomotions.envs.control.vic_steering import vic4_passive_diag
from protomotions.tests import test_v54_focus3 as f3
from protomotions.tests import test_v54_kneefix as kf
from protomotions.tests.test_v54_sagittal import HT, _gv2, have_gv2

NAME = "HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperStiff"
Stiff, Posture, PostureCfg = getattr(hp, NAME + "VicSteering"), getattr(hp, NAME + "PostureVicSteering"), getattr(hp, NAME + "PostureVicSteeringConfig")
FILE = "robot_configs/human_model/human_model_v5_4/posture_axes_targets.json"
RAW = (Path(protomotions.__file__).resolve().parent / FILE).read_bytes(); D = json.loads(RAW)
M, SD = (torch.tensor(x, dtype=torch.float64) for x in (D["mean"], [math.hypot(a, b) for a, b in zip(D["sd_between"], D["sd_within"])]))
KAR5 = "/home/ghlee/human-plant-v2/output/261228/e01_teacher_v54_gv2t_final/data/kaR5_avg"
AX = {a: i for i, a in enumerate(hp.PA_AXES)}
B = {b: i for i, b in enumerate(hp.PA_BODIES)}
rot = lambda axis, deg: Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float) / np.linalg.norm(axis))


def _pose(neck=None, inward=(0, 0), twist=(0, 0), bend=(0, 0), world=None, elbow=40.0):
    """positions and rotations of PA_BODIES for hanging arms with the elbow bent; the angles are for the L, R side, + = inward / palm inward / bent."""
    p, q = np.zeros((8, 3)), [Rotation.identity()] * 8
    q[B["Neck"]] = neck or Rotation.identity()
    for s, (sd, y) in enumerate((("L", 0.2), ("R", -0.2))):
        m = -1 if sd == "L" else 1                                                # inward of the left arm = towards -y = a turn about +z (up) by a negative angle
        up = rot([0, 0, 1], m * inward[s])
        fore = up * rot([0, 1, 0], -elbow)                                        # forearm body: hanging along -z, bent forward
        p[B[f"{sd}_Shoulder"]] = [0, y, 1.4]; p[B[f"{sd}_Elbow"]] = [0, y, 1.1]
        p[B[f"{sd}_Wrist"]] = p[B[f"{sd}_Elbow"]] + fore.apply([0, 0, -0.25])
        q[B[f"{sd}_Shoulder"]], q[B[f"{sd}_Elbow"]] = up, fore
        q[B[f"{sd}_Wrist"]] = fore * rot([0, 0, -1], -m * twist[s]) * rot([1, 0, 0], bend[s])          # palm inward: + about the distal axis on the left, - on the right
    if world is not None: p, q = world.apply(p) + [3.0, -2.0, 0.5], [world * x for x in q]
    return torch.tensor(p), torch.tensor(np.stack([x.as_quat() for x in q]))


def _deg(*a, **k): return hp.posture_axes_deg(*_pose(*a, **k)).numpy()


def test_known_poses():
    turned = Rotation.from_euler("zyx", [130, 10, -7], degrees=True)              # the axes do not depend on where the body stands or looks
    for w in (None, turned):
        assert np.abs(_deg(world=w)).max() < 1e-4
        x = _deg(neck=rot([0, 1, 0], 30), world=w); assert np.allclose(x[:, AX["neck_forward"]], 30, atol=1e-4) and np.abs(np.delete(x, 0, 1)).max() < 1e-4
        x = _deg(neck=rot([1, 0, 0], -16), world=w); assert np.allclose(x[:, AX["neck_side"]], 16, atol=1e-4)             # + = to the left (chest y)
        x = _deg(inward=(60, 21), twist=(35, -50), bend=(12, 40), world=w)
        assert np.allclose(x[:, 2:], [[60, 35, 12], [21, -50, 40]], atol=1e-4)
    a, b = _deg(inward=(33, 10), twist=(170, 20), bend=(15, 5)), _deg(inward=(10, 33), twist=(20, 170), bend=(5, 15))      # mirrored arms, mirrored values
    assert np.allclose(a[0], b[1], atol=1e-4) and np.allclose(a[1], b[0], atol=1e-4)
    p, q = _pose(inward=(5, 5), twist=(40, 40)); q2 = q.clone(); q2[B["L_Wrist"]] *= -1; q2[B["R_Elbow"]] *= -1                      # q and -q are the same rotation
    assert torch.allclose(hp.posture_axes_deg(p, q), hp.posture_axes_deg(p, q2), atol=1e-6)


def test_wrap_around_and_one_sided_bend():
    z = lambda **k: hp.posture_axes_z(hp.posture_axes_deg(*_pose(**k)), M, SD)
    t = float(M[AX["hand_twist"]])
    for off in (150, 175, 179, 181, 185, 210):                                    # the distance to people is continuous through +-180 deg from them
        got = z(twist=(t + off, t + off))[..., AX["hand_twist"]] * SD[AX["hand_twist"]]
        assert torch.allclose(got.abs(), torch.full((2,), float(min(off, 360 - off)), dtype=torch.float64), atol=1e-3)
    b = AX["hand_bend"]
    assert (z(bend=(0, 5))[:, b] == 0).all() and z(bend=(30, 0))[0, b] > 3                    # less bend than people is no fault
    s = upper_score(torch.zeros(5)); assert (s == 1).all()


def _numpy_axes(fr, p):
    """The definitions of the measurement that found the fault (upper5.py, 2026-12-28), written with numpy / scipy; the right hand's twist is mirrored here."""
    nz, TR, out = (lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)), (lambda a: np.swapaxes(a, -1, -2)), []
    n = TR(fr["Chest"]) @ fr["Neck"] @ np.array([0, 0, 1.0])
    neck = [np.degrees(np.arctan2(n[..., 0], n[..., 2])), np.degrees(np.arcsin(np.clip(n[..., 1], -1, 1)))]
    for sd, sg in (("L", -1.0), ("R", 1.0)):
        loc = lambda a, b: nz(np.einsum("...ji,...j->...i", fr["Chest"], p[b] - p[a]))
        u, f = loc(f"{sd}_Shoulder", f"{sd}_Elbow"), loc(f"{sd}_Elbow", f"{sd}_Wrist"); per = lambda a: nz(a - (a * u).sum(-1, keepdims=True) * u)
        a, b = per(np.broadcast_to([1.0, 0, 0], u.shape)), per(f); inward = np.array([0, sg, 0])
        arm = np.sign((b * inward).sum(-1) - (a * inward).sum(-1)) * np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
        r = TR(fr[f"{sd}_Elbow"]) @ fr[f"{sd}_Wrist"]; q = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(r.shape[:-2] + (4,))
        s = (q[..., :3] * np.einsum("...ji,...j->...i", fr[f"{sd}_Elbow"], nz(p[f"{sd}_Wrist"] - p[f"{sd}_Elbow"]))).sum(-1)
        out.append(np.stack([*neck, arm, -sg * np.degrees(2 * np.arctan2(s, q[..., 3])), np.degrees(2 * np.arccos(np.clip(np.hypot(s, q[..., 3]), 0, 1)))], -1))
    return np.stack(out, -2)


@pytest.mark.skipif(not (have_gv2 and glob.glob(KAR5 + "/chunk_*.pt")), reason="rollout not on this machine")
def test_equal_to_the_measurement_on_a_rollout():
    *_, RIO = _gv2()
    from gait_val import upper as UP
    ro = RIO.load_rollout(KAR5); fr, p = UP.Tree(ro.body).frames(np.asarray(ro.root_rot, float)[240::3], np.asarray(ro.dof_pos, float)[240::3], list(ro.dof_names))
    x = hp.posture_axes_deg(torch.tensor(np.stack([p[b] for b in hp.PA_BODIES], 2)), torch.stack([f3._quat(fr[b]) for b in hp.PA_BODIES], 2).double()).numpy()
    d = np.abs(np.asarray(hp.wrap_deg(torch.tensor(x - _numpy_axes(fr, p))))).reshape(-1, 5).max(0); print("  largest difference, deg:", dict(zip(hp.PA_AXES, d.round(5))), "| mean L, R", x.mean((0, 1)).round(1).tolist())
    assert d.max() < 0.1
    x32 = hp.posture_axes_deg(torch.tensor(np.stack([p[b] for b in hp.PA_BODIES], 2)).float(), torch.stack([f3._quat(fr[b]) for b in hp.PA_BODIES], 2).float())     # the simulator's precision
    assert np.abs(hp.wrap_deg(x32.double() - torch.tensor(x)).numpy()).max() < 0.1


def test_target_file():
    assert D["axes"] == list(hp.PA_AXES) and D["mean"][1] == 0 and D["n_clips"] > 100 and len(D["source"]["sha256"]) == 64
    lo, hi = D["below_split"], D["above_split"]; k = np.abs(np.subtract(lo["mean"], hi["mean"])) / D["sd_between"]
    assert (k < 0.5).all() and all(np.sign(a) == np.sign(b) for a, b in zip(D["left_mean"][2:], D["right_mean"][2:]))              # one value for all speeds; same sign on both sides


# ---------------------------------------------------------------- the terms in the steering class
def _stub(monkeypatch, pos, quat, v):
    monkeypatch.setattr(Stiff, "compute_scores", lambda self: {"knee_stiffness": 1}, raising=False)
    monkeypatch.setattr(Stiff, "step", lambda self: None); monkeypatch.setattr(Stiff, "epoch_log", lambda self, e: None)
    n = len(v); s = Posture.__new__(Posture); s.config = PostureCfg(posture_axes_file=FILE, posture_axes_sha256=hashlib.sha256(RAW).hexdigest())
    st = types.SimpleNamespace(rigid_body_pos=pos.float().expand(n, -1, -1), rigid_body_rot=quat.float().expand(n, -1, -1))
    s.env = types.SimpleNamespace(simulator=types.SimpleNamespace(get_robot_state=lambda: st), robot_config=types.SimpleNamespace(kinematic_info=types.SimpleNamespace(body_names=list(hp.PA_BODIES))),
                                  progress_buf=torch.full((n,), 900), dt=1 / 30)
    s._tar_speed = torch.tensor(v); s._walk = s._tar_speed >= s.config.cadence_min_speed; s._startup = torch.zeros(n, dtype=torch.bool); s._match = torch.ones(n); s._no_steps = torch.zeros(n, dtype=torch.bool)
    s._valid = s._walk[:, None].expand(-1, 2).clone(); s._log_cache = {}; s._load_posture_axes(torch.device("cpu")); return s


def test_posture_term_scores_gate_and_log(monkeypatch, capsys):
    p, q = _pose(neck=rot([0, 1, 0], 31), inward=(61, 21), twist=(float(M[3]),) * 2, bend=(5, 5))
    s = _stub(monkeypatch, p, q, [1.0, 0.0]); r = s.compute_scores()["posture_axes"]
    U = lambda z: 0.5 / (1 + z ** 2 / 2) + 0.5 * max(0, 1 - abs(z) / 16); sd = SD.tolist()
    neck = (U((31 - D["mean"][0]) / sd[0]), 1.0); arm = [U((x - D["mean"][2]) / sd[2]) for x in (61, 21)]
    assert abs(float(r[0]) - np.mean([np.mean([*neck, a, 1, 1]) for a in arm])) < 1e-4                      # walking: both legs, five axes each
    assert abs(float(r[1]) - np.mean(neck)) < 1e-4                                            # standing: the neck only
    s.step(); s.epoch_log(3); c = s._log_cache; txt = capsys.readouterr().out
    assert abs(float(c["v50/posture_deg_arm_inward_L"]) - 61) < 0.01 and abs(float(c["v50/posture_deg_arm_inward_R"]) - 21) < 0.01 and abs(float(c["v50/posture_deg_neck_forward"]) - 31) < 0.01
    assert {f"v50/posture_absz_{a}" for a in hp.PA_AXES} <= set(c) and "[v50_postureaxes] epoch 3" in txt and "arm_inward 61/21 deg" in txt
    s.epoch_log(4); assert "no steady walking samples" in capsys.readouterr().out
    s.config.posture_axes_sha256 = "0" * 64
    with pytest.raises(RuntimeError): s._load_posture_axes(torch.device("cpu"))


def test_knee_score_shape():
    lo, up = torch.full((6,), 15.0), torch.full((6,), 75.0); k = torch.tensor([15.0, 40.0, 75.0, 90.0, 107.0, 150.0]); s, d = hp.knee_stiffness_score(k, lo, up)
    assert (s[:3] == 1).all() and (d[:3] == 0).all() and (s[2:].diff() < 0).all() and abs(float(d[5]) - math.log(2)) < 1e-6
    assert abs(float(s[4]) - (0.5 * math.exp(-(math.log(107 / 75) / 0.35) ** 2) + 0.5 * (1 - math.log(107 / 75) / 2))) < 1e-6
    s, d = hp.knee_stiffness_score(torch.tensor([7.5, 1.0]), lo[:2], up[:2]); assert abs(float(d[0]) - math.log(2)) < 1e-6 and s[1] < s[0] < 1


def _law(n, v=1.0, **kw):
    """The real v4 law with kaR5's options and the real passive tissue of v5.4, as an object of the new class."""
    s, sim = kf._law(n, **{**kf.ON, "v4_imp_see_series": True, **kw}); s.__class__ = Stiff
    for k, x in dict(knee_stiffness_passive_margin=1.25, cadence_min_speed=0.2).items(): setattr(s.config, k, x)
    s._tar_speed = torch.full((n,), float(v)); d = np.load(HT)
    s._load_knee_curve(d, torch.device("cpu")); s._init_knee_stiffness(); return s, sim, d


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
@pytest.mark.parametrize("v", [0.8, 1.0, 1.4])
def test_people_score_one_and_a_straight_knee_does_not(v):
    s, sim, d = _law(101, v); names = list(kf._model_v54()[1].kinematic_info.dof_names); p = torch.arange(101)[:, None].expand(-1, 2)
    people = np.interp(v, d["speed"], np.arange(len(d["speed"]))); lo = int(people); a = people - lo; ang = (1 - a) * d["angle_mean"][lo] + a * d["angle_mean"][min(lo + 1, len(d["speed"]) - 1)]

    def run(add):
        s._fresh[:] = True; s._ks_dof = None
        for side in "LR":
            for j in range(3): sim.q[:, names.index(str(d[f"angle_hinge_{side}"][j]))] = torch.tensor(np.radians((ang[:, j] + (add if j == 1 else 0)) * d[f"angle_sign_{side}"][j]), dtype=torch.float32)
        sim.load = torch.minimum(p / 12.0, (62.0 - p) / 12.0).clamp(0, 1); kf._step(s, sim)          # loaded over the first and unloaded over the last 12 % of stance
        return hp.knee_stiffness_score(s._ks_k, s._ks_lo, s.knee_stiffness_limit(p))[0]
    a, b = run(0.0), run(-5.0); print(f"  {v} m/s: people's own knee: score mean {a.mean():.3f}, smallest {a.min():.3f}; 5 deg straighter: mean {b.mean():.3f}, smallest {b.min():.3f}; at 0-5 / 30-45 / 95-100 % {b[:6].mean():.2f} {b[30:46].mean():.2f} {b[95:].mean():.2f}")
    assert a.mean() > 0.97 and a.min() > 0.7 and b[:4].mean() < a[:4].mean() - 0.1 and b[30:46].mean() < 0.75


@pytest.mark.skipif(not (f3.have and glob.glob(KAR5 + "/vic_gainlog.npz")), reason="rollout not on this machine")
def test_stiffness_and_range_equal_the_gain_log(monkeypatch):
    monkeypatch.setattr(kf, "ROLLOUT", KAR5); d = {k: x[:240] for k, x in kf._load().items()}; z = np.load(KAR5 + "/vic_gainlog.npz"); J = list(z["joints"]); c = [J.index(f"{s}_Knee_y") for s in "LR"]
    got = []; T, n = d["q"].shape[:2]; s, sim, _ = _law(n)
    load = (d["grf"][:, :, [0, 2]] + d["grf"][:, :, [1, 3]]).clamp(min=0) / s._bw; load = torch.cat([load[:1], load[:-1]])
    for t in range(T):
        sim.q, sim.qd, sim.load, sim.root_v = d["q"][t], d["qd"][t], load[t], d["root_v"][t]; s._tar_speed = d["speed"][t]; kf._step(s, sim, d["extra"][t].clone())
        got.append(torch.stack([s._ks_k, s._ks_lo, s._ks_hi]).clone())
    got = torch.stack(got)[60:].numpy()                                                        # [T, 3, n, 2]
    for i, k in enumerate(("kp", "k_lo", "k_hi")):
        e = np.abs(np.log(got[:, i] / z[k][60:T][..., c].astype(np.float32))); print(f"  {k}: |ln here - ln gain log| median {np.median(e):.1e}, 95 % {np.percentile(e, 95):.1e}")
        assert np.median(e) < 2e-3 and np.percentile(e, 95) < 0.02, k
    true = vic4_passive_diag(s._v4_model, sim.q, s._idx[s._ks_col])[0]; assert (s._ks_k >= true - 1e-4).all()          # the true tissue is in, not the one the law subtracts


def test_the_law_itself_is_unchanged():
    out = []
    for cls in (False, True):
        s, sim = kf._law(16, **kf.ON)
        if cls: s, sim, _ = _law(16, v4_imp_see_series=False)
        g = torch.Generator().manual_seed(4); r = []
        for _ in range(6):
            sim.q = (0.25 * torch.randn(16, sim.q.shape[1], generator=g)).clamp(min=math.radians(-10)); sim.load = 1.2 * torch.rand(16, 2, generator=g); r += kf._step(s, sim, torch.randn(16, 2 * kf.J, generator=g))
        out.append(torch.stack(r))
    assert torch.equal(*out)


@pytest.mark.skipif(not f3.have, reason="target files not on this machine")
def test_knee_term_gate_and_log(monkeypatch, capsys):
    monkeypatch.setattr(Upper, "compute_scores", lambda self: {"knee_curve": 1}, raising=False); monkeypatch.setattr(Upper, "step", lambda self: None); monkeypatch.setattr(Upper, "epoch_log", lambda self, e: None)
    s, sim, _ = _law(3); n = 3; s.env.progress_buf[:] = 900; s._log_cache = {}; s._tar_speed = torch.tensor([1.0, 0.0, 1.0]); s._walk = s._tar_speed > 0.2; s._startup = torch.zeros(n, dtype=torch.bool)
    s._match, s._no_steps, s._valid = torch.ones(n), torch.zeros(n, dtype=torch.bool), torch.tensor([[True, True], [False, False], [True, False]]); monkeypatch.setattr(Stiff, "knee_curve_index", lambda self: (None, torch.tensor([[35, 2], [0, 0], [97, 0]])))
    assert s.compute_scores()["knee_stiffness"].tolist() == [1.0, 1.0, 0.5]                      # no gains yet: 1; standing 1; an invalid leg 0
    sim.q[:, s._idx[s._ks_col]] = 0.0; kf._step(s, sim); r = s.compute_scores()["knee_stiffness"]; x = hp.knee_stiffness_score(s._ks_k, s._ks_lo, s.knee_stiffness_limit(torch.tensor([[35, 2], [0, 0], [97, 0]])))[0]
    assert abs(float(r[0] - x[0].mean())) < 1e-6 and r[1] == 1 and abs(float(r[2] - x[2, 0] / 2)) < 1e-6
    s.step(); s.epoch_log(2); c = s._log_cache; assert abs(float(c["v50/kneestiff_k_30_45"]) - float(s._ks_k[0, 0])) < 1e-3 and abs(float(c["v50/kneestiff_k_0_5"]) - float(s._ks_k[0, 1])) < 1e-3 and "[v50_kneestiff] epoch 2" in capsys.readouterr().out
