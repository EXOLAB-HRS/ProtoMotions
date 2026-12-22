"""CPU tests of the focus3 terms (human_target_focus3.py) and of amp_parameters.advantage_stream_balance (2026-12-22, human-plant-v2
output/261223/e01_teacher_v54_gv2t_focus3).

1. pieces against the validator's functions on random curves (quasi_stiffness, phase_lag_pct, the feature registry);
2. recorded rollout (parent run f2noarm epoch 850, 64 envs x 25 s): the REAL update_gait of Focus3 + Upper + Sagittal runs step by step
   on the recorded signals (body rotations from the validator's forward kinematics) and every scored stride is compared with
   gait_val.sim_metrics' stride features; the thorax obliquity and abduction now, on L and R strides, with the validator's curves;
3. scores = independent recomputation (numpy); perfect walker scores 1; mirrored thorax obliquity does not;
4. names, MRO, log;
5. advantage balance: off = same advantages as the base commit; on = shares by the weights.
"""
import importlib.util
import inspect
import os
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

from protomotions.agents.amp.agent import AMP
from protomotions.agents.amp.config import AMPParametersConfig
from protomotions.agents.ppo.agent import PPO
from protomotions.envs.control import (cadence_gait_prior, cadence_steering, gait_symmetry, human_target_focus, human_target_focus3,
                                       human_target_sagittal, human_target_steering, human_target_sym, human_target_upper, human_target_vic,
                                       human_target_vicgap, human_target_wsref, human_target_wsref_r2, vic_steering)
from protomotions.envs.control.human_target_focus3 import (F3_CH, F3_FEATS, F3_KIND, F3_Z_CAP, FOCUS3, FOCUS3_IDX, HumanTargetFocus3Steering,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering,
                                                           HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig, focus3_features,
                                                           phase_lag_pct_torch, quasi_stiffness_torch)
from protomotions.envs.control.human_target_sagittal import SAG_FEATS, HumanTargetSagittalSteering
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering
from protomotions.envs.control.human_target_upper import HumanTargetUpperSteering
from protomotions.tests.test_v54_sagittal import BODY_MASS, GV2, HT, SAG, UPPER, _assigned, _gv2, have_gv2, sha

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE_COMMIT = "196f92d"
F3 = "/home/ghlee/human-plant-v2/output/261223/e01_teacher_v54_gv2t_focus3/data/focus3_targets_design_r1.npz"
ROLLOUTS = "/home/ghlee/human-plant-v2/output/261220/e11_teacher_auto_eval/data/rollouts"
have = all(os.path.isfile(f) for f in (F3, SAG, UPPER, HT))


# ---------------------------------------------------------------------------------------------------- 1. pieces
@pytest.mark.skipif(not have_gv2, reason="gait_val_v2 not on this machine")
def test_pieces_match_validator():
    F, *_ = _gv2()
    from gait_val import upper as UP
    rng = np.random.default_rng(1)
    x = np.linspace(0, 2 * np.pi, 101)
    wave = lambda a, s: a * np.sin(x + rng.uniform(0, 6)) + a / 3 * np.sin(2 * x + rng.uniform(0, 6)) + rng.normal(0, s, 101)
    undefined = 0
    for _ in range(300):
        kin = np.stack([wave(25, 1.0) for _ in range(3)]); mom = np.stack([wave(0.5, 0.05) for _ in range(3)])
        up = np.stack([wave(5, 0.1) for _ in F3_CH]); contra = wave(20, 0.5)
        cv = dict(hip=kin[0], knee=kin[1], ankle=kin[2], mom_hip=mom[0], mom_knee=mom[1], mom_ankle=mom[2], thorax_rotation=up[0],
                  shoulder_abduction=up[2], elbow_flexion=up[3], shoulder_flexion=up[4], contra_hip=contra)
        ref = F.stride_features(dict(side="L", T=1.1, kinetic=True, curves=cv, scalars=dict(stance_pct=60.0)))
        ref["shoulder_abduction_rom"] = np.ptp(up[2])
        got = focus3_features(*(torch.tensor(y) for y in (kin, mom, up, contra))).numpy()
        for j, k in enumerate(F3_FEATS):
            undefined += int(np.isnan(ref[k]))
            assert np.isnan(got[j]) == np.isnan(ref[k]), k
            assert np.isnan(ref[k]) or abs(got[j] - ref[k]) < 1e-7 * max(1, abs(ref[k])), (k, got[j], ref[k])
        i0, i1 = sorted(rng.integers(0, 101, 2))
        a, b = F.quasi_stiffness(kin[0], mom[0], i0, i1)[0], quasi_stiffness_torch(torch.tensor(kin[0]), torch.tensor(mom[0]), torch.tensor(i0), torch.tensor(i1)).item()
        assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-7 * max(1, abs(a))
        assert abs(UP.phase_lag_pct(up[4], contra) - phase_lag_pct_torch(torch.tensor(up[4]), torch.tensor(contra)).item()) < 1e-7
    assert undefined > 10                                                   # the short knee window occurs and is NaN on both sides
    late = lambda d: torch.tensor(np.cos(x - 2 * np.pi * d / 100))
    assert abs(phase_lag_pct_torch(late(7), late(0)).item() - 7) < 1e-6     # + = arm later


# ---------------------------------------------------------------------------------------------------- 2. recorded rollout
class _Online(HumanTargetFocus3Steering, HumanTargetUpperSteering, HumanTargetSagittalSteering):
    pass


def _quat(R):
    from scipy.spatial.transform import Rotation
    return torch.tensor(Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(*R.shape[:-2], 4), dtype=torch.float32)


def _validator(ro):
    """{(env, side, landing time in control steps): (stride features, low-passed curves, stride time in steps)}"""
    F, S, SM, _ = _gv2()
    seq, units = [], []
    mp = pytest.MonkeyPatch()
    so, ao = S.strides, F.aggregate
    mp.setattr(S, "strides", lambda *a, **k: seq.append(so(*a, **k)) or seq[-1])
    mp.setattr(F, "aggregate", lambda st: units.append(st) or ao(st))
    SM.evaluate_rollout(ro)
    mp.undo()
    ref = {}
    for e in range(ro.n_env):
        times = [("L", x) for x in seq[2 * e]] + [("R", x) for x in seq[2 * e + 1]]
        for (side, (a, b, _)), st in zip(times, units[e]):
            f = F.stride_features(st)
            f["shoulder_abduction_rom"] = float(np.ptp(st["curves"]["shoulder_abduction"]))
            ref[(e, side, a / ro.dt)] = (f, st["curves"], (b - a) / ro.dt)
    return ref


def _online(ro, monkeypatch, on_step=None):
    from gait_val import upper as UP
    T, n, names = ro.T, ro.n_env, list(ro.dof_names)
    R, _ = UP.Tree(ro.body).frames(ro.root_rot, ro.dof_pos, names)
    bodies = ["Pelvis", "Chest", "Head", "L_Shoulder", "R_Shoulder"]
    rot = torch.stack([_quat(R[b]) for b in bodies], 2)                                                     # [T, n, 5, 4]
    ht = np.load(HT)
    hinge = torch.tensor([[names.index(str(x)) for x in ht[f"angle_hinge_{s}"][:3]] for s in "LR"])
    sign = torch.tensor(np.stack([ht[f"angle_sign_{s}"][:3] for s in "LR"]), dtype=torch.float32)
    f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    q, tau, fz, fxy, root, cdir = f32(ro.dof_pos), f32(ro.torques["tau_solver"]), f32(ro.foot_fz), f32(ro.foot_fxy), f32(ro.root_pos), f32(ro.cmd_dir)
    speed = f32(ro.cmd_speed)

    class Sim:
        foot_force_w = None

        def get_robot_state(self):
            t1 = int(env.progress_buf[0]) + 1                                    # state at the end of the step = recorder sample t + 1
            return types.SimpleNamespace(rigid_body_pos=root[t1][:, None], rigid_body_rot=rot[t1], dof_pos=q[t1])

    ki = types.SimpleNamespace(body_names=bodies, dof_names=names)
    env = types.SimpleNamespace(dt=ro.dt, simulator=Sim(), progress_buf=torch.zeros(n, dtype=torch.long), robot_config=types.SimpleNamespace(kinematic_info=ki))

    def parent_init(self, config, env):
        self.config, self.env, self._log_cache = config, env, {}
        self._tar_speed = torch.ones(n)
        self._tar_dir = cdir[0].clone()
        self._stance, self._unloaded = torch.zeros(n, 2, dtype=torch.bool), torch.zeros(n, 2)
        self._leg_strides, self._leg_onset, self._leg_stride = torch.zeros(n, 2, dtype=torch.long), torch.zeros(n, 2), torch.ones(n, 2)

    def parent_update(self):                                                     # HumanTargetSteering's landing rule and signals
        t = int(self.env.progress_buf[0])
        self._tar_dir, self._tar_speed = cdir[t], speed[t]
        f = fz[t]
        down = torch.where(self._stance, f > 20.0, f > 40.0)
        landed = down & ~self._stance & (self._unloaded * self.env.dt >= 0.1 - 1e-6)
        self._unloaded[:] = torch.where(down, torch.zeros_like(self._unloaded), self._unloaded + 1)
        self._stance[:] = down
        self._leg_stride = torch.where(landed, t - self._leg_onset, self._leg_stride)
        self._leg_onset = torch.where(landed, torch.full_like(self._leg_onset, float(t)), self._leg_onset)
        self._leg_strides += landed.long()
        self._landed_now = landed
        sig = torch.zeros(n, 2, 15)
        sig[..., 0:3] = torch.rad2deg(q[t + 1])[:, hinge] * sign
        sig[..., 7:10] = tau[t][:, hinge] * sign / BODY_MASS
        self._sig = sig
        self.env.simulator.foot_force_w = torch.cat([fxy[t], fz[t][..., None]], -1)

    monkeypatch.setattr(HumanTargetSymSteering, "__init__", parent_init)
    monkeypatch.setattr(HumanTargetSymSteering, "update_gait", parent_update, raising=False)
    cfg = HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig(
        focus3_targets_file=F3, focus3_targets_sha256=sha(F3), sagittal_targets_file=SAG, sagittal_targets_sha256=sha(SAG),
        upper_targets_file=UPPER, upper_targets_sha256=sha(UPPER), body_mass=BODY_MASS)
    s = _Online(cfg, env)
    got = []
    for t in range(T - 1):
        env.progress_buf[:] = t
        tc0, had = s._sg_tc.clone(), s._leg_strides.clone()
        s.update_gait()
        for e, l in zip(*torch.nonzero(s._landed_now & (had >= 1), as_tuple=True)):
            got.append((int(e), "LR"[int(l)], float(tc0[e, l]), s._f3_feat[e, l].numpy().copy()))
        if on_step is not None:
            on_step(s, t)
    return got


@pytest.mark.skipif(not (have_gv2 and have), reason="data not on this machine")
@pytest.mark.parametrize("tag", ["f2noarm_e850_ss_s7_v10", "f2noarm_e850_ss_s7_v14"])
def test_recorded_rollout_matches_validator(tag, monkeypatch):
    if not os.path.isdir(f"{ROLLOUTS}/{tag}"):
        pytest.skip("rollout not on this machine")
    *_, RIO = _gv2()
    ro = RIO.load_rollout(f"{ROLLOUTS}/{tag}")
    ref = _validator(ro)
    by_leg = {}
    for (e, side, a), v in ref.items():
        by_leg.setdefault((e, side), []).append((a, v))
    find = lambda e, side, tc: next((v for a, v in by_leg.get((e, side), ()) if abs(a - tc) < 0.05), None)
    now = {(c, side, al): [] for c in ("shoulder_abduction", "thorax_obliquity") for side in "LR" for al in ("used", "upper_shape")}

    def on_step(s, t):                                                          # curves now against the validator's curve of the same stride
        if t < 330 or t % 7:
            return
        stride = s._leg_stride.clamp_min(1.0)
        s._pct = (t - s._leg_onset) / stride
        pk = s._focus3_pct_index()
        pk_u = ((s._pct + 0.5 / stride).clamp(0, 1) * 100).round().long()
        x = s._f3_ring[:, s._sg_head]
        for e in range(0, ro.n_env, 4):
            for l, side in enumerate("LR"):
                r = find(e, side, float(s._sg_tc[e, l]))
                if r is None:
                    continue
                for c, name, col in ((0, "shoulder_abduction", F3_CH.index("shoulder_abduction")), (1, "thorax_obliquity", F3_CH.index("thorax_obliquity_ipsi"))):
                    y = r[1][name]
                    v = float(x[e, l, col] - s._f3_mean[e, l, c])
                    for al, p in (("used", pk), ("upper_shape", pk_u)):
                        now[(name, side, al)].append((v, y[int(p[e, l])] - y[:100].mean()))

    got = _online(ro, monkeypatch, on_step)
    diffs, vals, nan_mismatch, matched = {(k, s): [] for k in F3_FEATS for s in "LR"}, {k: [] for k in F3_FEATS}, 0, 0
    for e, side, tc, f in got:
        r = find(e, side, tc)
        if r is None:
            continue
        matched += 1
        for j, k in enumerate(F3_FEATS):
            v = float(np.exp(f[j])) if F3_KIND[j] == "log" else float(f[j])
            if np.isnan(v) != np.isnan(r[0][k]):
                nan_mismatch += 1
            elif np.isfinite(v):
                d = v - r[0][k]
                diffs[(k, side)].append((d + 50) % 100 - 50 if k == "arm_contra_hip_lag" else d); vals[k].append(r[0][k])
    print(f"\n{tag}: validator strides {len(ref)}, matched {matched}, defined / undefined mismatches {nan_mismatch}")
    tol = dict(thorax_rotation_rom=0.3, elbow_flexion_mean=0.3, arm_contra_hip_lag=0.1, hip_qs_extension=0.02, knee_qs_weight_acceptance=0.05,
               knee_swing_peak=0.05, shoulder_abduction_rom=0.1)
    for k in F3_FEATS:
        for side in "LR":
            v = np.abs(np.array(diffs[(k, side)]))
            print(f"  {k:26s} {side} n {len(v):4d}  |diff| median {np.median(v):.3g}  p95 {np.percentile(v, 95):.3g}  max {v.max():.3g}   (validator mean {np.mean(vals[k]):.3f})")
            assert np.percentile(v, 95) <= tol[k], (k, side)
    for (name, side, al), p in now.items():
        p = np.array(p); d = np.abs(p[:, 0] - p[:, 1]); r = np.corrcoef(p.T)[0, 1]
        print(f"  now {name:19s} {side} index {al:11s} n {len(p)}  r {r:+.3f}  |diff| median {np.median(d):.3g}  p95 {np.percentile(d, 95):.3g} deg  (curve SD {p[:, 1].std():.2f} deg)")
        if al == "used":
            assert r > 0.95, (name, side, r)                                       # a wrong side sign would give r = -1
    assert matched >= 0.95 * len(ref) and nan_mismatch <= 0.01 * matched


# ---------------------------------------------------------------------------------------------------- 3. scores
class _Parent(HumanTargetUpperSteering, HumanTargetSagittalSteering):
    def compute_scores(self):
        return {}


class _Scores(HumanTargetFocus3Steering, _Parent):
    pass


def _stub(n, rng, speed):
    s = _Scores.__new__(_Scores)
    s.config = HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig()
    s._tar_speed = torch.tensor(speed, dtype=torch.float32)
    ratio = torch.tensor(rng.uniform(0.8, 1.2, n), dtype=torch.float32)
    s.target_ratio = lambda: ratio
    d = np.load(F3)
    s._f3_T = {k: torch.tensor(d[k]) for k in ("speed", "feat_mean", "feat_sd", "shape_mean", "shape_sd")}
    s._f3_is_upper = torch.tensor([str(g) == "upper" for g in d["feat_group"]])
    s._f3_is_log = torch.tensor([str(g) == "log" for g in d["feat_kind"]])
    s._f3_feat = torch.tensor(rng.normal(0, 1, (n, 2, len(F3_FEATS))) * d["feat_sd"][1] * 3 + d["feat_mean"][1], dtype=torch.float32)
    s._f3_feat[0, 0, F3_FEATS.index("knee_qs_weight_acceptance")] = float("nan")
    s._f3_mean = torch.tensor(rng.normal(0, 5, (n, 2, 2)), dtype=torch.float32)
    s._f3_ring = torch.tensor(rng.normal(0, 6, (n, 4, 2, len(F3_CH))), dtype=torch.float32)
    s._sg_head = 2
    s._sg_z = torch.tensor(rng.normal(0, 4, (n, 2, len(SAG_FEATS))), dtype=torch.float32)
    s._leg_stride = torch.tensor(rng.integers(28, 40, (n, 2)), dtype=torch.float32)
    s._leg_onset = torch.full((n, 2), 100.0)
    s._sg_tc = s._leg_onset - torch.tensor(rng.random((n, 2)), dtype=torch.float32)
    s._pct = torch.tensor(rng.integers(0, 40, (n, 2)), dtype=torch.float32) / s._leg_stride
    for k in ("_sg_ok", "_f3_ok", "_valid"):
        setattr(s, k, torch.tensor(rng.random((n, 2)) > 0.2))
    s._walk = s._tar_speed >= s.config.cadence_min_speed
    s._startup = torch.tensor(rng.random(n) > 0.7) & s._walk
    s._match = torch.tensor(rng.uniform(0.5, 1.0, n), dtype=torch.float32)
    s._no_steps = torch.tensor(rng.random(n) > 0.9)
    return s, d


@pytest.mark.skipif(not have, reason="target files not on this machine")
def test_scores_equal_recomputation():
    rng = np.random.default_rng(5)
    n = 64
    v = rng.uniform(0.3, 1.6, n)
    s, d = _stub(n, rng, v)
    out = s.compute_scores()
    low = np.float32(human_target_steering.LOW_SPEED_TOL)
    wide = 1 + s.config.ratio_tolerance_gain * np.abs(s.target_ratio().numpy() - 1)
    score = lambda z: 0.5 / (1 + z ** 2 / 2) + 0.5 * np.clip(1 - np.abs(z) / 8, 0, 1)
    cap = lambda z: np.clip(np.where(np.isnan(z), 30.0, z), -30, 30)
    I = lambda tab, x: np.interp(x, d["speed"], tab)
    want = {k: np.zeros((n, 2)) for k in FOCUS3}
    for e in range(n):
        k_up, k_sg = wide[e] * (low if v[e] < 0.85 else 1), wide[e] * (low if v[e] < 0.65 else 1)
        for l in (0, 1):
            zs = [cap((float(s._f3_feat[e, l, j]) - I(d["feat_mean"][:, j], v[e])) / (I(d["feat_sd"][:, j], v[e]) * (k_up if g == "upper" else k_sg)))
                  for j, g in enumerate(d["feat_group"])]
            T, on, tc = float(s._leg_stride[e, l]), float(s._leg_onset[e, l]), float(s._sg_tc[e, l])
            t = on + float(s._pct[e, l]) * T                                             # control step now; its state = time t + 1
            p = int(np.round(np.clip((t + 1 - tc) / T, 0, 1) * 100 - 1e-9))
            zc = []
            for c, name in enumerate(("shoulder_abduction", "thorax_obliquity_ipsi")):
                x = float(s._f3_ring[e, 2, l, F3_CH.index(name)] - s._f3_mean[e, l, c])
                zc.append(cap((x - I(d["shape_mean"][:, c, p], v[e])) / (I(d["shape_sd"][:, c, p], v[e]) * k_up)))
            want["pushoff_focus"][e, l] = np.mean([score(cap(float(s._sg_z[e, l, SAG_FEATS.index(f)]))) for f in FOCUS3["pushoff_focus"][1]])
            want["upper3_focus"][e, l] = np.mean([score(zs[F3_FEATS.index(f)]) for f in FOCUS3["upper3_focus"][1]])
            want["impedance_focus"][e, l] = np.mean([score(zs[F3_FEATS.index(f)]) for f in FOCUS3["impedance_focus"][1]])
            want["frontal_shape"][e, l] = np.mean([score(zs[F3_FEATS.index("shoulder_abduction_rom")]), *map(score, zc)])
    for k, (src, _) in FOCUS3.items():
        ok = s._valid.numpy() & (s._sg_ok if src == "sagittal" else s._f3_ok).numpy()
        r = np.where(ok, want[k], s._startup.numpy()[:, None]).mean(-1) * s._match.numpy() * ~s._no_steps.numpy()
        assert np.allclose(out[k].numpy(), np.where(s._walk.numpy(), r, 1.0), atol=1e-4), k
        assert torch.isfinite(out[k]).all()
    assert float(s.focus3_z()[0][0, 0, F3_FEATS.index("knee_qs_weight_acceptance")]) == F3_Z_CAP     # undefined -> cap, score ~0


@pytest.mark.skipif(not have, reason="target files not on this machine")
def test_human_mean_scores_one_and_mirror_does_not():
    rng = np.random.default_rng(6)
    s, d = _stub(40, rng, np.full(40, 1.0))
    s.target_ratio = lambda: torch.ones(40)
    s._f3_feat[:] = torch.tensor(d["feat_mean"][1]); s._sg_z[:] = 0; s._f3_mean[:] = 3.0
    pk = s._focus3_pct_index()
    for c, name in enumerate(("shoulder_abduction", "thorax_obliquity_ipsi")):
        s._f3_ring[:, 2, :, F3_CH.index(name)] = 3.0 + torch.tensor(d["shape_mean"][1, c])[pk]
    legs, _ = s.focus3_scores()
    assert all(torch.allclose(x, torch.ones_like(x), atol=1e-4) for x in legs.values())
    i = F3_CH.index("thorax_obliquity_ipsi")
    s._f3_ring[:, 2, :, i] = 6.0 - s._f3_ring[:, 2, :, i]                              # wrong side sign
    assert float(s.focus3_scores()[0]["frontal_shape"].mean()) < 0.95


# ---------------------------------------------------------------------------------------------------- 4. names, MRO, log
def test_names_and_mro():
    assert FOCUS3_IDX["pushoff_focus"] == tuple(SAG_FEATS.index(f) for f in ("grf_ap_propulsion_peak", "ankle_power_A2", "knee_power_K4", "stance_pct"))
    new = _assigned(human_target_focus3)
    for m in [vic_steering, human_target_steering, human_target_sym, human_target_vic, gait_symmetry, cadence_gait_prior, cadence_steering,
              human_target_upper, human_target_vicgap, human_target_wsref, human_target_wsref_r2, human_target_sagittal, human_target_focus]:
        assert not (new & _assigned(m)) - {"_log_cache"}, m.__name__
    mro = [c.__name__ for c in HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering.__mro__]
    assert mro[1:3] == ["HumanTargetFocus3Steering", "HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering"]
    for meth in ("__init__", "reset", "update_gait", "compute_scores", "step", "epoch_log"):
        assert "super()." in inspect.getsource(HumanTargetFocus3Steering.__dict__[meth])
    c = HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteeringConfig()
    assert c._target_.endswith("human_target_focus3.HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering")
    assert (c.focus3_span, c.focus3_linear_mix, c.focus_span, c.focus_extra_terms) == (8.0, 0.5, 8.0, ())


@pytest.mark.skipif(not have, reason="target files not on this machine")
def test_log(monkeypatch, capsys):
    s, d = _stub(8, np.random.default_rng(3), np.full(8, 1.2))
    s._sg_ok[:] = True; s._f3_ok[:] = True
    s.env = types.SimpleNamespace(progress_buf=torch.full((8,), 300), dt=1 / 30)
    s.walk_stats_warmup_s, s._log_cache = 3.0, {}
    s._f3_acc = torch.zeros(1 + 4 + 13 + 4 * len(F3_FEATS), dtype=torch.float64)
    monkeypatch.setattr(_Parent, "step", lambda self: None, raising=False)
    monkeypatch.setattr(_Parent, "epoch_log", lambda self, epoch: None, raising=False)
    out = s.compute_scores()
    s.step(); s.step(); s.epoch_log(4)
    txt = capsys.readouterr().out
    assert "[v50_focus3] epoch 4" in txt
    L = {k: float(v) for k, v in s._log_cache.items()}
    z, zc = s.focus3_z()
    for k in FOCUS3:
        assert abs(L[f"v50/focus3_{k}"] - float(out[k].mean())) < 1e-5
    assert abs(L["v50/focus3_absz_thorax_obliquity_curve"] - float(zc[..., 1].abs().mean())) < 1e-4
    assert abs(L["v50/focus3_absz_knee_swing_peak"] - float(z[..., F3_FEATS.index("knee_swing_peak")].abs().mean())) < 1e-4
    j = F3_FEATS.index("knee_qs_weight_acceptance")
    assert abs(L["v50/focus3_knee_qs_weight_acceptance_L"] - float(s._f3_feat[1:, 0, j].mean())) < 1e-4 and abs(L["v50/focus3_knee_qs_weight_acceptance_defined"] - 15 / 16) < 1e-6
    assert abs(L["v50/focus3_shoulder_abduction_rom_R"] - float(s._f3_feat[:, 1, -1].mean().exp())) < 1e-3
    assert len(L) >= 20


# ---------------------------------------------------------------------------------------------------- 5. advantage balance
def _base_amp():
    src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:protomotions/agents/amp/agent.py"], text=True)
    spec = importlib.util.spec_from_loader("amp_agent_base", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, "amp_agent_base.py", "exec"), mod.__dict__)
    return mod.AMP


class _Buffer:
    def batch_update_data(self, k, v):
        setattr(self, k, v)


def _agent(cls, task_adv, disc_rewards, params, task_w=0.6):
    """AMP agent without __init__: gamma 0, zero values, so the disc advantage = the disc reward."""
    a = cls.__new__(cls)
    z = torch.zeros_like(task_adv)
    b = _Buffer()
    b.dones, b.amp_rewards, b.disc_value, b.next_disc_value = z, disc_rewards, z[..., None], z[..., None]
    b.rewards, b.value, b.next_value = task_adv, z[..., None], z[..., None]
    a.experience_buffer, a.gamma, a.tau, a._amp_gain_ema = b, 0.0, 0.95, None
    a.config = types.SimpleNamespace(normalize_rewards=False, task_reward_w=task_w, amp_parameters=params)
    a.fabric = types.SimpleNamespace(world_size=1)
    return a


def _streams(seed=0, shape=(32, 2048)):
    g = np.random.default_rng(seed)
    t = g.standard_t(2.5, shape)
    return torch.tensor(20 * t / t.std() + 3, dtype=torch.float32), torch.tensor(g.normal(0.1, 0.2, shape), dtype=torch.float32)


def test_balance_off_identical_to_base():
    assert AMPParametersConfig().advantage_stream_balance is False and AMPParametersConfig().advantage_balance_max_gain == 200.0
    t, d = _streams()
    new, old = (_agent(c, t, d, AMPParametersConfig(discriminator_reward_w=0.4)) for c in (AMP, _base_amp()))
    rn, ro = new.compute_advantages(), old.compute_advantages()
    assert torch.equal(rn["advantages"], ro["advantages"]) and torch.equal(rn["returns"], ro["returns"])
    assert torch.equal(new.experience_buffer.disc_returns, old.experience_buffer.disc_returns)
    assert new._stream_log == old._stream_log and new._amp_gain_ema is None


def test_balance_shares():
    t, d = _streams()
    p = AMPParametersConfig(discriminator_reward_w=0.4, advantage_stream_balance=True)
    a = _agent(AMP, t, d, p)
    r = a.compute_advantages()["advantages"]
    log = a._stream_log
    rs = lambda x: float(AMP.robust_scale(x))
    amp = r - 0.6 * t
    share = rs(amp) / (rs(amp) + rs(0.6 * t))
    print("balance:", {k: round(v, 4) for k, v in log.items()}, "recomputed share", round(share, 4), "share by SD", round(float(amp.std() / (amp.std() + 0.6 * t.std())), 4))
    assert abs(share - 0.4) < 0.005 and abs(log["adv_norm/balance_amp_share"] - 0.4) < 1e-4 and log["adv_norm/balance_gain_capped"] == 0
    assert torch.allclose(amp, 0.4 * d * log["adv_norm/balance_gain"], atol=2e-4)                # task part unscaled, disc part scaled
    assert torch.equal(a.experience_buffer.disc_returns, d)                                      # critic target not scaled
    assert abs(rs(torch.randn(400000)) - 1) < 0.01 and abs(rs(torch.randn(20_000_000)) - 1) < 0.01   # above torch.quantile's limit
    g1 = a._amp_gain_ema
    a.experience_buffer.rewards = 2 * t                                                          # EMA 0.9
    a.compute_advantages()
    assert abs(a._amp_gain_ema - (0.9 * g1 + 0.1 * 2 * g1)) < 1e-3 * g1


def test_balance_cap_and_zero_weights():
    t, d = _streams()
    on = lambda w, **k: AMPParametersConfig(discriminator_reward_w=w, advantage_stream_balance=True, **k)
    a = _agent(AMP, t, d * 1e-3, on(0.4))
    a.compute_advantages()
    assert a._stream_log["adv_norm/balance_gain"] == 200.0 and a._stream_log["adv_norm/balance_gain_capped"] == 1.0
    for tw, dw, dd in ((0.0, 0.4, d), (0.6, 0.0, d), (0.6, 0.4, d * 0)):
        a = _agent(AMP, t, dd, on(dw), task_w=tw)
        r = a.compute_advantages()["advantages"]
        assert torch.isfinite(r).all() and all(np.isfinite(v) for v in a._stream_log.values())
        assert torch.allclose(r, tw * t + (dw * dd if tw == 0 else 0), atol=1e-5)


def test_gain_state_round_trip(monkeypatch):
    monkeypatch.setattr(PPO, "load_parameters", lambda self, sd: None)
    monkeypatch.setattr(PPO, "get_state_dict", lambda self, sd: sd)
    opt = types.SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda x: None)
    for on in (False, True):
        a = _agent(AMP, *_streams(shape=(4, 8)), AMPParametersConfig(advantage_stream_balance=on))
        a.discriminator_optimizer = a.disc_critic_optimizer = opt
        a._region_key, a._amp_gain_ema = None, 37.5
        sd = a.get_state_dict({})
        assert ("amp_advantage_gain_ema" in sd) == on
        a._amp_gain_ema = None
        a.load_parameters(sd)
        assert a._amp_gain_ema == (37.5 if on else None)
        a.load_parameters({k: v for k, v in sd.items() if k != "amp_advantage_gain_ema"})      # parent without the option
        assert a._amp_gain_ema is None
