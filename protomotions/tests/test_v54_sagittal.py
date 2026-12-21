"""CPU tests of ht_sagittal (human_target_sagittal.py, 2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets).

1. pieces against the validator's own functions (gait_val_v2 imported HERE only, never by the training code): np.gradient, the
   feature registry (gait_val.features.stride_features on the same curves), segment.last_offload (toe-off);
2. a recorded rollout (gait_val_v2 recorder, ws344 epoch 1071, 64 envs x 25 s): the REAL HumanTargetSagittalSteering.update_gait
   runs step by step on the recorded signals (the parent update_gait is replaced by a stand-in that reproduces
   HumanTargetSteering's landing rule and signals from the same arrays: state at the end of the step = recorder sample t + 1,
   forces / torques = recorder sample t), and every stride it scores is compared with the validator's stride features of the
   same stride (gait_val.sim_metrics.evaluate_rollout, strides captured); prints the per-feature differences;
3. attribute-name collisions of the new class with every other control class in the combined MRO, and the combined class's
   __init__ / logging path with VicSteering's gain-log buffers (as test_v54_vicgap_names.py).
"""
import hashlib
import inspect
import os
import re
import sys
import types

import numpy as np
import pytest
import torch

from protomotions.envs.control import (cadence_gait_prior, cadence_steering, gait_symmetry, human_target_sagittal, human_target_steering,
                                       human_target_sym, human_target_upper, human_target_vic, human_target_vicgap, human_target_wsref,
                                       human_target_wsref_r2, vic_steering)
from protomotions.envs.control.human_target_sagittal import (SAG_FEATS, SG_RING, HumanTargetSagittalSteering,
                                                             HumanTargetSagittalSteeringConfig,
                                                             HumanTargetWsGroupUpperFrontalSagittalVicSteering,
                                                             HumanTargetWsGroupUpperFrontalSagittalVicSteeringConfig, gradient_101,
                                                             sagittal_features, toe_off_pct)
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering
from protomotions.envs.control.vic_steering import VicSteering

GV2 = "/home/ghlee/scratch/hp2_gv2_merge/tools/validation/gait_val_v2"
E02 = "/home/ghlee/human-plant-v2/output/261221/e02_teacher_v54_gv2_targets"
SAG = f"{E02}/data/sagittal_targets_design_r1.npz"
UPPER = "/home/ghlee/human-plant-v2/output/261220/e09_teacher_v54_upper_body/data/upper_targets_vc_design_r2.npz"
FRONTAL = "/home/ghlee/human-plant-v2/output/261220/e10_teacher_v54_gap_runs/data/frontal_targets_design_r1.npz"
WS_TABLE = "/home/ghlee/human-plant-v2/output/261220/e13_workshop_motion_reference/data/ws_phase_table_r1.npz"
HT = "/home/ghlee/human-controller/output/261216/e04_task_targets_wbds_r3_v51fit/data/human_targets_wbds_r3_v51fit.npz"
ROLLOUT = "/home/ghlee/human-plant-v2/output/261220/e11_teacher_auto_eval/data/rollouts/wspol_e1071_ss_s7_v10"
BODY_MASS = 63.314                         # recipe steering body_mass (check json of the parent run)
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
have_gv2 = os.path.isdir(GV2)


def _gv2():
    if GV2 not in sys.path:
        sys.path.insert(0, GV2)
    from gait_val import features as F, segment as S, sim_metrics as SM, rollout_io as RIO
    return F, S, SM, RIO


# ---------------------------------------------------------------------------------------------------- 1. pieces
def test_gradient_matches_numpy():
    g = torch.Generator().manual_seed(0)
    y = torch.randn(4, 3, 101, generator=g, dtype=torch.float64)
    h = torch.rand(4, 3, generator=g, dtype=torch.float64) * 0.02 + 0.005
    got = gradient_101(y, h).numpy()
    for i in range(4):
        for j in range(3):
            assert np.allclose(got[i, j], np.gradient(y[i, j].numpy(), float(h[i, j])), atol=1e-10)


@pytest.mark.skipif(not have_gv2, reason="gait_val_v2 not on this machine")
def test_features_match_validator_registry():
    F, *_ = _gv2()
    rng = np.random.default_rng(1)
    for _ in range(50):
        T = float(rng.uniform(0.9, 1.4)); st = float(rng.uniform(50, 70))
        x = np.linspace(0, 2 * np.pi, 101)
        kin = np.stack([30 * np.sin(x + rng.uniform(0, 6)) + rng.normal(0, 2, 101) for _ in range(3)])
        mom = np.stack([rng.normal(0, 0.5, 101) for _ in range(3)])
        fore = 0.2 * np.sin(x + rng.uniform(0, 6)) + rng.normal(0, 0.02, 101)
        stride = dict(side="L", T=T, kinetic=True, curves=dict(hip=kin[0], knee=kin[1], ankle=kin[2], mom_hip=mom[0], mom_knee=mom[1],
                                                                mom_ankle=mom[2], grf_fore=fore), scalars=dict(stance_pct=st))
        ref = F.stride_features(stride)
        got = sagittal_features(torch.tensor(kin), torch.tensor(mom), torch.tensor(fore), torch.tensor(T, dtype=torch.float64),
                                torch.tensor(st, dtype=torch.float64)).numpy()
        for j, k in enumerate(SAG_FEATS):
            assert abs(got[j] - ref[k]) < 1e-9 * max(1.0, abs(ref[k])), (k, got[j], ref[k])


@pytest.mark.skipif(not have_gv2, reason="gait_val_v2 not on this machine")
def test_toe_off_matches_last_offload():
    _, S, *_ = _gv2()
    rng = np.random.default_rng(2)
    dt, R = 1 / 30, SG_RING
    for _ in range(200):
        n = 120
        f = np.zeros(n)
        land = int(rng.integers(20, 40)); off = land + int(rng.integers(12, 30)); land2 = off + int(rng.integers(8, 25))
        f[land:off] = rng.uniform(100, 700, off - land); f[land2:] = rng.uniform(100, 700, n - land2)
        f[off - 1] = rng.uniform(40, 120); f[off] = rng.uniform(0, 39)
        ta = land - 1 + (40 - f[land - 1]) / (f[land] - f[land - 1]); tb = land2 - 1 + (40 - f[land2 - 1]) / (f[land2] - f[land2 - 1])
        ref = (S.last_offload(f, dt, ta * dt, tb * dt) / dt - ta) / (tb - ta) * 100
        now = land2                                                   # the ring head is the landing sample
        ring = torch.zeros(1, R, 2)
        for k in range(now + 1):
            ring[0, k % R, 0] = float(f[k])
        got = toe_off_pct(ring, now % R, torch.tensor([[now - ta, 0.0]], dtype=torch.float32),
                          torch.tensor([[now - tb, 0.0]], dtype=torch.float32))[0, 0].item()
        assert abs(got - ref) < 1e-3, (got, ref)


# ---------------------------------------------------------------------------------------------------- 2. recorded rollout
class _Sim:
    def __init__(self):
        self.rigid_body_pos = None
        self.foot_force_w = None

    def get_robot_state(self):
        return types.SimpleNamespace(rigid_body_pos=self.rigid_body_pos)


def _stub_base(monkeypatch, n):
    def parent_init(self, config, env):
        self.config, self.env = config, env
        self._tar_speed = torch.ones(n)
        self._log_cache = {}

    def parent_update(self):                       # HumanTargetSteering.update_gait: landing rule + the signals the term reads
        d = self._test
        t = int(self.env.progress_buf[0])
        fz = d["fz"][t]
        down = torch.where(self._stance, fz > 20.0, fz > 40.0)              # release 20 N, landing 40 N (recipe)
        landed = down & ~self._stance & (self._unloaded * self.env.dt >= 0.1 - 1e-6)
        self._unloaded[:] = torch.where(down, torch.zeros_like(self._unloaded), self._unloaded + 1)
        self._stance[:] = down
        self._leg_strides += landed.long()
        self._landed_now = landed
        q = torch.rad2deg(d["q"][t + 1])                                       # end-of-step state = recorder sample t + 1
        sig = torch.zeros(n, 2, 15)
        sig[..., 0:3] = q[:, d["hinge"]] * d["sign"]
        sig[..., 7:10] = d["tau"][t][:, d["hinge"]] * d["sign"] / BODY_MASS
        self._sig = sig
        self.env.simulator.foot_force_w = d["force"][t]
        self.env.simulator.rigid_body_pos = d["root"][t + 1][:, None]

    monkeypatch.setattr(HumanTargetSymSteering, "__init__", parent_init)
    monkeypatch.setattr(HumanTargetSymSteering, "update_gait", parent_update, raising=False)


@pytest.mark.skipif(not (have_gv2 and os.path.isdir(ROLLOUT) and os.path.isfile(SAG) and os.path.isfile(HT)), reason="data not on this machine")
def test_recorded_rollout_matches_validator(monkeypatch):
    F, S, SM, RIO = _gv2()
    ro = RIO.load_rollout(ROLLOUT)
    T, n = ro.T, ro.n_env
    # ---- validator strides (sim_metrics.evaluate_rollout; S.strides and F.aggregate captured, same call order)
    seq, units = [], []
    orig_strides, orig_agg = S.strides, F.aggregate
    monkeypatch.setattr(S, "strides", lambda *a, **k: seq.append(orig_strides(*a, **k)) or seq[-1])
    monkeypatch.setattr(F, "aggregate", lambda st: units.append(st) or orig_agg(st))
    SM.evaluate_rollout(ro)
    monkeypatch.undo()
    ref = {}
    for e in range(n):
        times = [("L", x) for x in seq[2 * e]] + [("R", x) for x in seq[2 * e + 1]]
        assert len(times) == len(units[e])
        for (side, (a, b, c)), st in zip(times, units[e]):
            ref[(e, side, round(a / ro.dt, 3))] = (F.stride_features(st), (b - a))
    # ---- online term on the same signals
    names = list(ro.dof_names)
    ht = np.load(HT)
    hinge = torch.tensor([[names.index(str(x)) for x in ht[f"angle_hinge_{s}"][:3]] for s in "LR"])
    sign = torch.tensor(np.stack([ht[f"angle_sign_{s}"][:3] for s in "LR"]), dtype=torch.float32)
    ff = np.zeros((T, n, 2, 3)); ff[..., :2] = ro.foot_fxy; ff[..., 2] = ro.foot_fz
    data = dict(q=torch.tensor(ro.dof_pos, dtype=torch.float32), tau=torch.tensor(ro.torques["tau_solver"], dtype=torch.float32),
                force=torch.tensor(ff, dtype=torch.float32), fz=torch.tensor(ro.foot_fz, dtype=torch.float32),
                root=torch.tensor(ro.root_pos[..., :2], dtype=torch.float32), hinge=hinge, sign=sign)
    _stub_base(monkeypatch, n)
    env = types.SimpleNamespace(dt=ro.dt, simulator=_Sim(), progress_buf=torch.zeros(n, dtype=torch.long))
    cfg = HumanTargetSagittalSteeringConfig(sagittal_targets_file=SAG, sagittal_targets_sha256=sha(SAG), body_mass=BODY_MASS)
    s = HumanTargetSagittalSteering(cfg, env)
    s._test = data
    s._stance = torch.zeros(n, 2, dtype=torch.bool); s._unloaded = torch.zeros(n, 2); s._leg_strides = torch.zeros(n, 2, dtype=torch.long)
    got = []
    for t in range(T - 1):
        env.progress_buf[:] = t
        ok_before = s._sg_ok.clone(); feat_before = s._sg_feat.clone()
        s.update_gait()
        changed = s._landed_now & ((s._sg_feat != feat_before).any(-1) | (~ok_before & s._sg_ok))
        for e, side in zip(*torch.nonzero(changed, as_tuple=True)):
            got.append((int(e), "LR"[int(side)], float(s._sg_tc[e, side]), s._sg_feat[e, side].numpy().copy()))
    # ---- compare matched strides (validator stride starting at the online stride's first landing)
    diffs = {k: [] for k in SAG_FEATS}
    matched = 0
    for e, side, tb, f in got:
        cands = [(abs(k[2] + v[1] / ro.dt - tb), k) for k, v in ref.items() if k[0] == e and k[1] == side]
        if not cands:
            continue
        err, k = min(cands)
        if err > 0.05:
            continue
        matched += 1
        r = ref[k][0]
        for j, name in enumerate(SAG_FEATS):
            if np.isfinite(r[name]):
                diffs[name].append(f[j] - r[name])
    n_ref = len(ref)
    print(f"\nvalidator strides {n_ref}, online scored strides {len(got)}, matched {matched}")
    for k, v in diffs.items():
        v = np.abs(np.array(v))
        print(f"  {k:24s} n {len(v):4d}  |diff| median {np.median(v):.4g}  p95 {np.percentile(v, 95):.4g}  max {v.max():.4g}")
    assert matched >= 0.9 * n_ref, f"only {matched} of {n_ref} validator strides matched"
    tol = dict(knee_loading_peak=0.05, knee_at_landing=0.05, ankle_at_landing=0.05, knee_swing_peak_time=1.0, stance_pct=0.05,
               ankle_pushoff_time=1.0, grf_ap_propulsion_peak=0.002, ankle_power_A2=0.02, knee_power_K4=0.02, hip_power_H1=0.02)
    for k, v in diffs.items():
        v = np.abs(np.array(v))
        assert np.percentile(v, 95) <= tol[k], (k, np.percentile(v, 95))


# ---------------------------------------------------------------------------------------------------- 3. names
SHARED_ON_PURPOSE = {"_log_cache"}


def _assigned(module):
    return set(re.findall(r"self\.(_\w+)\s*(?:\[[^\]]*\])?\s*(?:[+\-*/|&]?=)(?!=)", inspect.getsource(module)))


def test_no_attribute_collisions():
    new = _assigned(human_target_sagittal)
    others = [vic_steering, human_target_steering, human_target_sym, human_target_vic, gait_symmetry, cadence_gait_prior, cadence_steering,
              human_target_upper, human_target_vicgap, human_target_wsref, human_target_wsref_r2]
    for m in others:
        clash = (new & _assigned(m)) - SHARED_ON_PURPOSE
        assert not clash, f"sagittal vs {m.__name__}: {sorted(clash)}"


def test_combined_mro_and_config():
    mro = [c.__name__ for c in HumanTargetWsGroupUpperFrontalSagittalVicSteering.__mro__]
    want = ["HumanTargetWsPoseGroupSteering", "HumanTargetWsPoseSteering", "HumanTargetUpperSteering", "HumanTargetFrontalSteering",
            "HumanTargetSagittalSteering", "HumanTargetSymVicSteering", "HumanTargetSymSteering", "HumanTargetVicSteering",
            "HumanTargetSteering", "VicSteering"]
    assert [x for x in mro if x in want] == want
    for cls in HumanTargetWsGroupUpperFrontalSagittalVicSteering.__mro__[1:6]:
        for meth in ("__init__", "reset", "update_gait", "compute_scores", "step", "epoch_log"):
            if meth in cls.__dict__:
                assert "super()." in inspect.getsource(cls.__dict__[meth]), f"{cls.__name__}.{meth} does not call super()"
    c = HumanTargetWsGroupUpperFrontalSagittalVicSteeringConfig()
    assert c._target_.endswith("human_target_sagittal.HumanTargetWsGroupUpperFrontalSagittalVicSteering")
    for f in ("ws_groups", "upper_targets_file", "frontal_targets_file", "sagittal_targets_file", "vic_law", "sym_joints"):
        assert hasattr(c, f), f


def _env(n):
    bodies = ["Pelvis", "Chest", "Head", "L_Shoulder", "R_Shoulder"]
    dofs = ["L_Elbow_y", "R_Elbow_y", "L_Hip_z", "R_Hip_z"]
    ki = types.SimpleNamespace(body_names=bodies, dof_names=dofs)
    return types.SimpleNamespace(robot_config=types.SimpleNamespace(kinematic_info=ki), dt=1 / 30)


@pytest.mark.skipif(not all(os.path.isfile(f) for f in (SAG, UPPER, FRONTAL)), reason="target files not on this machine")
def test_vic_gain_log_path_with_sagittal(monkeypatch, tmp_path):
    """The real __init__ / epoch_log of Upper, Frontal and Sagittal on top of a stand-in for the A + B + ws parent __init__ that
    leaves VicSteering's gain-log buffers (the ws pose-group class is skipped: it reads the phase table through the full parent)."""
    from protomotions.envs.control.human_target_upper import HumanTargetUpperSteering
    from protomotions.envs.control.human_target_vicgap import HumanTargetFrontalSteering
    from protomotions.envs.control.human_target_vic import HumanTargetSymVicSteering
    n, J = 3, 10
    path = tmp_path / "gain.npz"
    monkeypatch.setenv("HC_VIC_GAIN_LOG", str(path))

    def parent_init(self, config, env):
        self.config, self.env = config, env
        self._tar_speed = torch.ones(n)
        self._gain_log_path = os.environ.get("HC_VIC_GAIN_LOG")
        self._gain_log, self._u_log, self._qref_log = [], [], []
        self._log_cache = {}

    class UFS(HumanTargetUpperSteering, HumanTargetFrontalSteering, HumanTargetSagittalSteering, HumanTargetSymVicSteering):
        pass

    monkeypatch.setattr(HumanTargetSymSteering, "__init__", parent_init)
    cfg = HumanTargetWsGroupUpperFrontalSagittalVicSteeringConfig(
        upper_targets_file=UPPER, upper_targets_sha256=sha(UPPER), frontal_targets_file=FRONTAL, frontal_targets_sha256=sha(FRONTAL),
        sagittal_targets_file=SAG, sagittal_targets_sha256=sha(SAG))
    s = UFS(cfg, _env(n))
    assert isinstance(s._u_log, list) and s._u_log == []
    for _ in range(4):
        s._gain_log.append(torch.zeros(4, n, J).half())
        s._u_log.append(torch.rand(n, J).half())
    VicSteering._dump_gain_log(s)
    z = np.load(path)
    assert z["u"].shape == (4, n, J)
    monkeypatch.setattr(HumanTargetSymSteering, "epoch_log", lambda self, epoch: None, raising=False)
    s._u_acc[0] = 2.0; s._u_acc[1:] = 1.0
    s._f_acc[0] = 2.0; s._f_acc[1:] = 1.0
    s._sg_acc[0] = 2.0; s._sg_acc[1:] = 1.0
    s.epoch_log(0)
    assert any(k.startswith("v50/sagittal_") for k in s._log_cache)
    assert any(k.startswith("v50/frontal_") for k in s._log_cache)
    assert any(k.startswith("v50/upper_") for k in s._log_cache)
