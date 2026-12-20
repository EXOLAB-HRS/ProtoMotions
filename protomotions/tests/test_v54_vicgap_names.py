"""Attribute-name collisions between the gap terms (human_target_upper / human_target_vicgap) and the VIC steering (2026-12-20,
review of 9eb1b9a: VU smoke job 10360 died because HumanTargetUpperSteering set self._u_log = bool tensor over VicSteering's
co-activation log list; VicSteering then called .append on it with HC_VIC_GAIN_LOG set). Two tests:
1. static: no private attribute assigned by the gap classes is assigned by any other control class in the MRO (except _log_cache,
   shared on purpose: HumanTargetSteering's tensorboard cache);
2. dynamic: the REAL __init__ of HumanTargetUpperSteering (and HumanTargetFrontalSteering) runs after a stand-in for the parent
   __init__ that sets VicSteering's gain-log buffers as VicSteering.__init__ does; then VicSteering's logging path (append to
   _u_log, _dump_gain_log to an npz) and the gap classes' epoch_log run without error."""
import inspect
import os
import re
import types

import numpy as np
import pytest
import torch

from protomotions.envs.control import (cadence_gait_prior, cadence_steering, gait_symmetry, human_target_steering, human_target_sym,
                                       human_target_upper, human_target_vic, human_target_vicgap, vic_steering)
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering
from protomotions.envs.control.human_target_vicgap import (HumanTargetFrontalSteeringConfig, HumanTargetUpperFrontalVicSteering,
                                                           HumanTargetUpperFrontalVicSteeringConfig, HumanTargetUpperVicSteering,
                                                           HumanTargetUpperVicSteeringConfig)
from protomotions.envs.control.vic_steering import VicSteering

UPPER = "/home/ghlee/human-plant-v2/output/261220/e09_teacher_v54_upper_body/data/upper_targets_vc_design_r2.npz"
FRONTAL = "/home/ghlee/human-plant-v2/output/261220/e10_teacher_v54_gap_runs/data/frontal_targets_design_r1.npz"
SHARED_ON_PURPOSE = {"_log_cache"}


def _assigned(module):
    return set(re.findall(r"self\.(_\w+)\s*(?:\[[^\]]*\])?\s*(?:[+\-*/|&]?=)(?!=)", inspect.getsource(module)))


def test_no_attribute_collisions():
    gap = {"upper": _assigned(human_target_upper), "vicgap": _assigned(human_target_vicgap)}
    others = [vic_steering, human_target_steering, human_target_sym, human_target_vic, gait_symmetry, cadence_gait_prior, cadence_steering]
    for name, attrs in gap.items():
        for m in others:
            clash = (attrs & _assigned(m)) - SHARED_ON_PURPOSE
            assert not clash, f"{name} vs {m.__name__}: {sorted(clash)}"
    assert not (gap["upper"] & gap["vicgap"]) - SHARED_ON_PURPOSE


def _env(n):
    bodies = ["Pelvis", "Chest", "Head", "L_Shoulder", "R_Shoulder"]
    dofs = ["L_Elbow_y", "R_Elbow_y", "L_Hip_z", "R_Hip_z"]
    ki = types.SimpleNamespace(body_names=bodies, dof_names=dofs)
    return types.SimpleNamespace(robot_config=types.SimpleNamespace(kinematic_info=ki), dt=1 / 30)


@pytest.mark.skipif(not (os.path.isfile(UPPER) and os.path.isfile(FRONTAL)), reason="target files not on this machine")
@pytest.mark.parametrize("cls,cfg_cls", [(HumanTargetUpperVicSteering, HumanTargetUpperVicSteeringConfig),
                                         (HumanTargetUpperFrontalVicSteering, HumanTargetUpperFrontalVicSteeringConfig)])
def test_vic_gain_log_path_with_gap_classes(cls, cfg_cls, monkeypatch, tmp_path):
    import hashlib
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    n, J = 3, 10
    path = tmp_path / "gain.npz"
    monkeypatch.setenv("HC_VIC_GAIN_LOG", str(path))

    def parent_init(self, config, env):          # what VicSteering.__init__ leaves behind for the gain log (vic_steering.py ~883-886)
        self.config, self.env = config, env
        self._tar_speed = torch.ones(n)
        self._gain_log_path = os.environ.get("HC_VIC_GAIN_LOG")
        self._gain_log, self._u_log, self._qref_log = [], [], []
        self._log_cache = {}

    monkeypatch.setattr(HumanTargetSymSteering, "__init__", parent_init)
    kw = dict(upper_targets_file=UPPER, upper_targets_sha256=sha(UPPER))
    if cfg_cls is HumanTargetUpperFrontalVicSteeringConfig:
        kw.update(frontal_targets_file=FRONTAL, frontal_targets_sha256=sha(FRONTAL))
    s = cls(cfg_cls(**kw), _env(n))
    assert isinstance(s._u_log, list) and s._u_log == []          # VicSteering's list survives the gap classes' __init__
    for _ in range(4):                                             # VicSteering's per-step logging (v4 law, line ~1639)
        s._gain_log.append(torch.zeros(4, n, J).half())
        s._u_log.append(torch.rand(n, J).half())
    VicSteering._dump_gain_log(s)
    z = np.load(path)
    assert z["u"].shape == (4, n, J) and z["kp"].shape == (4, n, J)
    # the gap classes' epoch logs (parents stubbed) read their own per-feature flags
    monkeypatch.setattr(HumanTargetSymSteering, "epoch_log", lambda self, epoch: None, raising=False)
    s._u_acc[0] = 2.0
    s._u_acc[1:] = 1.0
    if hasattr(s, "_f_acc"):
        s._f_acc[0] = 2.0
        s._f_acc[1:] = 1.0
    s.epoch_log(0)
    assert any(k.startswith("v50/upper_") for k in s._log_cache)
