"""CPU tests of the v5.0 fine-tune options (2026-12-10): cadence linear mix, symmetry steering on v5.0."""
import math
import os
import re
import types

import numpy as np
import pytest
import torch

from protomotions.envs.control.gait_symmetry import VicSymSteering
from protomotions.envs.control.human_target_steering import HumanTargetSteering, HumanTargetSteeringConfig
from protomotions.envs.control.human_target_sym import V50_SYM_JOINTS, HumanTargetSymSteering, HumanTargetSymSteeringConfig

MJCF = os.path.join(os.path.dirname(__file__), "..", "robot_configs/human_model/human_model_v5_0/assets/human_model_v5_0.xml")


def _score(mix, f, f_cmd):
    stub = types.SimpleNamespace(config=types.SimpleNamespace(cadence_linear_mix=mix), _measured=torch.tensor(f))
    fc = torch.tensor(f_cmd)
    return HumanTargetSteering._cadence_score(stub, (stub._measured - fc) / (0.15 * fc), fc)


def test_defaults_keep_scratch_r1():
    c = HumanTargetSteeringConfig()
    assert c.cadence_linear_mix == 0.0
    s = _score(0.0, [2.13, 1.61], [1.11, 1.61])
    assert torch.allclose(s, torch.exp(-((torch.tensor([2.13, 1.61]) - torch.tensor([1.11, 1.61])) / (0.15 * torch.tensor([1.11, 1.61]))) ** 2))


def test_cadence_linear_mix_keeps_a_gradient_far_off():
    f = torch.tensor([2.13, 1.80, 1.30, 1.11])                              # s3101 at 0.4 m/s, then toward the law
    s = _score(0.5, f.tolist(), [1.11] * 4)
    assert s[0] > 0.03 and torch.all(s[1:] > s[:-1]) and math.isclose(float(s[-1]), 1.0, rel_tol=1e-6)
    assert float(_score(0.0, [2.13], [1.11])) < 1e-10                         # old kernel: nothing to climb


def test_symmetry_reuses_v4_methods_and_v50_joints():
    assert HumanTargetSymSteering._update_symmetry is VicSymSteering._update_symmetry
    c = HumanTargetSymSteeringConfig()
    assert c.sym_deadzone and c.sym_stance_tol_pct == 3.73 and c._target_.endswith("HumanTargetSymSteering")
    rng = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r'joint name="([LR]_\w+)"[^>]*range="([-\d.]+) ([-\d.]+)"', open(MJCF).read())}
    for j, sign, _ in V50_SYM_JOINTS:
        lo, hi = rng[f"L_{j}"]
        mirrored = (-hi, -lo)
        if sign < 0:                                                        # mirrored axis: R range = - L range
            assert rng[f"R_{j}"] == mirrored or (lo, hi) == mirrored, j
        else:
            assert rng[f"R_{j}"] == (lo, hi), j
    assert ("Elbow_y", 1.0, 6.0) in V50_SYM_JOINTS and rng["L_Elbow_z"] == (-0.5, 0.5)


def test_elbow_term_off_by_default_and_band():
    from protomotions.envs.control.human_target_steering import elbow_score
    assert HumanTargetSteeringConfig().elbow_free == ()
    e = torch.tensor([[0.0, 2.0], [22.0, 41.0], [32.0, 47.0]])              # s3101 (straight), band edges, people mean and +6
    assert torch.all(elbow_score(e, (), 6.0) == 1.0)                         # off: scratch r1 reward unchanged
    s = elbow_score(e, (22.0, 41.0), 6.0)
    assert torch.all(s[1] == 1.0) and float(s[2, 0]) == 1.0 and math.isclose(float(s[2, 1]), 1 / 1.5, rel_tol=1e-6)
    assert float(s[0, 0]) < 0.15 and s[0, 1] > s[0, 0]                       # straight elbow scores low, with a slope toward the band


def test_elbow_linear_mix_keeps_a_slope_far_from_the_band():
    from protomotions.envs.control.human_target_steering import elbow_score
    e = torch.tensor([0.0, 2.0, 12.0, 22.0, 30.0, 51.0])
    assert torch.equal(elbow_score(e, (22.0, 41.0), 6.0, 0.0), elbow_score(e, (22.0, 41.0), 6.0))      # mix 0 = r1
    s = elbow_score(e, (22.0, 41.0), 6.0, 0.5, 22.0)
    assert torch.all(s[1:4] > s[:3]) and float(s[3]) == 1.0 and float(s[4]) == 1.0
    assert math.isclose(float(s[1] - s[0]), 0.5 * 2 / 22 + 0.5 * float(elbow_score(e[1:2], (22.0, 41.0), 6.0) - elbow_score(e[:1], (22.0, 41.0), 6.0)), rel_tol=1e-5)


def test_v51_scratch_recipe_constants():
    """v5.1 scratch r1 (2026-12-14): cadence stage A law / fixed ratio and the elbow r2 numbers are the decided ones."""
    src = open(os.path.join(os.path.dirname(__file__), "..", "..", "examples/experiments/steering/mlp_human_model_v5_tc_walk33_v51_scratch_r1.py")).read()
    assert 'ROBOT = "human_model_v5_1"' in src and "CADENCE_LAW = (0.824, 0.894)" in src
    assert "CADENCE_RATIO_FIXED, CADENCE_WEIGHT, CADENCE_LINEAR_MIX = 1.0, 0.8, 0.5" in src
    assert "ELBOW_FREE, ELBOW_SD, ELBOW_WEIGHT, ELBOW_LINEAR_MIX, ELBOW_SPAN = (22.0, 41.0), 6.0, 0.3, 0.5, 22.0" in src
    f = torch.tensor([2.10, 1.90, 1.72])                                     # v5.0 policies at 1.0 m/s -> the WBDS law 1.718
    s = _score(0.5, f.tolist(), [0.824 + 0.894] * 3)
    assert torch.all(s[1:] > s[:-1]) and s[0] > 0.35


def test_posture_score_per_signal_slope():
    """v5.1 posture term (2026-12-16): per-signal score, 1 at the human mean, a slope at 1.5 SD and far off, symmetric."""
    from protomotions.envs.control.human_target_steering import POSTURE_ANGLES, POSTURE_TRUNK, posture_score
    assert (POSTURE_ANGLES, POSTURE_TRUNK) == ((0, 4), (0, 3)) and HumanTargetSteeringConfig().posture_linear_mix == 0.5
    z = torch.tensor([0.0, 0.5, 1.5, 3.0, 4.0, 6.0])
    s = posture_score(z, 0.5, 4.0)
    assert float(s[0]) == 1.0 and torch.all(s[1:] < s[:-1]) and torch.equal(s, posture_score(-z, 0.5, 4.0))
    assert math.isclose(float(s[2]), 0.5 / (1 + 0.5 * 1.5 ** 2) + 0.5 * (1 - 1.5 / 4), rel_tol=1e-6)
    assert math.isclose(float(s[5]), 0.5 / (1 + 0.5 * 36), rel_tol=1e-6)      # beyond the span only the kernel is left
    # s3202: thorax 9.3 deg against 3.4 (SD 3.9), the other three within 0.4 SD: the term loses about 0.1 of its weight
    zz = torch.tensor([0.03, 0.38, 0.19, 1.51])
    assert 0.08 < 1 - float(posture_score(zz).mean()) < 0.16
    src = open(os.path.join(os.path.dirname(__file__), "..", "..", "examples/experiments/steering/mlp_human_model_v5_tc_walk33_v51_scratch_r2.py")).read()
    assert "POSTURE_WEIGHT, POSTURE_LINEAR_MIX, POSTURE_SPAN = 0.8, 0.5, 4.0" in src and '"ht_posture"' in src
