"""2026-12-24 AMP discriminator input without the pelvis angular velocity (amp_local include_root_ang_vel False). CPU only.

Run: python -m pytest protomotions/tests/test_v54_noangvel.py -q
1. agent side and 2. expert side: the option removes exactly the 3 angular-velocity columns of each frame, every other column identical;
3. the default leaves the input unchanged; 4. the shorter input does not react to the angular velocity but still to the root rotation.
"""
import os
import pathlib

import pytest
import torch

from protomotions.envs.obs import amp_local as al

AMASS = os.environ.get("V50_MOTION", "/home/ghlee/human-controller/output/261216/e03_amass_pack_v50_r3_nosoft/data/amass_pack_v50_r3_nosoft.pt")
DROP = [i for i in range(59) if i >= 14]                                                  # 14 leg DOFs kept, as in kneefix_amp20 / amp40
OPT = dict(key_body_ids=[4, 9], num_frames=2, include_dof_vel=False, chain_body_pairs=[[0, 13]], drop_dof_ids=DROP)
FRAME = 39
KEEP = [f * FRAME + i for f in range(2) for i in range(FRAME) if i not in (10, 11, 12)]   # height 1, rotation 6, velocity 3, angular velocity 3, ...


def _state(n=8, b=26, d=59, h=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    q = lambda *s: torch.nn.functional.normalize(r(*s, 4), dim=-1)
    return dict(rigid_body_pos=r(n, b, 3), rigid_body_rot=q(n, b), rigid_body_vel=r(n, b, 3), rigid_body_ang_vel=r(n, b, 3), dof_pos=r(n, d), dof_vel=r(n, d),
                ground_heights=r(n, 1), historical_rigid_body_pos=r(n, h, b, 3), historical_rigid_body_rot=q(n, h, b), historical_rigid_body_vel=r(n, h, b, 3),
                historical_rigid_body_ang_vel=r(n, h, b, 3), historical_dof_pos=r(n, h, d), historical_dof_vel=r(n, h, d), historical_ground_heights=r(n, h, 1))


def test_dims():
    assert al.amp_local_frame_dim(59, 2, False, 1, 45) == FRAME
    assert al.amp_local_frame_dim(59, 2, False, 1, 45, include_root_ang_vel=False) == FRAME - 3
    assert 2 * al.amp_local_frame_dim(59, 2, False, 1, 45, False) + 1 == 73


def test_agent_side_drops_only_the_angular_velocity():
    s = _state()
    full, default, short = (al.compute_amp_local_obs_from_state(**s, **OPT, **k) for k in (dict(include_root_ang_vel=True), {}, dict(include_root_ang_vel=False)))
    assert full.shape == (8, 78) and short.shape == (8, 72)
    assert torch.equal(full, default) and torch.equal(short, full[:, KEEP])


def test_reacts_to_rotation_not_to_angular_velocity():
    s = _state()
    base = al.compute_amp_local_obs_from_state(**s, **OPT, include_root_ang_vel=False)
    w = dict(s, rigid_body_ang_vel=s["rigid_body_ang_vel"] + 1.0, historical_rigid_body_ang_vel=s["historical_rigid_body_ang_vel"] - 1.0)
    assert torch.equal(al.compute_amp_local_obs_from_state(**w, **OPT, include_root_ang_vel=False), base)
    assert not torch.equal(al.compute_amp_local_obs_from_state(**w, **OPT), al.compute_amp_local_obs_from_state(**s, **OPT))
    r = dict(s, rigid_body_rot=_state(seed=1)["rigid_body_rot"])
    assert not torch.equal(al.compute_amp_local_obs_from_state(**r, **OPT, include_root_ang_vel=False), base)


@pytest.mark.skipif(not pathlib.Path(AMASS).is_file(), reason="AMASS pack not found")
def test_expert_side_same_columns():
    from protomotions.components.motion_lib import MotionLib, MotionLibConfig
    ml = MotionLib(MotionLibConfig(motion_file=AMASS), device="cpu")
    ids = torch.arange(16); t = 0.5 * ml.motion_lengths[ids].float()
    full = al.compute_amp_local_obs_from_motion_lib(ml, ids, t, 1 / 30, **OPT)
    short = al.compute_amp_local_obs_from_motion_lib(ml, ids, t, 1 / 30, **OPT, include_root_ang_vel=False)
    assert full.shape == (16, 78) and torch.equal(short, full[:, KEEP]) and float(full[:, [10, 11, 12]].abs().max()) > 0
