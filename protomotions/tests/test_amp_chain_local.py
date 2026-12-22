"""CPU tests of the 2026-12-22 follow-ups (gv2t_focus2_chainamp_r1 / gv2t_focus2_noamp_r1).

1. amp_local chain option: dims and layout, default unchanged, agent and expert functions give the same layout and values on motion
   frames, invariance: moving angle between Neck_x and Head_x (same sum) leaves the Chest->Head feature unchanged while the old per-DOF
   observation changes; the dropped DOFs are those of the 9 chain bodies.
2. upper2_focus: opt-in only (default config = the three focus terms), score = focus_leg_scores on the two ht_upper columns, gated.
"""
import os
import pathlib

import numpy as np
import pytest
import torch

from protomotions.envs.obs import amp_local

AMASS = os.environ.get("V50_MOTION", "/home/ghlee/human-controller/output/261216/e03_amass_pack_v50_r3_nosoft/data/amass_pack_v50_r3_nosoft.pt")
KEYS = [15, 20, 25, 4, 9]


@pytest.fixture(scope="module")
def ki():
    from protomotions.robot_configs.factory import robot_config
    return robot_config("human_model_v5_4").kinematic_info


@pytest.fixture(scope="module")
def chain(ki):
    return amp_local.chain_option_ids(list(ki.body_names), list(ki.dof_names))


def _fk(ki, q, root_rot=None):
    from protomotions.components import pose_lib
    from protomotions.utils import rotations
    n = q.shape[0]
    rr = root_rot if root_rot is not None else torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(n, 4)
    qpos = torch.cat([torch.zeros(n, 3), rr[:, [3, 0, 1, 2]], q], -1)
    rp, jr = pose_lib.extract_transforms_from_qpos(ki, qpos)
    wp, wr = pose_lib.compute_forward_kinematics_from_transforms(ki, rp, jr)
    return wp, rotations.matrix_to_quaternion(wr, True)


def test_chain_ids_and_dims(ki, chain):
    pairs, drop = chain
    b, d = list(ki.body_names), list(ki.dof_names)
    assert [(b[x], b[y]) for x, y in pairs] == list(amp_local.HUMAN_MODEL_V5_CHAIN_BODY_PAIRS)
    assert len(drop) == 27 and {d[i].rsplit("_", 1)[0] for i in drop} == set(amp_local.HUMAN_MODEL_V5_CHAIN_DROP_BODIES)
    assert b[ki.parent_indices[b.index("L_Shoulder")]] == "L_Thorax" and b[ki.parent_indices[b.index("L_Thorax")]] == "Chest"
    assert amp_local.amp_local_frame_dim(59, 5, False, 4, 27) == 84 and amp_local.amp_local_frame_dim(59, 5, False) == 87


def _state(ki, q, n, h=1):
    """agent-side inputs from FK of q (frame 0 and the history copy of the same pose)."""
    wp, wr = _fk(ki, q)
    z = torch.zeros(n, 26, 3)
    cur = dict(rigid_body_pos=wp + torch.tensor([0, 0, 0.95]), rigid_body_rot=wr, rigid_body_vel=z, rigid_body_ang_vel=z,
               dof_pos=q, dof_vel=torch.zeros_like(q), ground_heights=torch.zeros(n))
    hist = {f"historical_{k}": v.unsqueeze(1).expand(n, h, *v.shape[1:]) for k, v in cur.items() if k != "ground_heights"}
    hist["historical_ground_heights"] = torch.zeros(n, h)
    return cur, hist


def test_default_unchanged_and_layout(ki, chain):
    n = 5
    q = 0.2 * torch.randn(n, 59, generator=torch.Generator().manual_seed(1))
    cur, hist = _state(ki, q, n)
    old = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, include_dof_vel=False)
    same = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, include_dof_vel=False, chain_body_pairs=None,
                                                      drop_dof_ids=None)
    assert torch.equal(old, same) and old.shape == (n, 174)
    new = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, include_dof_vel=False,
                                                     chain_body_pairs=chain[0], drop_dof_ids=chain[1])
    assert new.shape == (n, 168)
    keep = [i for i in range(59) if i not in set(chain[1])]
    f0 = new[:, :84]
    assert torch.equal(f0[:, :13], old[:, :13]) and torch.equal(f0[:, 13:45], q[:, keep])
    assert torch.equal(f0[:, 69:84], old[:, 72:87])                                       # key bodies unchanged, at the end
    assert torch.allclose(f0[:, 45:69], amp_local.chain_rot_obs(cur["rigid_body_rot"], chain[0]))


def test_neck_head_split_invariance(ki, chain):
    d = list(ki.dof_names)
    n = 4
    q = torch.zeros(n, 59)
    nx, hx = d.index("Neck_x"), d.index("Head_x")
    q[:, nx] = torch.tensor([0.0, 0.1, 0.3, -0.1]); q[:, hx] = 0.2 - q[:, nx]           # same sum 0.2 rad
    cur, hist = _state(ki, q, n)
    new = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, include_dof_vel=False,
                                                     chain_body_pairs=chain[0], drop_dof_ids=chain[1])
    old = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, include_dof_vel=False)
    head = new[:, 45 + 6:45 + 12]                                                          # Chest -> Head chain feature
    assert (head - head[:1]).abs().max() < 1e-3, (head - head[:1]).abs().max()
    assert torch.equal(new[:, 13:45], new[:1, 13:45].expand(n, -1))                         # Neck / Head DOFs not observed
    assert (old[:, 13:72] - old[:1, 13:72]).abs().max() > 0.05                              # the per-DOF layout saw the split


def test_agent_expert_parity_chain(chain):
    if not pathlib.Path(AMASS).is_file():
        pytest.skip("AMASS pack not found")
    from protomotions.components.motion_lib import MotionLib, MotionLibConfig
    ml = MotionLib(MotionLibConfig(motion_file=AMASS), device="cpu")
    dt, n = 1.0 / 30.0, 8
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, ml.num_motions(), (n,), generator=g)
    times = ml.motion_lengths[ids] * (0.1 + 0.8 * torch.rand(n, generator=g))
    e = amp_local.compute_amp_local_obs_from_motion_lib(ml, ids, times, dt=dt, key_body_ids=KEYS, include_dof_vel=False,
                                                        chain_body_pairs=chain[0], drop_dof_ids=chain[1])
    s0, s1 = ml.get_motion_state(ids, times), ml.get_motion_state(ids, (times - dt).clamp(min=0.0))
    h = lambda f: getattr(s1, f).unsqueeze(1)
    a = amp_local.compute_amp_local_obs_from_state(
        rigid_body_pos=s0.rigid_body_pos, rigid_body_rot=s0.rigid_body_rot, rigid_body_vel=s0.rigid_body_vel,
        rigid_body_ang_vel=s0.rigid_body_ang_vel, dof_pos=s0.dof_pos, dof_vel=s0.dof_vel, ground_heights=torch.zeros(n),
        historical_rigid_body_pos=h("rigid_body_pos"), historical_rigid_body_rot=h("rigid_body_rot"),
        historical_rigid_body_vel=h("rigid_body_vel"), historical_rigid_body_ang_vel=h("rigid_body_ang_vel"),
        historical_dof_pos=h("dof_pos"), historical_dof_vel=h("dof_vel"), historical_ground_heights=torch.zeros(n, 1),
        key_body_ids=KEYS, include_dof_vel=False, chain_body_pairs=chain[0], drop_dof_ids=chain[1])
    assert e.shape == (n, 168) and torch.equal(a, e) and torch.isfinite(e).all()



def test_noarm_ids_and_dims(ki):
    """gv2t_focus2_chainamp_noarm_r1: 2 chains, 45 DOFs out (only the 14 leg DOFs kept), key bodies Head / L,R_Ankle; 2 x 48 + 1 = 97."""
    b, d = list(ki.body_names), list(ki.dof_names)
    pairs, drop = amp_local.chain_option_ids(b, d, amp_local.HUMAN_MODEL_V5_CHAIN_NOARM_BODY_PAIRS,
                                             amp_local.HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES)
    assert [(b[x], b[y]) for x, y in pairs] == [("Pelvis", "Chest"), ("Chest", "Head")]
    kept = [d[i] for i in range(59) if i not in set(drop)]
    assert len(drop) == 45 and kept == d[:14] and all(k.split("_")[1] in ("Hip", "Knee", "Ankle", "Subtalar", "Toe") for k in kept)
    arm = [i for i, x in enumerate(d) if x.split("_")[1] in ("Thorax", "Shoulder", "Elbow", "Wrist", "Hand")]
    assert len(arm) == 30 and set(arm) <= set(drop)
    keys = amp_local.key_body_ids_from_names(b, amp_local.HUMAN_MODEL_V5_KEY_BODIES_NOARM)
    assert [b[k] for k in keys] == ["Head", "L_Ankle", "R_Ankle"]
    assert amp_local.amp_local_frame_dim(59, 3, False, 2, 45) == 48
    n = 4
    q = 0.1 * torch.randn(n, 59, generator=torch.Generator().manual_seed(3))
    cur, hist = _state(ki, q, n)
    o = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=keys, include_dof_vel=False, chain_body_pairs=pairs,
                                                   drop_dof_ids=drop)
    assert o.shape == (n, 96) and torch.isfinite(o).all()
    q2 = q.clone(); q2[:, arm] += 0.3                                          # arms move: the noarm observation does not change
    cur2, hist2 = _state(ki, q2, n)
    o2 = amp_local.compute_amp_local_obs_from_state(**cur2, **hist2, key_body_ids=keys, include_dof_vel=False, chain_body_pairs=pairs,
                                                    drop_dof_ids=drop)
    assert torch.allclose(o, o2, atol=1e-5)

# ------------------------------------------------------------------------------------------------ 2. upper2_focus
def test_upper2_focus_opt_in():
    from protomotions.envs.control import human_target_focus as hf
    from protomotions.envs.control.human_target_upper import FEATS
    assert hf.FOCUS_EXTRA_IDX["upper2_focus"] == (FEATS.index("thorax_pelvis_rotation_rom"), FEATS.index("shoulder_abduction_mean"))
    assert set(hf.focus_terms()) == set(hf.FOCUS) and "upper2_focus" in hf.focus_terms(("upper2_focus",))
    with pytest.raises(ValueError):
        hf.focus_terms(("nope",))
    assert hf.HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig().focus_extra_terms == ()


@pytest.mark.skipif(not all(os.path.isfile(f) for f in (
    "/home/ghlee/human-plant-v2/output/261220/e09_teacher_v54_upper_body/data/upper_targets_vc_design_r2.npz",)), reason="targets")
def test_upper2_focus_scores():
    import dataclasses
    from protomotions.tests import test_v54_focus as tf
    from protomotions.envs.control import human_target_focus as hf
    if not tf.have_targets:
        pytest.skip("targets")
    rng = np.random.default_rng(5)
    n = 32
    s, _, _ = tf._stub(n, rng, rng.uniform(0.3, 1.6, n))
    base = s.compute_scores()
    assert "upper2_focus" not in base
    s.config = dataclasses.replace(s.config, focus_extra_terms=("upper2_focus",))
    out = s.compute_scores()
    for k in hf.FOCUS:
        assert torch.equal(out[k], base[k])                                                    # existing terms unchanged
    leg = hf.focus_leg_scores(s._u_z, hf.FOCUS_EXTRA_IDX["upper2_focus"], 0.5, 8.0)
    assert torch.allclose(out["upper2_focus"], s.gate(leg, s._valid & s._u_ok))
    assert out["upper2_focus"].shape == (n,) and ((out["upper2_focus"] >= 0) & (out["upper2_focus"] <= 1)).all()
