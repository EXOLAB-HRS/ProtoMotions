"""2026-12-21 gv2t LSGAN follow-ups: amp_parameters.discriminator_loss ("bce" default unchanged / "lsgan") and the compact
2-frame local discriminator observation (protomotions/envs/obs/amp_local.py). CPU only.

Run: python -m pytest protomotions/tests/test_amp_lsgan_local.py -q
The motion-lib parity tests need the AMASS pack (V50_MOTION or the default path below); they skip without it.
The byte-identity test against the pre-change agent needs git object 7bd140e in this checkout; it skips without it.
"""
import copy
import importlib.util
import math
import os
import pathlib
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from protomotions.agents.amp.agent import AMP
from protomotions.agents.amp.config import AMPParametersConfig, DiscriminatorConfig
from protomotions.agents.amp.model import Discriminator
from protomotions.agents.common.config import MLPLayerConfig, MLPWithConcatConfig
from protomotions.envs.obs import amp_local
from protomotions.utils import rotations

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE_COMMIT = "7bd140e"
AMASS = os.environ.get("V50_MOTION", "/home/ghlee/human-controller/output/261216/e03_amass_pack_v50_r3_nosoft/data/amass_pack_v50_r3_nosoft.pt")


# ----------------------------------------------------------------------------------------------------------------- helpers
class _OneProcess:
    """Single-process stand-in for Lightning Fabric (RunningMeanStd.record_moments in train mode)."""
    world_size, global_rank = 1, 0

    @staticmethod
    def broadcast(x, src=0):
        return x


def _disc(n_in=7, seed=0, train=False):
    """Small discriminator; eval mode by default so the obs normaliser does not move between the step and the formula check."""
    torch.manual_seed(seed)
    m = MLPWithConcatConfig(normalize_obs=True, norm_clamp_value=5, num_out=1, in_keys=["x"], out_keys=["disc_logits"],
                            layers=[MLPLayerConfig(units=16, activation="relu"), MLPLayerConfig(units=8, activation="relu")])
    d = Discriminator(DiscriminatorConfig(models=[m], in_keys=["x"], out_keys=["disc_logits"]))
    d.eval()(TensorDict({"x": torch.zeros(2, n_in)}, batch_size=2))    # materialise lazy layers (no statistics update)
    for mod in d.modules():                                            # single-process stand-in for Lightning Fabric
        if hasattr(mod, "fabric") and getattr(mod, "fabric") is None:
            mod.fabric = _OneProcess()
    for p in d.parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.5)
    return d.train(train)


def _stub(disc, loss=None, region=False, gp=5.0, wd=1e-4, lwd=0.01, cls=AMP):
    params = dict(discriminator_batch_size=64, conditional_discriminator=False, discriminator_grad_penalty=gp,
                  discriminator_weight_decay=wd, discriminator_logit_weight_decay=lwd)
    st = SimpleNamespace(config=SimpleNamespace(amp_parameters=SimpleNamespace(**params)), discriminator=disc, device="cpu",
                         _region_key="amp_region" if region else None, compute_pos_acc=cls.compute_pos_acc,
                         compute_neg_acc=cls.compute_neg_acc)
    if loss is not None:
        st._disc_loss = loss
    return st


def _batch(n=48, n_in=7, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {"action": torch.zeros(n, 3), "agent_x": torch.randn(n, n_in, generator=g),
            "replay_x": torch.randn(n, n_in, generator=g) + 0.5, "expert_x": torch.randn(n, n_in, generator=g) - 0.5,
            "region_w_current": torch.rand(n, generator=g), "region_w_stored": torch.rand(n, generator=g)}


def _run(cls, disc, batch, **kw):
    d = copy.deepcopy(disc)
    b = {k: v.clone() for k, v in batch.items()}
    loss, log = cls.discriminator_step(_stub(d, cls=cls, **kw), b)
    loss.backward()
    return loss.detach(), log, [p.grad.clone() for p in d.parameters() if p.grad is not None]


def _load_base(rel, name):
    try:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:{rel}"], stderr=subprocess.DEVNULL)
    except Exception:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / f"{name}.py"
        path.write_bytes(src)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------------- 1. BCE unchanged
def test_config_default_is_bce():
    assert AMPParametersConfig().discriminator_loss == "bce"


@pytest.mark.parametrize("region,train", [(False, False), (True, False), (False, True), (True, True)])
def test_bce_step_identical_to_base_commit(region, train):
    base = _load_base("protomotions/agents/amp/agent.py", "base_amp_agent")
    if base is None:
        pytest.skip(f"git object {BASE_COMMIT} not available")
    disc, batch = _disc(train=train), _batch()
    l0, log0, g0 = _run(base.AMP, disc, batch, region=region)
    l1, log1, g1 = _run(AMP, disc, batch, region=region, loss="bce")
    assert torch.equal(l0, l1)
    assert set(log0) == set(log1) and all(torch.equal(torch.as_tensor(log0[k]), torch.as_tensor(log1[k])) for k in log0)
    assert len(g0) == len(g1) and all(torch.equal(a, b) for a, b in zip(g0, g1))


@pytest.mark.parametrize("region", [False, True])
def test_bce_step_matches_formula(region):
    disc, batch = _disc(), _batch()
    loss, log, _ = _run(AMP, disc, batch, region=region, loss="bce", gp=0.0, wd=0.0, lwd=0.0)
    with torch.no_grad():
        lg = lambda k: disc(TensorDict({"x": batch[k]}, batch_size=batch[k].shape[0]))["disc_logits"].flatten()
        e, a, r = lg("expert_x"), lg("agent_x"), lg("replay_x")
        sp = torch.nn.functional.softplus
        if region:
            wa, wr = batch["region_w_current"], batch["region_w_stored"]
            neg = 0.5 * ((wa * sp(a)).sum() / wa.sum() + (wr * sp(r)).sum() / wr.sum())
        else:
            neg = 0.5 * (sp(a).mean() + sp(r).mean())
        want = 0.5 * (-torch.nn.functional.logsigmoid(e).mean() + neg)
    assert torch.allclose(loss, want, atol=1e-6)


def test_bce_reward_identical_to_base_commit():
    base = _load_base("protomotions/agents/amp/model.py", "base_amp_model")
    d = torch.linspace(-12, 12, 2001).unsqueeze(-1)
    new = Discriminator.compute_disc_reward(None, d)
    want = -torch.log(torch.clamp(1 - 1 / (1 + torch.exp(-d)), min=1e-4))
    assert torch.equal(new, want)
    if base is not None:
        assert torch.equal(new, base.Discriminator.compute_disc_reward(None, d))


# --------------------------------------------------------------------------------------------------------- 2. LSGAN math
@pytest.mark.parametrize("region", [False, True])
def test_lsgan_loss_formula(region):
    disc, batch = _disc(), _batch()
    loss, log, _ = _run(AMP, disc, batch, region=region, loss="lsgan", gp=0.0, wd=0.0, lwd=0.0)
    with torch.no_grad():
        lg = lambda k: disc(TensorDict({"x": batch[k]}, batch_size=batch[k].shape[0]))["disc_logits"].flatten()
        e, a, r = lg("expert_x"), lg("agent_x"), lg("replay_x")
        if region:
            wa, wr = batch["region_w_current"], batch["region_w_stored"]
            neg = 0.5 * ((wa * (a + 1) ** 2).sum() / wa.sum() + (wr * (r + 1) ** 2).sum() / wr.sum())
        else:
            neg = 0.5 * (((a + 1) ** 2).mean() + ((r + 1) ** 2).mean())
        want = 0.5 * (((e - 1) ** 2).mean() + neg)
    assert torch.allclose(loss, want, atol=1e-6)
    assert torch.allclose(log["discriminator/class_loss"], want, atol=1e-6)
    assert torch.allclose(log["discriminator/pos_acc"], (e > 0).float().mean())          # d > 0 = classified expert
    assert torch.allclose(log["discriminator/agent_acc"], (a < 0).float().mean())
    assert 0.0 <= float(log["discriminator/agent_reward_mean"]) <= 1.0


def test_lsgan_same_penalty_and_decay_terms_as_bce():
    disc, batch = _disc(), _batch()
    _, lb, _ = _run(AMP, disc, batch, loss="bce", gp=10.0, wd=1e-3, lwd=0.05)
    _, ll, _ = _run(AMP, disc, batch, loss="lsgan", gp=10.0, wd=1e-3, lwd=0.05)
    for k in ("discriminator/grad_penalty", "discriminator/grad_loss", "discriminator/l2_loss", "discriminator/l2_logit_loss"):
        assert torch.equal(lb[k], ll[k]), k
    assert torch.allclose(ll["losses/discriminator_loss"],
                          ll["discriminator/class_loss"] + ll["discriminator/grad_loss"] + ll["discriminator/l2_loss"]
                          + ll["discriminator/l2_logit_loss"], atol=1e-6)


def test_lsgan_toy_values():
    # expert at +1 and agent at -1 -> zero class loss
    e, a = torch.ones(5), -torch.ones(5)
    assert float(0.5 * (((e - 1) ** 2).mean() + ((a + 1) ** 2).mean())) == 0.0
    d = torch.tensor([[1.0], [-1.0], [0.0], [3.0], [5.0], [-4.0], [2.0]])
    r = Discriminator.compute_disc_reward(None, d, loss_type="lsgan")
    assert torch.allclose(r.flatten(), torch.tensor([1.0, 0.0, 0.75, 0.0, 0.0, 0.0, 0.75]))


def test_lsgan_reward_bounded_and_graded():
    d = torch.randn(100000, 1) * 50
    r = Discriminator.compute_disc_reward(None, d, loss_type="lsgan")
    assert r.min() >= 0.0 and r.max() <= 1.0
    s = torch.linspace(-1, 1, 101).unsqueeze(-1)                    # monotone between the two targets (no saturation)
    rs = Discriminator.compute_disc_reward(None, s, loss_type="lsgan").flatten()
    assert (rs[1:] > rs[:-1]).all() and rs[0] == 0 and rs[-1] == 1
    with pytest.raises(ValueError):
        Discriminator.compute_disc_reward(None, d, loss_type="wgan")


# ------------------------------------------------------------------------------------------------ 3. compact local obs
def _rand_quat(n, g):
    q = torch.randn(n, 4, generator=g)
    return q / q.norm(dim=-1, keepdim=True)


def _rand_state(n=6, b=26, d=59, h=8, seed=3):
    g = torch.Generator().manual_seed(seed)
    cur = dict(rigid_body_pos=torch.randn(n, b, 3, generator=g), rigid_body_rot=_rand_quat(n * b, g).view(n, b, 4),
               rigid_body_vel=torch.randn(n, b, 3, generator=g), rigid_body_ang_vel=torch.randn(n, b, 3, generator=g),
               dof_pos=torch.randn(n, d, generator=g), dof_vel=torch.randn(n, d, generator=g), ground_heights=torch.rand(n, generator=g))
    hist = dict(historical_rigid_body_pos=torch.randn(n, h, b, 3, generator=g),
                historical_rigid_body_rot=_rand_quat(n * h * b, g).view(n, h, b, 4),
                historical_rigid_body_vel=torch.randn(n, h, b, 3, generator=g),
                historical_rigid_body_ang_vel=torch.randn(n, h, b, 3, generator=g),
                historical_dof_pos=torch.randn(n, h, d, generator=g), historical_dof_vel=torch.randn(n, h, d, generator=g),
                historical_ground_heights=torch.rand(n, h, generator=g))
    return cur, hist


KEYS = [15, 20, 25, 4, 9]


def test_local_obs_shape_and_layout():
    cur, hist = _rand_state()
    o = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, num_frames=2)
    assert amp_local.amp_local_frame_dim(59, 5) == 146 and o.shape == (6, 292)
    f0 = o[:, :146]
    assert torch.allclose(f0[:, 0], cur["rigid_body_pos"][:, 0, 2] - cur["ground_heights"])
    assert torch.equal(f0[:, 13:72], cur["dof_pos"]) and torch.equal(f0[:, 72:131], cur["dof_vel"])
    assert torch.equal(o[:, 146 + 13:146 + 72], hist["historical_dof_pos"][:, 0])          # frame 1 = history index 0


def test_local_obs_heading_invariant():
    """Rotating the whole state about the vertical axis and shifting it horizontally leaves the observation unchanged."""
    cur, hist = _rand_state()
    o = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, num_frames=2)
    ang = 0.7
    qz = torch.tensor([0.0, 0.0, math.sin(ang / 2), math.cos(ang / 2)])                     # xyzw (w last)
    shift = torch.tensor([3.0, -2.0, 0.0])

    def tf(pos, rot, vel, ang_vel):
        sh = pos.shape
        q = qz.expand(pos.reshape(-1, 3).shape[0], 4)
        rp = rotations.quat_rotate(q, pos.reshape(-1, 3), True).view(sh) + shift
        rr = rotations.quat_mul(q, rot.reshape(-1, 4), True).view(rot.shape)
        rv = rotations.quat_rotate(q, vel.reshape(-1, 3), True).view(sh)
        ra = rotations.quat_rotate(q, ang_vel.reshape(-1, 3), True).view(sh)
        return rp, rr, rv, ra

    c2, h2 = dict(cur), dict(hist)
    (c2["rigid_body_pos"], c2["rigid_body_rot"], c2["rigid_body_vel"], c2["rigid_body_ang_vel"]) = tf(
        cur["rigid_body_pos"], cur["rigid_body_rot"], cur["rigid_body_vel"], cur["rigid_body_ang_vel"])
    (h2["historical_rigid_body_pos"], h2["historical_rigid_body_rot"], h2["historical_rigid_body_vel"],
     h2["historical_rigid_body_ang_vel"]) = tf(hist["historical_rigid_body_pos"], hist["historical_rigid_body_rot"],
                                               hist["historical_rigid_body_vel"], hist["historical_rigid_body_ang_vel"])
    o2 = amp_local.compute_amp_local_obs_from_state(**c2, **h2, key_body_ids=KEYS, num_frames=2)
    assert torch.allclose(o, o2, atol=1e-5)


@pytest.fixture(scope="module")
def motion_lib():
    if not pathlib.Path(AMASS).is_file():
        pytest.skip(f"AMASS pack {AMASS} not found")
    from protomotions.components.motion_lib import MotionLib, MotionLibConfig
    return MotionLib(MotionLibConfig(motion_file=AMASS), device="cpu")


def test_agent_expert_parity_on_motion_frames(motion_lib):
    """Agent-side function on a state history filled from the motion (as BaseEnv._reset_state_history does on a reference
    reset: index 0 = t, index k = t - k dt) equals the expert-side function at the same (motion, time)."""
    dt, h = 1.0 / 30.0, 8
    n = 12
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, motion_lib.num_motions(), (n,), generator=g)
    times = motion_lib.motion_lengths[ids] * (0.1 + 0.8 * torch.rand(n, generator=g))
    expert = amp_local.compute_amp_local_obs_from_motion_lib(motion_lib, ids, times, dt=dt, key_body_ids=KEYS, num_frames=2,
                                                             num_state_history_steps=8)
    states = [motion_lib.get_motion_state(ids, (times - k * dt).clamp(min=0.0)) for k in range(h + 1)]
    stack = lambda f: torch.stack([getattr(s, f) for s in states[1:]], dim=1)
    s0 = states[0]
    agent = amp_local.compute_amp_local_obs_from_state(
        rigid_body_pos=s0.rigid_body_pos, rigid_body_rot=s0.rigid_body_rot, rigid_body_vel=s0.rigid_body_vel,
        rigid_body_ang_vel=s0.rigid_body_ang_vel, dof_pos=s0.dof_pos, dof_vel=s0.dof_vel, ground_heights=torch.zeros(n),
        historical_rigid_body_pos=stack("rigid_body_pos"), historical_rigid_body_rot=stack("rigid_body_rot"),
        historical_rigid_body_vel=stack("rigid_body_vel"), historical_rigid_body_ang_vel=stack("rigid_body_ang_vel"),
        historical_dof_pos=stack("dof_pos"), historical_dof_vel=stack("dof_vel"), historical_ground_heights=torch.zeros(n, h),
        key_body_ids=KEYS, num_frames=2)
    assert expert.shape == agent.shape == (n, 292)
    assert torch.equal(expert, agent)
    assert torch.isfinite(expert).all()
    assert (expert[:, :146] - expert[:, 146:]).abs().max() > 1e-4                      # the two frames differ
    # dof_vel of the pack is consistent with the change of dof_pos over one control step (same units: rad, rad/s)
    fd = (expert[:, 13:72] - expert[:, 146 + 13:146 + 72]) / dt
    vel = 0.5 * (expert[:, 72:131] + expert[:, 146 + 72:146 + 131])
    assert ((fd - vel).abs().median() / vel.abs().median()) < 0.25


def test_key_bodies_of_human_model_v5():
    names = ['Pelvis', 'L_Hip', 'L_Knee', 'L_Talus', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee', 'R_Talus', 'R_Ankle', 'R_Toe', 'Torso',
             'Spine', 'Chest', 'Neck', 'Head', 'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder',
             'R_Elbow', 'R_Wrist', 'R_Hand']
    assert amp_local.key_body_ids_from_names(names) == KEYS
    with pytest.raises(ValueError):
        amp_local.key_body_ids_from_names(names[:10])


# ------------------------------------------------------------------- 4. review follow-up: option without joint velocities
def test_local_obs_without_dof_vel():
    cur, hist = _rand_state()
    full = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, num_frames=2)
    nv = amp_local.compute_amp_local_obs_from_state(**cur, **hist, key_body_ids=KEYS, num_frames=2, include_dof_vel=False)
    assert amp_local.amp_local_frame_dim(59, 5, include_dof_vel=False) == 87 and nv.shape == (6, 174)
    drop = lambda f: torch.cat([f[:, :72], f[:, 131:]], -1)                  # full frame minus its 59 dof_vel columns
    assert torch.equal(nv, torch.cat([drop(full[:, :146]), drop(full[:, 146:])], -1))


def test_agent_expert_parity_without_dof_vel(motion_lib):
    dt, n = 1.0 / 30.0, 8
    g = torch.Generator().manual_seed(9)
    ids = torch.randint(0, motion_lib.num_motions(), (n,), generator=g)
    times = motion_lib.motion_lengths[ids] * (0.1 + 0.8 * torch.rand(n, generator=g))
    e = amp_local.compute_amp_local_obs_from_motion_lib(motion_lib, ids, times, dt=dt, key_body_ids=KEYS, include_dof_vel=False)
    s0, s1 = motion_lib.get_motion_state(ids, times), motion_lib.get_motion_state(ids, (times - dt).clamp(min=0.0))
    h = lambda f: getattr(s1, f).unsqueeze(1)
    a = amp_local.compute_amp_local_obs_from_state(
        rigid_body_pos=s0.rigid_body_pos, rigid_body_rot=s0.rigid_body_rot, rigid_body_vel=s0.rigid_body_vel,
        rigid_body_ang_vel=s0.rigid_body_ang_vel, dof_pos=s0.dof_pos, dof_vel=s0.dof_vel, ground_heights=torch.zeros(n),
        historical_rigid_body_pos=h("rigid_body_pos"), historical_rigid_body_rot=h("rigid_body_rot"),
        historical_rigid_body_vel=h("rigid_body_vel"), historical_rigid_body_ang_vel=h("rigid_body_ang_vel"),
        historical_dof_pos=h("dof_pos"), historical_dof_vel=h("dof_vel"), historical_ground_heights=torch.zeros(n, 1),
        key_body_ids=KEYS, include_dof_vel=False)
    assert e.shape == (n, 174) and torch.equal(a, e)
