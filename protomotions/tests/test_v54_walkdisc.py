"""2026-12-23 gv2t walk-only discriminator (amp_parameters.discriminator_mask_key, amp_parameters.expert_min_speed). CPU only.

Run: python -m pytest protomotions/tests/test_v54_walkdisc.py -q -s
1. defaults identical to 052af9e; 2. masked samples touch neither loss, gradients nor normaliser; 3. every sample masked; 4. mask in the
replay buffer; 5. region mean; 6. expert sampling by speed (the real pack; skipped without it).
"""
import importlib.util
import math
import os
import pathlib
import subprocess
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from protomotions.agents.amp.agent import AMP
from protomotions.agents.amp.config import AMPParametersConfig
from protomotions.agents.amp.expert_speed import ExpertSpeedSampler, centred_mean_speed
from protomotions.agents.utils.normalization import RunningMeanStd
from protomotions.agents.utils.replay_buffer import ReplayBuffer
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.motion_manager.config import MotionManagerConfig
from protomotions.envs.motion_manager.motion_manager import MotionManager
from protomotions.envs.obs.amp_local import compute_amp_local_obs_from_motion_lib
from protomotions.tests.test_amp_lsgan_local import _disc, _OneProcess

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE_COMMIT = "052af9e"
AMASS = os.environ.get("V50_MOTION", "/home/ghlee/human-controller/output/261216/e03_amass_pack_v50_r3_nosoft/data/amass_pack_v50_r3_nosoft.pt")
KEY, REGION = "amp_walk_mask", "amp_region"
REF = dict(key_body_ids=[4, 9], num_frames=2, include_dof_vel=False)                      # 2 x (13 + 59 + 6) = 156 columns
needs_pack = pytest.mark.skipif(not pathlib.Path(AMASS).is_file(), reason="AMASS pack not found")


# ----------------------------------------------------------------------------------------------------------------- helpers
def _base_amp():
    try:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:protomotions/agents/amp/agent.py"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        pytest.skip(f"git object {BASE_COMMIT} not available")
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("amp_agent_052af9e", loader=None))
    exec(compile(src, "amp_agent_052af9e.py", "exec"), mod.__dict__)
    return mod.AMP


@pytest.fixture(scope="module")
def pack():
    from protomotions.components.motion_lib import MotionLib, MotionLibConfig
    return MotionLib(MotionLibConfig(motion_file=AMASS), device="cpu")


def _manager(ml):
    return MotionManager(MotionManagerConfig(), num_envs=4, env_dt=1 / 30, device=torch.device("cpu"), motion_lib=ml)


def _agent(cls, disc, params, ml=None, batch=64, replay=500):
    """AMP agent without __init__ (no env / fabric): what process_dataset, get_expert_disc_obs and discriminator_step read."""
    a = cls.__new__(cls)
    a.fabric, a.device = _OneProcess(), torch.device("cpu")
    a.config = NS(amp_parameters=params, batch_size=batch,
                  reference_obs_components={"x": MdpComponent(compute_func=compute_amp_local_obs_from_motion_lib, dynamic_vars={}, static_params=REF)})
    a.discriminator, a.model = disc, NS(_discriminator=disc)
    a.amp_replay_buffer = ReplayBuffer(replay, a.device)
    a._region_key, a._region_mean, a._disc_loss = params.region_weight_key, None, params.discriminator_loss
    a._disc_mask_key, a._expert_speed_sampler = getattr(params, "discriminator_mask_key", None), None
    if ml is not None:
        a.motion_lib, a.motion_manager, a.env = ml, _manager(ml), NS(simulator=NS(dt=1 / 30))
    else:                                                                                 # expert samples do not matter here
        a.get_expert_disc_obs = lambda n: {"x": torch.randn(n, 7)}
    return a


def _step_batch(n=96, n_in=7, seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    u = lambda: torch.rand(n, generator=g)
    return {"action": torch.zeros(n, 3), "agent_x": r(n, n_in), "replay_x": r(n, n_in) + 0.5, "expert_x": r(n, n_in) - 0.5, "region_w_current": u(),
            "region_w_stored": u(), "disc_mask_current": (u() > 0.3).float(), "disc_mask_stored": (u() > 0.4).float()}


def _params(loss="lsgan", region=True, mask=True, **k):
    return AMPParametersConfig(discriminator_batch_size=80, discriminator_grad_penalty=20.0, discriminator_loss=loss,
                               region_weight_key=REGION if region else None, discriminator_mask_key=KEY if mask else None, **k)


def _step(cls, batch, params, train=True, seed=0):
    d = _disc(seed=seed, train=train)
    loss, log = _agent(cls, d, params).discriminator_step({k: v.clone() for k, v in batch.items()})
    loss.backward()
    return loss.detach(), log, [p.grad.clone() for p in d.parameters()], _norm_state(d), d


def _norm_state(d):
    m = next(m for m in d.modules() if isinstance(m, RunningMeanStd))
    return [m.mean.clone(), m.var.clone(), m.count.clone()]


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


CASES = [("bce", False), ("bce", True), ("lsgan", False), ("lsgan", True)]


# ------------------------------------------------------------------------------------------------ 1. defaults = 052af9e
def test_config_defaults_off():
    p = AMPParametersConfig()
    assert p.discriminator_mask_key is None and p.expert_min_speed == 0.0


@pytest.mark.parametrize("loss,region", CASES)
def test_defaults_step_identical_to_base(loss, region):
    base, b, p = _base_amp(), _step_batch(), _params(loss, region, mask=False)
    l0, log0, g0, s0, _ = _step(base, b, p)
    l1, log1, g1, s1, _ = _step(AMP, b, p)
    assert torch.equal(l0, l1) and _same(g0, g1) and _same(s0, s1)
    assert list(log0) == list(log1) and all(torch.equal(log0[k], log1[k]) for k in log0)


@needs_pack
def test_defaults_epochs_identical_to_base(pack):
    """Expert sampling on the real pack, replay, shuffling, 3 epochs x 4 steps with Adam: same numbers and same random state."""
    base, out = _base_amp(), []
    for cls in (base, AMP):
        disc = _disc(n_in=156, train=True)
        with torch.no_grad():
            for q in disc.parameters():
                q.mul_(0.2)
        a = _agent(cls, disc, _params(mask=False), pack)
        opt = torch.optim.Adam(disc.parameters(), lr=1e-3)
        torch.manual_seed(5); np.random.seed(5)
        rec = []
        for _ in range(3):
            x = torch.randn(256, 156)
            e = a.get_expert_disc_obs(64)["x"]
            data = a.process_dataset({"x": x, REGION: torch.rand(256, 2), "action": torch.zeros(256, 1)})
            rec += [e] + [data[i]["expert_x"] for i in range(len(data))]
            for i in range(len(data)):
                loss, _ = a.discriminator_step(data[i])
                opt.zero_grad(); loss.backward(); opt.step()
                rec.append(loss.detach())
        out.append(rec + [q.detach().clone() for q in disc.parameters()] + _norm_state(disc) + [torch.get_rng_state()])
    assert all(torch.isfinite(t).all() for t in out[0]) and _same(*out)


# ---------------------------------------------------------------------------------------------- 2. masked samples have no effect
@pytest.mark.parametrize("loss,region", CASES)
def test_masked_samples_do_nothing(loss, region):
    b, p = _step_batch(), _params(loss, region)
    l0, log0, g0, s0, _ = _step(AMP, b, p)
    c = {k: v.clone() for k, v in b.items()}
    for x, w, m in (("agent_x", "region_w_current", "disc_mask_current"), ("replay_x", "region_w_stored", "disc_mask_stored")):
        off = c[m] <= 0.5
        assert 10 < int(off.sum()) < 90
        c[x][off] = 1e4 * torch.randn(int(off.sum()), 7) + 3e4
        c[w][off] = 1e3
    l1, log1, g1, s1, _ = _step(AMP, c, p)
    assert torch.equal(l0, l1) and _same(g0, g1) and _same(s0, s1)
    moved = {k for k in log0 if not torch.equal(log0[k], log1[k])}
    assert moved <= {"discriminator/agent_acc_stand", "discriminator/agent_logit_stand"} and "discriminator/agent_logit_stand" in moved
    on = int(torch.nonzero(b["disc_mask_current"] > 0.5)[0])                                # one used sample does change them
    c["agent_x"][on] += 1.0
    l2, _, g2, s2, _ = _step(AMP, c, p)
    assert not torch.equal(l0, l2) and not _same(g0, g2) and not _same(s0, s2)
    l3, _, _, s3, _ = _step(AMP, b, _params(loss, region, mask=False))                      # and the mask is not a no-op
    assert not torch.equal(l0, l3) and not _same(s0, s3)


@pytest.mark.parametrize("loss,region", CASES)
def test_masked_loss_formula_normaliser_and_logs(loss, region):
    b, n = _step_batch(), 80                                                              # discriminator_batch_size 80 of 96
    got, log, _, _, d = _step(AMP, b, _params(loss, region), train=False)
    ma, mr = b["disc_mask_current"][:n] > 0.5, b["disc_mask_stored"][:n] > 0.5
    lg = lambda x: d(TensorDict({"x": x}, batch_size=len(x)))["disc_logits"].flatten()
    with torch.no_grad():
        e, a, r, st = lg(b["expert_x"][:n]), lg(b["agent_x"][:n][ma]), lg(b["replay_x"][:n][mr]), lg(b["agent_x"][:n][~ma])
        pos, neg = ((lambda d: (d - 1) ** 2), (lambda d: (d + 1) ** 2)) if loss == "lsgan" else ((lambda d: -torch.nn.functional.logsigmoid(d)), torch.nn.functional.softplus)
        wa, wr = (b["region_w_current"][:n][ma], b["region_w_stored"][:n][mr]) if region else (torch.ones(len(a)), torch.ones(len(r)))
        want = 0.5 * (pos(e).mean() + 0.5 * ((wa * neg(a)).sum() / wa.sum() + (wr * neg(r)).sum() / wr.sum()))
    assert torch.allclose(log["discriminator/class_loss"], want, atol=1e-5)
    L = {k.split("/")[1]: float(v) for k, v in log.items()}
    assert abs(L["agent_acc_walk"] - float((a < 0).float().mean())) < 1e-6 and abs(L["agent_acc_stand"] - float((st < 0).float().mean())) < 1e-6
    assert abs(L["agent_logit_walk"] - float(a.mean())) < 1e-5 and abs(L["agent_logit_stand"] - float(st.mean())) < 1e-5
    assert abs(L["agent_reward_walk"] - float(d.compute_disc_reward(a, loss_type=loss).mean())) < 1e-5
    # normaliser after one training step = expert, used agent, used replay samples recorded one after another
    _, _, _, state, _ = _step(AMP, b, _params(loss, region))
    m = RunningMeanStd(_OneProcess(), shape=(7,), device="cpu")
    for x in (b["expert_x"][:n], b["agent_x"][:n][ma], b["replay_x"][:n][mr]):
        m.record_moments(x)
    assert _same(state, [m.mean, m.var, m.count]) and int(m.count) == 1 + n + int(ma.sum()) + int(mr.sum())


def test_init_sets_the_options_and_refuses_ranks(monkeypatch):
    from protomotions.agents.ppo.agent import PPO

    def init(self, fabric, env, config, root_dir=None):
        self.fabric, self.config, self.device, self.num_envs = fabric, config, "cpu", 4
    monkeypatch.setattr(PPO, "__init__", init)
    make = lambda ranks, **k: AMP(NS(world_size=ranks), None, NS(amp_parameters=AMPParametersConfig(**k), normalize_rewards=False))
    assert make(2)._disc_mask_key is None and make(1, discriminator_mask_key=KEY)._disc_mask_key == KEY
    with pytest.raises(NotImplementedError, match="single process"):
        make(2, discriminator_mask_key=KEY)


def test_logging_leaves_gradients_and_modes(monkeypatch):
    b, p = _step_batch(), _params()
    _, log, g0, s0, d = _step(AMP, b, p)
    assert all(m.training for m in d.modules()) and any(k.endswith("_stand") for k in log)
    monkeypatch.setattr(AMP, "masked_group_log", lambda self, *a: {})
    _, log, g1, s1, _ = _step(AMP, b, p)
    assert _same(g0, g1) and _same(s0, s1) and not any(k.endswith(("_stand", "_walk")) for k in log)


def test_rollout_reward_pass_leaves_the_normaliser():
    d = _disc(train=True)                                                                 # BaseAgent.fit calls eval() before the rollout
    d.eval()
    s = _norm_state(d)
    d(TensorDict({"x": 1e3 * torch.randn(32, 7)}, batch_size=32))
    assert _same(s, _norm_state(d))


# ------------------------------------------------------------------------------------------------------- 3. every sample masked
@pytest.mark.parametrize("loss,region", CASES)
@pytest.mark.parametrize("off", [("current", "stored"), ("current",), ("stored",)])
def test_all_masked_is_finite(loss, region, off):
    b = _step_batch()
    for k in off:
        b[f"disc_mask_{k}"][:] = 0
    l, log, g, s, _ = _step(AMP, b, _params(loss, region))
    assert torch.isfinite(l) and all(torch.isfinite(x).all() for x in g + s) and all(math.isfinite(float(v)) for v in log.values())
    assert any(float(x.abs().max()) > 0 for x in g)                                       # the expert term still trains
    assert ("discriminator/agent_acc_walk" in log) == ("current" not in off) and "discriminator/agent_acc_stand" in log
    b["disc_mask_current"][:] = 1
    assert "discriminator/agent_acc_stand" not in _step(AMP, b, _params(loss, region))[1]


# --------------------------------------------------------------------------------------------- 4. mask in the replay buffer
@pytest.mark.parametrize("shape", [(-1,), (-1, 1)])
def test_mask_travels_with_its_sample(shape):
    a = _agent(AMP, _disc(train=True), _params(discriminator_replay_keep_prob=0.3))
    torch.manual_seed(0)
    for epoch in range(6):                                                                # buffer 500 = full after the second epoch
        m = (torch.rand(256) > 0.4).float()
        x = torch.randn(256, 7)
        x[:, 0], x[:, 1] = m, epoch
        w = torch.stack([x[:, 2].abs(), torch.ones(256)], -1)
        data = a.process_dataset({"x": x, KEY: m.reshape(shape), REGION: w, "action": torch.zeros(256, 1)})
        for i in range(len(data)):
            b = data[i]
            assert torch.equal(b["disc_mask_current"], b["agent_x"][:, 0]) and torch.equal(b["disc_mask_stored"], b["replay_x"][:, 0])
            assert torch.equal(b["region_w_stored"], b["replay_x"][:, 2].abs())
    buf = a.amp_replay_buffer
    s = buf.sample(400)
    assert buf._is_full and torch.equal(s[KEY].flatten(), s["x"][:, 0]) and 0 < float(s[KEY].mean()) < 1 and len(s["x"][:, 1].unique()) >= 3
    a._disc_mask_key = "nope"
    with pytest.raises(KeyError, match="nope"):
        a.process_dataset({"x": x, REGION: w, "action": torch.zeros(256, 1)})
    with pytest.raises(ValueError, match="shape"):
        AMP.flat_mask(torch.zeros(4, 2), KEY)


# ---------------------------------------------------------------------------------------------------- 5. region mean reward
def test_region_mean_takes_the_used_samples():
    r, w = torch.tensor([1.0, 3.0, 100.0, 7.0]), torch.tensor([1.0, 0.6, 1.0, 0.2])
    region, mask = torch.stack([w, torch.ones(4)], -1), torch.tensor([1.0, 1.0, 0.0, 1.0])
    a, b = NS(_region_mean=None), NS(_region_mean=None)
    out = AMP.region_style_reward(a, r, region, mask)
    assert float(a._region_mean) == 2.0 and torch.allclose(out, w * r + (1 - w) * 2.0)
    AMP.region_style_reward(b, r, region)                                                  # without the option: as before
    assert abs(float(b._region_mean) - 104 / 3) < 1e-4


# ----------------------------------------------------------------------------------------------------- 6. expert sampling
def _toy_lib(speeds, dt=0.02):
    n = torch.tensor([len(s) for s in speeds])
    gvs = torch.zeros(int(n.sum()), 2, 3)
    gvs[:, 0, 1], gvs[:, 0, 2], gvs[:, 1, 0] = torch.cat([torch.as_tensor(s, dtype=torch.float32) for s in speeds]), 5.0, 9.0   # vertical / other body: ignored
    return NS(gvs=gvs, motion_num_frames=n, length_starts=n.cumsum(0) - n, motion_dt=torch.full((len(n),), dt), motion_lengths=(n - 1) * dt,
              motion_weights=torch.ones(len(n)), num_motions=lambda: len(n))


def test_toy_clips():
    slow, fast, half = [0.1] * 200, [1.0] * 100, [0.0] * 100 + [1.0] * 100
    ml = _toy_lib([slow, fast, half])
    mm = _manager(ml)
    s = ExpertSpeedSampler(ml, mm, 0.3)
    assert (s.clips, s.clips_kept) == (3, 2) and s.count[:2].tolist() == [0, 99]
    v = centred_mean_speed(ml)[300:]
    assert torch.allclose(v[100], torch.tensor(13 / 25)) and v[80] == 0 and v[199] == 1    # +- 12 frames of 0.02 s, cut at the clip ends
    ids, t = s.sample(50_000)
    assert set(ids.tolist()) == {1, 2} and abs(float((ids == 1).float().mean()) - 0.5) < 0.01
    first = int(torch.nonzero(v >= 0.3)[0])
    assert float(t[ids == 2].min()) >= first * 0.02 and float(t.max()) <= 199 * 0.02
    assert abs(float(t[ids == 2].mean()) - 0.02 * (first + 199) / 2) < 0.02               # uniform over the valid part
    mm.motion_weights[:] = torch.tensor([5.0, 1.0, 3.0])                                  # weights as they are at the call
    mm.excluded_motion_ids = torch.tensor([2])
    assert set(s.sample(1000)[0].tolist()) == {1}
    with pytest.raises(ValueError, match="no clip"):
        ExpertSpeedSampler(ml, _manager(ml), 2.0)


@needs_pack
def test_expert_sampling_on_the_pack(pack):
    ml, mm, thr, N, dt = pack, _manager(pack), 0.3, 200_000, 1 / 30
    a = _agent(AMP, _disc(n_in=156), _params(expert_min_speed=thr), ml)
    n, start, w = ml.motion_num_frames.numpy(), ml.length_starts.numpy(), mm.motion_weights.numpy().astype(np.float64)
    speed = np.linalg.norm(ml.gvs[:, 0, :2].numpy().astype(np.float64), axis=-1)           # reference: brute force per clip and frame
    mean, share = np.zeros(len(speed)), np.zeros(len(n))
    for c in range(len(n)):
        s, h = speed[start[c]:start[c] + n[c]], int(round(0.25 / float(ml.motion_dt[c]) - 0.5 + 1e-3))
        m = np.array([s[max(0, i - h):i + h + 1].mean() for i in range(n[c])])
        mean[start[c]:start[c] + n[c]], share[c] = m, ((m[1:] >= thr) & (m[:-1] >= thr)).mean()
    assert np.abs(mean - centred_mean_speed(ml).numpy()).max() < 1e-5

    torch.manual_seed(0)
    a.get_expert_disc_obs(8)
    smp = a._expert_speed_sampler
    ids, t = smp.sample(N)
    f0, f1, _ = ml._calc_frame_blend_from_id_and_time(ids, t)
    g0, g1 = start[ids] + f0.numpy(), start[ids] + f1.numpy()
    low = min(mean[g0].min(), mean[g1].min())
    assert low >= thr and float(t.min()) >= 0 and (t <= ml.motion_lengths[ids]).all()
    # clip shares = weights (all 56 weighted clips keep a valid part): 5 binomial SD
    p, got = w / w.sum(), np.bincount(ids.numpy(), minlength=len(n)) / N
    assert ((share > 0) >= (w > 0)).all() and smp.clips_kept == smp.clips == 56
    dev = np.abs(got - p) / np.sqrt(np.maximum(p * (1 - p) / N, 1e-12))
    assert dev.max() < 5 and got[w == 0].sum() == 0 and abs(smp.time_share - (p * share).sum()) < 1e-6
    # uniform in the valid part: rank of the drawn interval among the clip's valid ones
    rank = (np.searchsorted(smp.interval.numpy(), g0) - smp.offset.numpy()[ids] + 0.5) / smp.count.numpy()[ids]
    hist = np.histogram(rank, bins=10, range=(0, 1))[0] / N
    assert np.abs(hist - 0.1).max() < 0.005
    ids0 = mm.sample_n_motion_ids(N); t0 = mm.sample_time(ids0)
    v = lambda i, tt: ml.get_motion_state(i, tt).rigid_body_vel[:, 0, :2].norm(dim=-1).numpy()
    v0, v1, vp = v(ids0, t0), v(ids, t), v(ids, (t - dt).clamp(min=0))
    q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    f = lambda x: np.round(np.quantile(x, q), 3).tolist()
    print(f"\npelvis speed (m/s) quantiles {q}: before {f(v0)}, after {f(v1)}, previous frame after {f(vp)}")
    print(f"instantaneous < 0.3 m/s: before {(v0 < 0.3).mean():.4f}, after {(v1 < 0.3).mean():.4f}; lowest centred mean of a sampled frame {low:.4f}; "
          f"time share kept {smp.time_share:.4f}; clip share deviation max {dev.max():.2f} SD; largest clip share {got.max():.4f} (weight {p[got.argmax()]:.4f})")
    assert (v0 < 0.3).mean() > 0.2 and (v1 < 0.3).mean() < 0.03
    e = a.get_expert_disc_obs(64)["x"]
    assert e.shape == (64, 156) and torch.isfinite(e).all()


def test_expert_cadence_condition_fixed_ratio(tmp_path):
    from types import SimpleNamespace
    from protomotions.envs.obs.cadence import compute_cadence_cond_from_motion_lib as f
    lib = SimpleNamespace(length_starts=torch.tensor([0, 4]), motion_num_frames=torch.tensor([4, 3]), motion_dt=torch.tensor([.02, .02]))
    labels = torch.tensor([1., .8, .9, 1.2, .7, 1.1, 1.])
    p = tmp_path / "labels.pt"
    torch.save(dict(labels=labels, pack_frames=7), p)
    ids, times = torch.tensor([0, 1, 0]), torch.tensor([.02, .02, .06])
    assert torch.equal(f(lib, ids, times, 1 / 30, str(p)), torch.tensor([[.8], [1.1], [1.2]]))              # default: the frame's own label
    assert torch.equal(f(lib, ids, times, 1 / 30, str(p), fixed_ratio=1.0), torch.ones(3, 1))
