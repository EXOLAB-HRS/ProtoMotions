"""CPU tests of the arm and neck judge (agents/amp/upper_style.py, envs/obs/upper_style.py; 2026-12-29)."""
import math
import types

import pytest
import torch

from protomotions.agents.amp import upper_style as us
from protomotions.agents.amp.agent import AMP
from protomotions.agents.utils.data import ExperienceBuffer
from protomotions.envs.obs import upper_style as uo
from protomotions.tests import test_force_stream as tf
from protomotions.tests import test_split_stream as ts
from protomotions.tests.test_ppo_residual import OUT, clean_env, obs  # noqa: F401

BODIES = ["Pelvis", "Chest", "Neck", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist"]
DOFS = ["L_Hip_y", "R_Hip_y", "Neck_y"]
ST = uo.upper_style_ids(BODIES, DOFS)


def _rot(axis, deg, n=3):
    a = math.radians(deg) / 2
    v = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
    return torch.tensor([v[0] * math.sin(a), v[1] * math.sin(a), v[2] * math.sin(a), math.cos(a)]).expand(n, 4)


def _state(changed=(), rot=None, n=3):
    r = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(n, len(BODIES), 1)
    for b in changed:
        r[:, BODIES.index(b)] = rot
    return r


def _obs(r, q=None, hist=None):
    q = torch.zeros(len(r), 3) if q is None else q
    h = r[:, None].repeat(1, 8, 1, 1) if hist is None else hist
    return uo.compute_upper_style_obs_from_state(r, q, h, q[:, None].repeat(1, 8, 1), **ST)


def test_obs_separates_neck_and_head_and_ignores_the_legs_and_the_heading():
    base = _obs(_state())
    assert base.shape == (3, uo.upper_style_dim(ST["chains"], ST["frame_steps"])) == (3, 150)
    bent = _obs(_state(["Neck"], _rot("y", 30)))                               # neck 30 deg forward, head upright: chest -> head unchanged, both chains of the judge change
    d = (bent - base).reshape(3, 3, 50)[0, 0]
    assert d[:6].abs().max() > 0.4 and d[6:12].abs().max() > 0.4 and d[12:].abs().max() < 1e-6
    turned = torch.stack([uo.rotations.quat_mul(_rot("z", 70), _state(["Neck"], _rot("y", 30))[:, b], True) for b in range(len(BODIES))], 1)      # the whole body turned: nothing changes
    assert torch.allclose(_obs(turned), bent, atol=1e-5)
    q = torch.zeros(3, 3); q[:, 0], q[:, 1] = 0.4, -0.2
    assert torch.allclose(_obs(_state(), q)[:, 49], torch.tensor(0.6)) and torch.allclose(_obs(_state(["Pelvis"], _rot("z", 10)))[:, 48], torch.tensor(-math.radians(10)), atol=1e-5)


def test_policy_and_people_are_described_the_same_way():
    """the motion library at t - k dt gives what the state history gives; the frame order is k = 0, 4, 8"""
    rot = lambda t: torch.stack([_state(["Neck", "Head"], _rot("y", 100 * float(x), 1)[0], 1)[0] for x in t])
    lib = types.SimpleNamespace(get_motion_state=lambda ids, t: types.SimpleNamespace(rigid_body_rot=rot(t), dof_pos=torch.stack([t, 0 * t, 0 * t], -1)))
    dt, t0 = 1 / 30, torch.tensor([0.5, 0.9])
    people = uo.compute_upper_style_obs_from_motion_lib(lib, torch.zeros(2, dtype=torch.long), t0, dt, **ST)
    hist = torch.stack([rot(t0 - k * dt) for k in range(1, 9)], 1); q = lambda t: torch.stack([t, 0 * t, 0 * t], -1)
    policy = uo.compute_upper_style_obs_from_state(rot(t0), q(t0), hist, torch.stack([q(t0 - k * dt) for k in range(1, 9)], 1), **ST)
    assert torch.allclose(people, policy, atol=1e-6)
    assert not torch.allclose(people[:, :50], people[:, 50:100], atol=1e-3)


def test_reward_keeps_a_slope_when_far_away_and_judge_learns():
    d = torch.tensor([-1.0, 0.0, 1.0, 3.0]); assert us.style_reward(d).tolist() == [0.25, 0.5, 0.75, 1.0]
    torch.manual_seed(0); j = us.make_judge(4, (32, 16)); opt = torch.optim.Adam(j.parameters(), 1e-3)
    for _ in range(400):
        loss, dp, da, g = us.judge_loss(j, torch.randn(256, 4), torch.randn(256, 4) + 1.5, 1.0, 0.0)
        opt.zero_grad(); loss.backward(); opt.step()
    assert dp.mean() > 0.2 > -0.2 > da.mean() and torch.isfinite(g)
    x = torch.linspace(0, 1.5, 4)[:, None].repeat(1, 4); assert bool((us.style_reward(j(x)[:, 0]).diff() < 0).all())        # nearer to people = more reward


def test_mix_share():
    t, s = torch.randn(16, 256) * 5 + 3, torch.randn(16, 256) * 0.01
    for w in (0.0, 0.7, 1.0):
        m = us.mix_advantages(t, s, w); c = lambda a: torch.corrcoef(torch.stack([m.flatten(), (a - a.mean(1, keepdim=True)).flatten()]))[0, 1].item()
        n = math.hypot(w, 1 - w); assert abs(c(s) - w / n) < 0.05 and abs(c(t) - (1 - w) / n) < 0.05 and abs(m.std().item() - n) < 0.05


def _agent(monkeypatch, share, warm=1, n=128, T=8):
    f = tf._agent(monkeypatch, n=n, T=T, warm=warm)
    a = object.__new__(us.UpperStyleAMP)
    a.__dict__.update({k: v for k, v in f.__dict__.items() if not k.startswith(("_us", "_fs"))})
    a.experience_buffer = ExperienceBuffer(n, T, "cpu")
    a.config.upper_style = us.UpperStyleConfig(obs_key="style", mask_key="walk", static=dict(chains=[[0, 1]]), share=share, warmup_epochs=warm, batch_size=64, replay_size=512, lr=1e-3, hidden=(32,))
    monkeypatch.setattr(us, "ExpertSpeedSampler", lambda *x: None)
    a.motion_lib = a.motion_manager = None
    monkeypatch.setattr(us.UpperStyleAMP, "_ua_people", lambda self, k: torch.randn(k, 3) * 0.1)
    a.register_algorithm_experience_buffer_keys()
    for k, s in (("style", (3,)), ("walk", (1,))): a.experience_buffer.register_key(k, shape=s)
    return a


def test_agent_epoch(monkeypatch, clean_env):                                     # noqa: F811
    a = _agent(monkeypatch, share=1.0)
    b = a.experience_buffer
    U = ts.U
    for ep in range(2):
        for t in range(b.num_steps):
            o = obs(100 * ep + t, b.num_envs)
            with torch.no_grad(): act = a.model._actor(o.clone())["action"]
            walk = (torch.arange(b.num_envs) % 4 != 0).float()[:, None]
            x = torch.randn(b.num_envs, 3) * 0.1; x[:, 0] += act[:, U[0]]                                      # the judge sees one of the head and arm outputs
            nx = o.clone(); nx["style"], nx["walk"] = x, walk
            b.update_data("style", t, x); b.update_data("walk", t, walk)
            for k in ("action", "mean_action"):
                if hasattr(b, k): b.update_data(k, t, act)
            a.collect_rollout_step(o, t)
            z = torch.zeros(b.num_envs)
            b.update_data("dones", t, z.long())
            a.record_rollout_step(nx, act, z, z, z, [], {f"raw_r/{k}": torch.randn(b.num_envs) for k in (*a.config.split_stream.terms, *a.config.force_stream.terms)}, t)
        r = b.style_rewards[-1]; assert torch.allclose(r[::4], r[torch.arange(b.num_envs) % 4 != 0].mean(), atol=1e-6)      # standing: the mean of the walking ones
        a.pre_process_dataset()
        assert a._adv_norm_log["upper_style/on"] == float(ep >= 1) and a._ua_stored == min(512, (ep + 1) * 96 * b.num_steps)
        for _ in range(5):
            a._ua_judge_step({"style": b.style.flatten(0, 1), "walk": b.walk.flatten(0, 1)})
    g = b.upper_advantages; assert torch.isfinite(g).all() and g.std() > 0.5
    saved = a.__dict__; st = {"upper_style": None}
    monkeypatch.setattr(us.ForceStreamAMP, "get_state_dict", lambda self, s: s); monkeypatch.setattr(us.ForceStreamAMP, "load_parameters", lambda self, s: None)
    st = a.get_state_dict({}); c = _agent(monkeypatch, share=1.0); c.load_parameters(st); assert c._ua_saved is not None
    c.config.upper_style.noise = 0.1; c.load_parameters(st); assert c._ua_saved is None                       # another judge: not loaded


def test_without_trunk_rotation():
    """trunk_twist=False: the same numbers without the pelvis-chest angle of each frame, for the policy and for people, and no reaction to a chest that only turns together with everything above it"""
    st = uo.upper_style_ids(BODIES, DOFS, trunk_twist=False)
    assert st == dict(ST, trunk=[]) and uo.upper_style_dim(st["chains"], st["frame_steps"], st["trunk"]) == 147
    torch.manual_seed(3)
    q = torch.nn.functional.normalize(torch.randn(3, len(BODIES), 4), dim=-1); d = torch.randn(3, len(DOFS))
    full, less = uo._frame(q, d, ST["chains"], ST["trunk"], ST["hips"]), uo._frame(q, d, st["chains"], st["trunk"], st["hips"])
    assert full.shape[1] == 50 and less.shape[1] == 49
    assert torch.equal(torch.cat([full[:, :-2], full[:, -1:]], 1), less)


# ---------------------------------------------------------------------------------------- 2026-12-30 round 2 options
def _yaw(rel):
    a = 2.0 * torch.atan2(rel[:, 2], rel[:, 3]); return torch.atan2(a.sin(), a.cos())


def test_scale_twist():
    from protomotions.envs.obs.amp_local import scale_twist
    from protomotions.utils.rotations import quat_mul, quat_rotate, quat_conjugate
    torch.manual_seed(1)
    swing = quat_mul(_rot("x", 9), _rot("y", 14), True); swing = quat_mul(swing, quat_conjugate(torch.nn.functional.normalize(swing * torch.tensor([0.0, 0, 1, 1]), dim=-1), True), True)      # a rotation without turn about z
    for deg in (-23.0, 0.0, 12.0, 170.0):
        q = quat_mul(swing, _rot("z", deg), True)
        for sign in (1, -1):
            out = scale_twist(sign * q, 0.55, True)
            assert torch.allclose(_yaw(out), torch.full((3,), math.radians(0.55 * deg)), atol=1e-5)
            z = torch.tensor([[0.0, 0, 1]]).expand(3, 3); assert torch.allclose(quat_rotate(out, z, True), quat_rotate(q, z, True), atol=1e-5)      # the lean stays
        assert torch.allclose(scale_twist(q, 1.0, True), q, atol=1e-6)


def test_twist_scale_moves_only_the_trunk_turn():
    torch.manual_seed(3)
    q = torch.nn.functional.normalize(torch.randn(3, len(BODIES), 4) * torch.tensor([0.1, 0.1, 0.2, 1.0]), dim=-1); d = torch.randn(3, len(DOFS))
    a, b = (uo._frame(q, d, ST["chains"], ST["trunk"], ST["hips"], (), s) for s in (1.0, 0.55))
    assert torch.allclose(b[:, 48], 0.55 * a[:, 48], atol=1e-5) and torch.equal(torch.cat([a[:, :48], a[:, 49:]], 1), torch.cat([b[:, :48], b[:, 49:]], 1))


def test_whole_body():
    bodies = BODIES + ["L_Hip", "R_Hip", "L_Knee", "R_Knee", "L_Ankle", "R_Ankle"]
    st = uo.upper_style_ids(bodies, DOFS, whole_body=True); n = uo.upper_style_dim(st["chains"], st["frame_steps"], st["trunk"], st["tilt"])
    assert n == 3 * (6 * 15 + 2 + 3) and uo.upper_style_ids(bodies, DOFS) == uo.upper_style_ids(bodies, DOFS, whole_body=False) and "tilt" not in ST
    from protomotions.utils.rotations import quat_mul
    torch.manual_seed(4); q = torch.nn.functional.normalize(torch.randn(3, len(bodies), 4), dim=-1); d = torch.zeros(3, 3)
    f = lambda q, s=1.0: uo._frame(q, d, st["chains"], st["trunk"], st["hips"], st["tilt"], s)
    base = f(q); assert base.shape[1] * 3 == n
    turned = torch.stack([quat_mul(_rot("z", 50), q[:, b], True) for b in range(len(bodies))], 1); assert torch.allclose(f(turned), base, atol=1e-5)      # heading does not matter
    lean = torch.stack([quat_mul(_rot("x", 10), q[:, b], True) for b in range(len(bodies))], 1); e = (f(lean) - base).abs(); assert e[:, :-3].max() < 1e-5 < 0.05 < e[:, -3:].max()      # the whole body tilts: only the tilt entry
    knee = q.clone(); knee[:, bodies.index("L_Ankle")] = quat_mul(knee[:, bodies.index("L_Ankle")], _rot("y", 20), True); e = (f(knee) - base).abs().amax(0)
    c = st["chains"].index([bodies.index("L_Knee"), bodies.index("L_Ankle")]); assert e[6 * c:6 * c + 6].max() > 0.1 and (e > 0).sum() == (e[6 * c:6 * c + 6] > 0).sum()
    e = (f(q, 0.55) - base).abs().amax(0); c = st["chains"].index([bodies.index("Pelvis"), bodies.index("Chest")]); m = torch.zeros_like(e, dtype=bool); m[6 * c:6 * c + 6] = True; m[90] = True
    assert e[m].max() > 1e-3 and e[~m].max() == 0


def _roll(a, terms, ep, stand=0):
    b = a.experience_buffer
    for t in range(b.num_steps):
        o = obs(100 * ep + t, b.num_envs)
        with torch.no_grad(): act = a.model._actor(o.clone())["action"]
        nx = o.clone(); nx["style"], nx["walk"] = torch.randn(b.num_envs, 3), ((torch.arange(b.num_envs) % stand != 0) if stand else torch.ones(b.num_envs)).float()[:, None]; z = torch.zeros(b.num_envs)
        b.update_data("style", t, nx["style"]); b.update_data("walk", t, nx["walk"])
        a.collect_rollout_step(o, t); b.update_data("dones", t, z.long())
        a.record_rollout_step(nx, act, z, z, z, [], {f"raw_r/{k}": torch.randn(b.num_envs) for k in terms}, t)
    a.pre_process_dataset()


def test_trunk_signal_and_main_share(monkeypatch, clean_env):                     # noqa: F811
    """the trunk outputs' advantage comes from their own terms; the last-layer rows of each group move only by that group's advantage; main_share mixes the judge into the main advantage"""
    U = list(ts.U); term = next(iter(tf._agent(monkeypatch).config.split_stream.terms))
    a = _agent(monkeypatch, share=0.7, warm=0); c = a.config.upper_style; terms = (*a.config.split_stream.terms, *a.config.force_stream.terms)
    c.trunk_idx, c.trunk_terms = (U[0],), {term: 2.0}
    a.experience_buffer = ExperienceBuffer(a.experience_buffer.num_envs, a.experience_buffer.num_steps, "cpu"); a.register_algorithm_experience_buffer_keys()
    for k, s in (("style", (3,)), ("walk", (1,))): a.experience_buffer.register_key(k, shape=s)
    _roll(a, terms, 0); b = a.experience_buffer
    want = a.config.split_stream.gain * (a._ut_g / a._ut_g.std()).clamp(-4, 4) + a.config.split_stream.main_mix * a._ua_main
    assert torch.allclose(b.trunk_advantages, want, atol=1e-5) and b.trunk_advantages.std() > 0.5
    assert torch.allclose(b.trunk_rewards.std(), torch.tensor(2.0), atol=0.3)
    last, w = a._us_last, {}
    for name in ("upper_advantages", "trunk_advantages", "advantages"):
        n = 64; o = obs(5, n); td = {k: v for k, v in o.items()}
        with torch.no_grad(): m = a.model._actor(o.clone())
        td.update(mean_action=m["mean_action"], action=m["mean_action"] + 0.1 * torch.randn_like(m["mean_action"]), **{k: torch.zeros(n) for k in ("upper_advantages", "trunk_advantages", "advantages")}); td[name] = torch.randn(n)
        a.model._actor.zero_grad(set_to_none=True); loss, log = a.actor_step(td); loss.backward(); w[name] = last.weight.grad.abs().sum(1) > 0
        shared = [p for p in a.model._actor.mu.parameters() if p is not last.weight and p is not last.bias and p.grad is not None and p.grad.abs().max() > 0]
        assert bool(shared) == (name == "advantages")
    rows = lambda x: x.nonzero()[:, 0].tolist()
    assert rows(w["trunk_advantages"]) == [U[0]] and set(rows(w["upper_advantages"])) == set(U[1:]) and not set(rows(w["advantages"])) & set(U)
    monkeypatch.setattr(us.ForceStreamAMP, "get_state_dict", lambda self, s: s); monkeypatch.setattr(us.ForceStreamAMP, "load_parameters", lambda self, s: None)
    st = a.get_state_dict({}); a.load_parameters(st); assert a._ut_saved is not None; c.trunk_terms = {term: 3.0}; a.load_parameters(st); assert a._ut_saved is None

    torch.manual_seed(0); a = _agent(monkeypatch, share=0.7, warm=0); a.config.upper_style.main_share = 0.2
    keep = {}; old = us.ForceStreamAMP.pre_process_dataset
    monkeypatch.setattr(us.ForceStreamAMP, "pre_process_dataset", lambda self: (old(self), self.experience_buffer.batch_update_data("advantages", torch.randn_like(self.experience_buffer.advantages) * 0.9), keep.update(A=self.experience_buffer.advantages.clone()))[0])      # A of the test agent is constant: a random one instead
    _roll(a, terms, 0, stand=4); g = a._ua_g - a._ua_g.mean(1, keepdim=True); r, A, new = a.config.advantage_normalization.clamp_range, keep["A"], a.experience_buffer.advantages
    w = (torch.arange(A.shape[1]) % 4 != 0).expand_as(A); assert torch.equal(new[~w], A[~w])                          # standing: unchanged
    mix = 0.8 * A[w] + 0.2 * (g[w] / g[w].std()).clamp(-4, 4); want = (mix * A[w].std() / mix.std()).clamp(-r, r)
    assert torch.allclose(new[w], want, atol=1e-5) and abs(new[w].std() / A[w].std() - 1) < 0.05 and torch.corrcoef(torch.stack([new[w], g[w]]))[0, 1] > torch.corrcoef(torch.stack([A[w], g[w]]))[0, 1] + 0.1
