"""CPU tests of the force signal of the leg outputs (agents/amp/force_stream.py) and of the fourth curve (arm abduction) of the head and arm term (2026-12-28)."""
import hashlib
import json
from pathlib import Path
import types

import numpy as np
import pytest
import torch

import protomotions
from protomotions.agents.amp.agent import AMP
from protomotions.agents.amp.force_stream import ForceStreamAMP, ForceStreamConfig
from protomotions.agents.utils.data import ExperienceBuffer
from protomotions.envs.control.human_target_headarm import HA_CH, HA_CH4
from protomotions.tests import test_split_stream as ts
from protomotions.tests.test_ppo_residual import OUT, build, clean_env, mean, obs, on, parent  # noqa: F401

U = ts.U
R = [i for i in range(OUT) if i not in U]


def _agent(monkeypatch, n=256, T=16, warm=1, gain=0.5, task=lambda self: torch.zeros(self.experience_buffer.num_steps, self.experience_buffer.num_envs)):
    """ForceStreamAMP on the small networks of test_split_stream; the normalisation of pre_process_dataset is written out here as PPO does it."""
    s = ts._agent(monkeypatch, n=n, T=T, warm=warm)
    a = object.__new__(ForceStreamAMP)
    a.__dict__.update({k: v for k, v in s.__dict__.items() if not k.startswith("_us")})
    a.experience_buffer = ExperienceBuffer(n, T, "cpu")
    a.config.force_stream = ForceStreamConfig(terms={"f": 2.0}, gain=gain, warmup_epochs=warm)
    a.config.advantage_normalization = types.SimpleNamespace(enabled=True, use_ema=True, shift_mean=True, min_std=0.02, clamp_range=4.0, ema_alpha=0.05)
    a.config.amp_parameters = types.SimpleNamespace(advantage_stream_balance=True, discriminator_reward_w=0.4)
    a.config.task_reward_w = 0.6
    a.env.config.reward_components["f"] = 0
    a.adv_mean_ema, a.adv_std_ema = torch.tensor(1.5), torch.tensor(3.0)
    monkeypatch.setattr(AMP, "balance_amp_advantage", lambda self, t, d, m=None: (d, {}))

    def comp(self):
        t = task(self) * 0.6
        return {"advantages": t + self.balance_amp_advantage(t, self._disc)[0]}

    def pre(self):
        x = self.compute_advantages()["advantages"]
        self.experience_buffer.batch_update_data("advantages", ((x - self.adv_mean_ema) / self.adv_std_ema.clamp_min(0.02)).clamp(-4, 4))
        self.adv_mean_ema, self.adv_std_ema = 0.95 * self.adv_mean_ema + 0.05 * x.mean(), 0.95 * self.adv_std_ema + 0.05 * x.std()
        self._adv_norm_log = {}
    monkeypatch.setattr(AMP, "compute_advantages", comp)
    monkeypatch.setattr(AMP, "pre_process_dataset", pre)
    a._disc = torch.zeros(T, n)
    a.register_algorithm_experience_buffer_keys()
    return a


def _epoch(a, seed, force, upper=lambda act: torch.zeros(len(act))):
    b = a.experience_buffer
    for t in range(b.num_steps):
        o = obs(100 * seed + t, b.num_envs)
        with torch.no_grad(): td = a.model._actor(o.clone())
        a.collect_rollout_step(o, t)
        done = torch.zeros(b.num_envs); done[0] = float(t == 3)
        x = upper(td["action"])
        a.record_rollout_step(obs(100 * seed + t + 1, b.num_envs), td["action"], x, done, done.bool(), None, {"raw_r/x": x, "raw_r/y": torch.ones_like(x), "raw_r/f": force(td["action"])}, t)
        for k, v in dict(value=torch.zeros(b.num_envs, 1), action=td["action"], mean_action=td["mean_action"], a=o["a"], b=o["b"], advantages=torch.zeros(b.num_envs), dones=done).items(): b.update_data(k, t, v)
    a.pre_process_dataset(); d = b.make_dict()
    return a.perform_optimization_step(d, 0), d


def test_gain_zero_and_warm_up_keep_the_main_advantage(monkeypatch):
    noise = lambda self: 5 * torch.randn(16, 256, generator=torch.Generator().manual_seed(1)) + 2
    out = []
    for gain, warm in ((0.0, 0), (0.5, 99), (0.5, 0)):
        torch.manual_seed(0); a = _agent(monkeypatch, gain=gain, warm=warm, task=noise)
        a._disc = 3 * torch.randn(16, 256, generator=torch.Generator().manual_seed(2))
        torch.manual_seed(4); _, d = _epoch(a, 1, lambda act: act[:, R[0]])
        t = 0.6 * noise(a); want = ((t + a._disc - 1.5) / 3.0).clamp(-4, 4)
        out.append((a, d, want))
    for a, d, want in out[:2]:
        assert torch.allclose(a.experience_buffer.advantages, want, atol=1e-5)
    a, d, want = out[2]
    got = a.experience_buffer.advantages
    assert (got - want).abs().max() > 0.1 and a._fs_log["force_stream/on"] == 1
    free = got.abs() < 3.999                                                           # not clamped: the task part of the new advantage has the old size, the AMP part is untouched
    part = (got * 3.0 + 1.5 - a._disc)
    assert abs(float(AMP.robust_scale(part[free]) / AMP.robust_scale(0.6 * noise(a)[free])) - 1) < 0.05
    assert a._us_log["split_stream/on"] == 1 and torch.allclose(out[0][0].experience_buffer.upper_advantages, a.experience_buffer.upper_advantages, atol=1e-5)      # the head and arm outputs do not see it


def test_force_moves_the_leg_outputs_only_through_its_signal(monkeypatch):
    a = _agent(monkeypatch); w0 = a._us_last.weight.detach().clone(); f = lambda act: act[:, R[1]]
    _epoch(a, 1, f)
    assert torch.equal(a._us_last.weight[U], w0[U]) and a._fs_log["force_stream/on"] == 0
    a.adv_mean_ema, a.adv_std_ema = torch.tensor(0.0), torch.tensor(1.0)
    task = torch.randn(16, 256)
    monkeypatch.setattr(AMP, "compute_advantages", lambda self: {"advantages": task + self.balance_amp_advantage(task, self._disc)[0]})   # a task advantage without information
    o = obs(77); m0 = mean(a.model, o)
    for e in range(2, 40): log, _ = _epoch(a, e, f)
    d = (mean(a.model, o) - m0).mean(0)
    assert a._fs_log["force_stream/on"] == 1 and float(d[R[1]]) > 0.02 and float(d[R[1]]) > 2 * float(d[[i for i in R if i != R[1]]].abs().max())
    assert np.isfinite([float(x) for x in log.values()]).all() and "losses/force_critic_loss" in log and "losses/upper_critic_loss" in log
    assert abs(a._fs_log["force_stream/value_mean"] - a._fs_log["force_stream/return_mean"]) < 0.3 * abs(a._fs_log["force_stream/return_mean"]) + 0.1


def test_critics_are_saved_and_a_foreign_one_is_not_used(monkeypatch):
    a = _agent(monkeypatch)
    for e in (1, 2): _epoch(a, e, lambda act: act[:, R[0]])
    st, o = a.get_state_dict({}), obs(5)
    same = _agent(monkeypatch); same.load_parameters(st); same.experience_buffer = ExperienceBuffer(256, 16, "cpu"); same.register_algorithm_experience_buffer_keys()
    assert torch.allclose(same._stream_value(same._fs_critic, o), a._stream_value(a._fs_critic, o)) and same._fs_epochs == a._fs_epochs == 2 and same._us_epochs == 2
    old = {"upper_critic": {k: v for k, v in st["upper_critic"].items() if k != "key"}}          # the parent's checkpoint: head and arm critic without a key, no force critic
    b = _agent(monkeypatch); b.load_parameters(old); b.experience_buffer = ExperienceBuffer(256, 16, "cpu"); b.register_algorithm_experience_buffer_keys()
    assert b._us_epochs == 0 and b._fs_epochs == 0 and b._us_value(o).abs().max() == 0


# ---------------------------------------------------------------- residual runs (2026-12-29): which outputs may move
def _resid_agent(monkeypatch, f0, widx, stale=True):
    """agent on the frozen policy f0; stale: the optimizer goes on with averages of earlier gradients, as with KEEP_STATE=1."""
    on(monkeypatch, str(f0), WIDX=widx); st = torch.load(f0, weights_only=False)["model"]
    monkeypatch.setattr(ts, "build", lambda: build({k: v.clone() for k, v in st.items()}))
    real, w = ForceStreamAMP._us_setup, {}

    def setup(self):                                                                          # what loading the parent's state leaves behind, before the fit starts
        w.update({k: v.clone() for k, v in self.model.state_dict().items()})
        if stale:
            for p_ in self.model._actor.mu.parameters(): p_.grad = 0.1 * torch.randn_like(p_)
            self.actor_opt.step(); self.actor_opt.zero_grad(); self.model.load_state_dict(w)
        real(self)
    monkeypatch.setattr(ForceStreamAMP, "_us_setup", setup); a = _agent(monkeypatch); monkeypatch.setattr(ForceStreamAMP, "_us_setup", real)
    return a, w


def test_frozen_legs_no_leg_output_and_no_hidden_layer_moves(monkeypatch, parent, capsys):
    p0, f0, _ = parent; o = obs(77); want = mean(p0, o).detach().clone()
    a, w = _resid_agent(monkeypatch, f0, ",".join(f"{i}:1" for i in U))
    txt = capsys.readouterr().out
    assert txt.count("[force_stream] skipped") == 1 and "every other output is frozen" in txt and not hasattr(a, "_fs_critic") and not hasattr(a.experience_buffer, "force_value")
    assert torch.equal(mean(a.model, o), want)
    noise = lambda self: torch.randn(16, 256); monkeypatch.setattr(AMP, "compute_advantages", lambda self: {"advantages": (lambda t: t + self.balance_amp_advantage(t, self._disc)[0])(noise(self))})
    for e in range(1, 20): log, _ = _epoch(a, e, lambda act: act[:, R[0]], upper=lambda act: act[:, 5])
    m, last = mean(a.model, o), a._us_last
    assert torch.equal(m[:, R], want[:, R]) and float((m - want)[:, 5].mean()) > 0.01                         # no other output moved at all, the reward of output 5 grew
    hidden = [k for k in w if "_actor.mu.mlp" in k and w[k].shape[0] != OUT]; now = a.model.state_dict()
    assert hidden and all(torch.equal(now[k], w[k]) for k in hidden) and all(p_.grad is not None and p_.grad.abs().max() == 0 for p_ in a.model._actor.mu.parameters() if p_ is not last.weight and p_ is not last.bias)      # 0, not none: DDP needs one
    k_ = next(k for k in w if k.endswith("weight") and w[k].dim() == 2 and w[k].shape[0] == OUT); assert torch.equal(now[k_][R], w[k_][R])
    assert last.weight.grad[R].abs().max() == 0 and last.weight.grad[U].abs().sum() > 0
    assert not any("force" in k for k in (*log, *a._adv_norm_log)) and np.isfinite([float(x) for x in log.values()]).all()
    st = a.get_state_dict({}); assert "force_critic" not in st and st["upper_critic"]["key"] == a._stream_keys()[0]
    monkeypatch.setattr(ForceStreamAMP, "_us_hold_rest", lambda self, rest: None); b, w = _resid_agent(monkeypatch, f0, ",".join(f"{i}:1" for i in U))      # why the averages are cleared: with gradient 0 the old ones still move the shared layers
    _epoch(b, 1, lambda act: act[:, R[0]]); assert max(float((b.model.state_dict()[k] - w[k]).abs().max()) for k in hidden) > 0


@pytest.mark.parametrize("open_", [R[:2], R])
def test_open_outputs_only_have_a_gradient(monkeypatch, parent, open_):
    p0, f0, _ = parent; o = obs(77); want = mean(p0, o).detach().clone(); a, _ = _resid_agent(monkeypatch, f0, ",".join(f"{i}:1" for i in sorted(open_ + U)))
    assert not a._fs_skip and a._us_rest_learns
    task = torch.randn(16, 256); monkeypatch.setattr(AMP, "compute_advantages", lambda self: {"advantages": task + self.balance_amp_advantage(task, self._disc)[0]})
    for e in range(1, 5): log, _ = _epoch(a, e, lambda act: act[:, open_[0]], upper=lambda act: act[:, 5])
    g, shut = a._us_last.weight.grad, [i for i in R if i not in open_]
    assert (g[open_ + U].abs().amax(1) > 0).all() and (not shut or (g[shut].abs().max() == 0 and torch.equal(mean(a.model, o)[:, shut], want[:, shut]))) and "losses/force_critic_loss" in log


# ---------------------------------------------------------------- fourth curve
ABD = "robot_configs/human_model/human_model_v5_4/headarm_curve_targets_abd.json"
RAW = (Path(protomotions.__file__).resolve().parent / ABD).read_bytes(); D = json.loads(RAW)


def _term(monkeypatch, v):
    monkeypatch.setattr(ts, "FILE", ABD); monkeypatch.setattr(ts, "RAW", RAW)
    return ts._term(v)


def _z(s, i, abd=0.0, swing=1.0):
    m, sh = np.array(D["mean"][i]), np.array(D["shape"][i]); s._u_now = torch.zeros(1, 2, 9); out = []
    for k in range(200):
        pc = (k % 100, (k + 50) % 100); s._p = torch.tensor([pc])
        for l, p in enumerate(pc):
            s._u_now[:, l, 6], s._u_now[:, l, 8], s._u_now[:, l, 7] = m[1] + sh[1, p], m[2] + sh[2, p], m[3] + swing * sh[3, p] + (abd if l == 0 else 0.0)
        s._upper_curve_accumulate(torch.tensor([[pc[0] == 0, pc[1] == 0]]), torch.tensor([[k >= 100] * 2]), torch.full((1,), float(0.5 * (sh[0, pc[1]] - sh[0, pc[0]]))))
        if k > 155: out.append(torch.stack([x.abs() for x in s.upper_curve_z()]))
    return torch.stack(out).mean(0)[:, 0]                                             # [abs / shape, leg, channel]


@pytest.mark.parametrize("i,v", [(1, 1.0), (2, 1.4)])
def test_abduction_is_the_fourth_curve(monkeypatch, i, v):
    assert tuple(D["channels"]) == HA_CH4 and tuple(ts.D["channels"]) == HA_CH and all([x[:3] for x in D[k]] == ts.D[k] for k in ("mean", "sd_mean", "shape", "sd_shape"))
    s = _term(monkeypatch, [v]); assert s._ha_now.shape[-1] == 4 and _z(s, i).max() < 0.6
    z = _z(_term(monkeypatch, [v]), i, abd=13.0)                                       # the left arm held 13 deg further out: the level part of the left side only
    assert z[0, 0, 3] > 2 and z[0, 1, 3] < 0.6 and z[1, :, 3].max() < 0.6 and z[:, :, :3].max() < 0.6
