"""CPU tests of the separate head and arm learning signal (agents/amp/split_stream.py), the longer residual chain and the head and arm curve term (2026-12-27)."""
import copy
import hashlib
import json
from pathlib import Path
import types

import numpy as np
import pytest
import torch
from tensordict import TensorDict

import protomotions
from protomotions.agents.amp.agent import AMP
from protomotions.agents.amp.split_stream import SplitStreamAMP, SplitStreamConfig, split_ppo_loss
from protomotions.agents.common.config import MLPLayerConfig, MLPWithConcatConfig
from protomotions.agents.common.mlp import MLPWithConcat
from protomotions.agents.base_agent.config import OptimizerConfig
from protomotions.agents.utils.data import ExperienceBuffer
from protomotions.envs.control.human_target_headarm import HA_CH, HumanTargetWsGroupUpperFrontalSagittalFocus3KneeForceThoraxEffortUpperVicSteering as S
from protomotions.tests.test_ppo_residual import FABRIC, KEYS, OUT, build, clean_env, mean, obs, on, parent, shake  # noqa: F401

U = [2, 5, 6]


def _loss(w, o, old, act, a, au, clip=0.2):
    last = [m for m in w._actor.mu.modules() if isinstance(m, torch.nn.Linear)][-1]
    f = []
    h = last.register_forward_hook(lambda m, i, out: f.append(i[0]))
    td = w._actor(o.clone()); h.remove()
    std = torch.exp(w._actor.logstd).detach()
    return last, td, split_ppo_loss(td["mean_action"], f[0], last.weight, last.bias, torch.ones(len(U)), old, act, std, a, au, torch.tensor(U), clip)


def _data(w, n=64):
    o = obs(0, n)
    with torch.no_grad():
        old = mean(w, o).clone()
    std = torch.exp(w._actor.logstd).detach()
    torch.manual_seed(0)
    return o, old, old + std * torch.randn_like(old), torch.randn(n), torch.randn(n)


def test_loss_is_ppo_and_gradients_are_split():
    torch.manual_seed(2); w = build(); o, old, act, a, au = _data(w)
    with torch.no_grad():
        for p in w._actor.mu.parameters():
            p.add_(0.002 * torch.randn_like(p))
    last, td, (lr, lu, _, _) = _loss(w, o, old, act, a, au)
    std = torch.exp(w._actor.logstd).detach(); mu = td["mean_action"]; R = [i for i in range(OUT) if i not in U]
    for sel, adv, got in ((R, a, lr), (U, au, lu)):
        d = torch.distributions.Normal(mu, std); d0 = torch.distributions.Normal(old, std)
        ratio = torch.exp((d.log_prob(act) - d0.log_prob(act))[:, sel].sum(-1))
        want = torch.max(-adv * ratio, -adv * ratio.clamp(0.8, 1.2)).mean()
        assert torch.allclose(got, want, atol=1e-5)
    par = list(w._actor.mu.parameters())
    g = torch.autograd.grad(lu, par, retain_graph=True, allow_unused=True)
    for p, x in zip(par, g):
        if p is last.weight or p is last.bias:
            assert (x[U].abs().sum() > 0) and x[R].abs().max() == 0
        else:
            assert x is None or x.abs().max() == 0
    gr = torch.autograd.grad(lr, [last.weight, last.bias, par[0]], retain_graph=True)
    assert gr[0][U].abs().max() == 0 and gr[1][U].abs().max() == 0 and gr[0][R].abs().sum() > 0 and gr[2].abs().sum() > 0
    # the rows U get exactly the gradient plain PPO on p_U gives them
    d = torch.distributions.Normal(td["mean_action"], std); r = torch.exp((d.log_prob(act) - torch.distributions.Normal(old, std).log_prob(act))[:, U].sum(-1))
    plain = torch.autograd.grad(torch.max(-au * r, -au * r.clamp(0.8, 1.2)).mean(), last.weight)[0]
    assert torch.allclose(plain[U], g[[p is last.weight for p in par].index(True)][U], atol=1e-6)


def test_three_level_chain_starts_at_the_parent(parent, tmp_path, monkeypatch):
    p0, f0, h0 = parent
    files, want = [str(f0)], None
    for k, idx in enumerate(("1:1,4:0.3", "1:1,4:1")):                               # two residual runs, one on the other
        on(monkeypatch, files[-1], WIDX=idx, **({"ROOT": ",".join(files[-2::-1])} if k else {}))
        w = build(torch.load(files[-1], weights_only=False)["model"]); shake(w, 5 + k); want = mean(w)
        f = tmp_path / f"r{k}.ckpt"; torch.save({"model": w.state_dict()}, f); files.append(str(f))
    on(monkeypatch, files[-1], WIDX="1:1,2:1,4:1,5:1", ROOT=",".join(files[-2::-1]))
    w = build(torch.load(files[-1], weights_only=False)["model"])
    assert torch.allclose(mean(w), want, atol=1e-6) and len(w._actor.__dict__["_hc_resid"]["chain"]) == 2
    shake(w, 9); d = (mean(w) - want).abs().amax(0)
    assert (d[[1, 2, 4, 5]] > 1e-3).all() and d[[0, 3, 6, 7]].max() < 1e-6
    on(monkeypatch, files[-1], WIDX="1:1", ROOT=files[-2])                            # the last file is missing: refused, not silently another policy
    with pytest.raises((SystemExit, RuntimeError, ValueError, AssertionError, KeyError)):
        mean(build(torch.load(files[-1], weights_only=False)["model"]))


@pytest.mark.parametrize("new", ["1:1,2:1,4:1,5:1,6:1", "1:1,2:1,4:1,5:1,6:1,7:1", "2:1,5:1,6:1,7:1"])
def test_five_level_chain_with_another_output_set_at_each_level(parent, tmp_path, monkeypatch, new):
    """2026-12-29: legs, then legs + some, then all, then a set without the legs on top of it: the run starts exactly at its parent and moves its own outputs only."""
    p0, f0, h0 = parent; files = [str(f0)]; o = obs(3)
    for k, idx in enumerate(("1:1,4:0.3", "1:1,4:1", "1:1,2:1,4:1,5:1", "1:1,2:1,4:1,5:1,6:1")):
        on(monkeypatch, files[-1], WIDX=idx, **({"ROOT": ",".join(files[-2::-1])} if k else {}))
        w = build(torch.load(files[-1], weights_only=False)["model"]); shake(w, 5 + k); want = mean(w, o).detach().clone()
        f = tmp_path / f"r{k}.ckpt"; torch.save({"model": w.state_dict()}, f); files.append(str(f))
    on(monkeypatch, files[-1], WIDX=new, ROOT=",".join(files[-2::-1])); w = build(torch.load(files[-1], weights_only=False)["model"])
    assert torch.equal(mean(w, o), want) and len(w._actor.__dict__["_hc_resid"]["chain"]) == 4
    shake(w, 9); d = (mean(w, o) - want).abs().amax(0); mine = [int(x.split(":")[0]) for x in new.split(",")]
    assert (d[mine] > 1e-3).all() and all(d[i] == 0 for i in range(OUT) if i not in mine)


def _agent(monkeypatch, n=16, T=8, warm=1):
    """SplitStreamAMP with the real networks and buffer; the parent's own rollout / loss methods are replaced by the few lines this class builds on."""
    torch.manual_seed(3); w = build(); mk = lambda: MLPWithConcat(MLPWithConcatConfig(normalize_obs=True, norm_clamp_value=5, num_out=1, layers=[MLPLayerConfig(units=16, activation="relu", use_layer_norm=False)], in_keys=KEYS, out_keys=["value"]))
    critic = mk().eval(); critic(obs(1))
    for m in critic.modules():
        if hasattr(m, "clamp_value"): m.fabric = FABRIC
    a = object.__new__(SplitStreamAMP); w._critic = critic
    a.__dict__.update(model=w, actor=w._actor, fabric=FABRIC, device=torch.device("cpu"), gamma=0.99, tau=0.95, e_clip=0.2, experience_buffer=ExperienceBuffer(n, T, "cpu"),
                      env=types.SimpleNamespace(config=types.SimpleNamespace(reward_components={"x": 0, "y": 0})), actor_opt=torch.optim.Adam(w._actor.mu.parameters(), 1e-3)); a.actor_optimizer = a.actor_opt
    a.config = types.SimpleNamespace(split_stream=SplitStreamConfig(action_idx=tuple(U), terms={"x": 2.0, "y": 0.5}, warmup_epochs=warm), bounds_loss_coef=0.0, clip_critic_loss=True, e_clip=0.2,
                                     adaptive_lr=types.SimpleNamespace(enabled=False), gradient_clip_val=50.0, fail_on_bad_grads=False, check_grad_mag=True, model=types.SimpleNamespace(actor=types.SimpleNamespace(learnable_std=False, num_out=OUT), critic_optimizer=OptimizerConfig(lr=1e-3)))
    def reg(self):
        for k, s in (("value", (1,)), ("action", (OUT,)), ("mean_action", (OUT,)), ("a", (5,)), ("b", (3,)), ("advantages", ()), ("dones", ())): self.experience_buffer.register_key(k, shape=s)
    def opt(self, bd, i):
        loss, log = self.actor_step(bd); self.actor_opt.zero_grad(); loss.backward(); self.actor_opt.step(); return log
    for k, f in dict(register_algorithm_experience_buffer_keys=reg, collect_rollout_step=lambda self, o, s: None, record_rollout_step=lambda self, *x: None, compute_advantages=lambda self: {},
                     pre_process_dataset=lambda self: self.compute_advantages(), calculate_extra_actor_loss=lambda self, td: (torch.zeros(()), {}), perform_optimization_step=opt, get_state_dict=lambda self, d: d, load_parameters=lambda self, d: None).items():
        monkeypatch.setattr(AMP, k, f)
    a.register_algorithm_experience_buffer_keys()
    return a


def _epoch(a, seed, reward):
    b = a.experience_buffer
    for t in range(b.num_steps):
        o = obs(100 * seed + t, b.num_envs)
        with torch.no_grad(): td = a.model._actor(o.clone())
        a.collect_rollout_step(o, t)
        done = torch.zeros(b.num_envs); done[0] = float(t == 3)
        x = reward(td["action"])
        a.record_rollout_step(obs(100 * seed + t + 1, b.num_envs), td["action"], x, done, done.bool(), None, {"raw_r/x": x, "raw_r/y": torch.ones_like(x)}, t)
        for k, v in dict(value=torch.zeros(b.num_envs, 1), action=td["action"], mean_action=td["mean_action"], a=o["a"], b=o["b"], advantages=torch.zeros(b.num_envs), dones=done).items(): b.update_data(k, t, v)
    a.pre_process_dataset(); d = b.make_dict()
    return a.perform_optimization_step(d, 0), d


def test_agent_epochs_warmup_learning_and_state(monkeypatch):
    a = _agent(monkeypatch, n=256, T=16, warm=1); last = a._us_last; R = [i for i in range(OUT) if i not in U]
    w0, reward = last.weight.detach().clone(), lambda act: act[:, 5]                       # more of output 5 = more reward
    assert torch.equal(a._us_value(obs(0)), torch.zeros(64, 1))
    log, d = _epoch(a, 1, reward)
    assert a._us_log["split_stream/on"] == 0 and torch.equal(last.weight, w0) and d["upper_advantages"].abs().max() == 0        # warm-up: only the critic
    assert abs(float(d["upper_rewards"].mean()) - float(2 * d["action"][:, 5].mean() + 0.5)) < 1e-5
    o = obs(77); m0 = mean(a.model, o)
    for e in range(2, 40): log, d = _epoch(a, e, reward)
    m1 = mean(a.model, o)
    assert a._us_log["split_stream/on"] == 1 and float((m1 - m0)[:, 5].mean()) > 0.02 and (m1 - m0)[:, R].abs().max() < 1e-6     # output 5 grew, the outputs R did not move
    assert np.isfinite([float(x) for x in log.values()]).all()
    assert abs(a._us_log["split_stream/value_mean"] - a._us_log["split_stream/return_mean"]) < 0.3 * abs(a._us_log["split_stream/return_mean"]) + 0.1
    st = a.get_state_dict({}); b2 = _agent(monkeypatch, n=256, T=16); c = object.__new__(SplitStreamAMP); c.__dict__.update({k: v for k, v in b2.__dict__.items() if not k.startswith("_us")}); c.experience_buffer = ExperienceBuffer(256, 16, "cpu")
    c.load_parameters(copy.deepcopy(st)); c.register_algorithm_experience_buffer_keys()
    assert torch.allclose(c._us_value(o), a._us_value(o)) and c._us_epochs == a._us_epochs


# ---------------------------------------------------------------- head and arm curve term
FILE = "robot_configs/human_model/human_model_v5_4/headarm_curve_targets.json"
RAW = (Path(protomotions.__file__).resolve().parent / FILE).read_bytes(); D = json.loads(RAW)


def _term(v):
    s = object.__new__(S); n = len(v); s.config = types.SimpleNamespace(upper_curve_file=FILE, upper_curve_sha256=hashlib.sha256(RAW).hexdigest(), upper_curve_linear_mix=0.5, upper_curve_span=16.0, ratio_tolerance_gain=0.0)
    s._tar_speed = torch.tensor(v, dtype=torch.float32); s._load_upper_curve(torch.device("cpu")); s.target_ratio = lambda: torch.ones(n); s._tx_side = torch.tensor([-1.0, 1.0])
    s._p = torch.zeros(n, 2, dtype=torch.long); s.knee_curve_index = lambda: (s._p, s._p)
    return s


def _walk(s, i, yaw=0.0, yaw_mean=0.0, elbow=0.0):
    """scores over one stride of people's own curves (+ faults), each leg's percent half a stride apart"""
    m, sh = np.array(D["mean"][i]), np.array(D["shape"][i]); out = []
    n = len(s._tar_speed); s._u_now = torch.zeros(n, 2, 9)
    for k in range(200):
        pl, pr = k % 100, (k + 50) % 100; s._p = torch.tensor([[pl, pr]] * n)
        for l, p in enumerate((pl, pr)):
            s._u_now[:, l, 6], s._u_now[:, l, 8] = m[1] + sh[1, p], m[2] + sh[2, p] + elbow
        landed = torch.tensor([[pl == 0, pr == 0]] * n); had = torch.tensor([[k >= 100, k >= 100]] * n)
        y = 0.5 * (sh[0, pr] - sh[0, pl]) + yaw * np.sin(2 * np.pi * k / 100) + yaw_mean
        s._upper_curve_accumulate(landed, had, torch.full((n,), float(y)))
        if k > 155: out.append([x.abs() for x in s.upper_curve_z()])
    return torch.stack([torch.stack(x) for x in out]).mean(0)[:, 0]                      # [abs / shape, leg, channel]


@pytest.mark.parametrize("i,v", [(1, 1.0), (2, 1.4)])
def test_people_score_one_and_faults_do_not(i, v):
    assert _walk(_term([v]), i).max() < 0.6
    z = _walk(_term([v]), i, yaw=20.0); assert z[1, :, 0].min() > 3 and z[:, :, 1:].max() < 0.1       # head shaking: seen in both parts, arms untouched
    z = _walk(_term([v]), i, yaw_mean=24.0); assert z[0, :, 0].min() > 3 and z[1, :, 0].max() < 0.6     # a constant turn: the level part only
    z = _walk(_term([v]), i, elbow=-22.0); assert z[0, :, 2].min() > 2 and z[1, :, 2].max() < 0.1       # straight elbows: the level part
