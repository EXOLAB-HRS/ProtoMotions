"""2026-12-26 residual teacher hook of PPOActor (HC_RESID_*): start, masks, per-index weights, off = nothing changes, checkpoint marks."""
import copy
import hashlib

import pytest
import torch
from lightning.fabric import Fabric
from tensordict import TensorDict

from protomotions.agents.common.config import MLPLayerConfig, MLPWithConcatConfig
from protomotions.agents.ppo.config import PPOActorConfig
from protomotions.agents.ppo.model import PPOActor

OUT, KEYS = 8, ["a", "b"]
FABRIC = Fabric(accelerator="cpu", devices=1)


class Wrap(torch.nn.Module):                       # checkpoint keys are "_actor.*", as in PPOModel
    def __init__(self):
        super().__init__()
        mu = MLPWithConcatConfig(normalize_obs=True, norm_clamp_value=5, num_out=OUT, layers=[MLPLayerConfig(units=16, activation="relu", use_layer_norm=False)],
                                 in_keys=KEYS, out_keys=["trunk"])
        self._actor = PPOActor(PPOActorConfig(mu_key="trunk", in_keys=KEYS, mu_model=mu, num_out=OUT, actor_logstd=-2.9))
        for m in self.modules():                   # as BaseAgent.setup
            if hasattr(m, "clamp_value"):
                m.fabric = FABRIC


def obs(seed=0, n=64):
    g = torch.Generator().manual_seed(seed)
    return TensorDict({"a": torch.randn(n, 5, generator=g), "b": torch.randn(n, 3, generator=g)}, batch_size=n)


def mean(w, o=None):
    return w._actor((o if o is not None else obs()).clone())["mean_action"]


def build(state=None):
    w = Wrap()
    with torch.no_grad():
        o = obs(9)
        o["cadence_cond"] = torch.ones(len(o), 1)  # an observation of the environment; read only by HC_RESID_GATE
        w._actor(o)                                # lazy layers, as BaseAgent.setup does before load
    if state is not None:
        w.load_state_dict(state)
    return w.eval()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("BASE", "BASE_SHA256", "W", "IDX", "WIDX", "ZERO_IDX", "ROOT", "GATE"):
        monkeypatch.delenv("HC_RESID_" + k, raising=False)


@pytest.fixture
def parent(tmp_path):
    torch.manual_seed(1)
    w = Wrap().train()
    w._actor(obs(3)); w._actor(obs(4))             # observation statistics other than 0 / 1
    f = tmp_path / "parent.ckpt"
    torch.save({"model": w.state_dict()}, f)
    return w.eval(), f, hashlib.sha256(f.read_bytes()).hexdigest()


def on(mp, f, **k):
    mp.setenv("HC_RESID_BASE", str(f))
    for a, b in k.items():
        mp.setenv("HC_RESID_" + a, b)


def shake(w, seed=5):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in w._actor.mu.parameters():
            p.add_(0.3 * torch.randn_like(p))


def test_off_has_no_marks_and_is_the_plain_network(parent):
    p, f, _ = parent
    w = build(p.state_dict())
    assert not any("resid" in k for k in w.state_dict()) and not any("resid" in k for k in w._actor.__dict__)
    o = obs()
    assert torch.equal(mean(w, o), w._actor.mu(o.clone())["trunk"])
    assert w.state_dict().keys() == p.state_dict().keys()


def test_start_is_the_parent_exactly_and_base_is_not_trained(parent, monkeypatch):
    p, f, sha = parent
    want = mean(p)
    on(monkeypatch, f, WIDX="1:1,4:0.3", BASE_SHA256=sha)
    w = build(p.state_dict())
    assert torch.equal(mean(w), want)
    assert all(m.fabric is FABRIC for m in w._actor.__dict__["_hc_resid"]["base"].modules() if hasattr(m, "clamp_value"))
    assert len(list(w._actor.parameters())) == len(list(p._actor.parameters()))
    assert set(w.state_dict()) - set(p.state_dict()) == {"_actor.hc_resid_w_e6", "_actor.hc_resid_base_sha"}


def test_masked_outputs_stay_the_parents_and_weights_scale_the_rest(parent, monkeypatch):
    p, f, _ = parent
    want = mean(p)
    on(monkeypatch, f, WIDX="1:1,4:0.3")
    w = build(p.state_dict())
    shake(w)
    got, raw = mean(w), w._actor.mu(obs())["trunk"]
    locked = [i for i in range(OUT) if i not in (1, 4)]
    assert torch.equal(got[:, locked], want[:, locked])
    assert torch.allclose(got[:, 1], raw[:, 1], atol=1e-6)
    assert torch.allclose(got[:, 4], want[:, 4] + 0.3 * (raw[:, 4] - want[:, 4]), atol=1e-6) and (got[:, 4] - want[:, 4]).abs().max() > 0.05


def test_training_steps_move_only_the_open_outputs(parent, monkeypatch):
    p, f, _ = parent
    want, o = mean(p), obs()
    on(monkeypatch, f, WIDX="1:1,4:0.3")
    w = build(p.state_dict()).train()              # train(): the observation statistics of the trainable copy move, the base's do not
    opt = torch.optim.Adam(w._actor.parameters(), lr=1e-2)
    for _ in range(5):
        opt.zero_grad()
        ((w._actor(o.clone())["mean_action"] - 1.0) ** 2).sum().backward()
        assert all(g is None or torch.isfinite(g).all() for g in (q.grad for q in w._actor.parameters()))
        last = [q for n, q in w._actor.mu.named_parameters() if n.endswith("weight")][-1]
        assert last.grad[[0, 2, 3, 5, 6, 7]].abs().max() == 0 and last.grad[[1, 4]].abs().max() > 0
        opt.step()
    got = mean(w.eval(), o)
    assert torch.equal(got[:, [0, 2, 3, 5, 6, 7]], want[:, [0, 2, 3, 5, 6, 7]]) and (got[:, [1, 4]] - want[:, [1, 4]]).abs().max() > 0.01


def test_old_switches_unchanged(parent, monkeypatch):
    """HC_RESID_IDX (1), HC_RESID_W elsewhere, HC_RESID_ZERO_IDX (0, wins)."""
    p, f, _ = parent
    want = mean(p)
    on(monkeypatch, f, IDX="1,2", W="0.25", ZERO_IDX="2,3")
    w = build(p.state_dict())
    assert w._actor._hc_resid_cfg["w"].tolist() == [0.25, 1, 0, 0, 0.25, 0.25, 0.25, 0.25]
    shake(w)
    raw = w._actor.mu(obs())["trunk"]
    assert torch.equal(mean(w), want + w._actor._hc_resid_cfg["w"] * (raw - want))
    old = {k: v for k, v in w.state_dict().items() if "hc_resid" not in k}      # checkpoint of an earlier residual run: no marks, still loads
    assert torch.equal(mean(build(old)), mean(w))


def test_marks_refuse_every_wrong_load(parent, monkeypatch, tmp_path):
    p, f, _ = parent
    on(monkeypatch, f, WIDX="1:1,4:0.3")
    w = build(p.state_dict())
    shake(w)
    st, want = copy.deepcopy(w.state_dict()), mean(w)
    assert torch.equal(mean(build(st)), want)                                  # right settings: same policy
    plain = {k: v for k, v in st.items() if "hc_resid" not in k}
    with pytest.raises(RuntimeError, match="neither marked"):                  # unmarked and not the base
        build(plain)
    monkeypatch.setenv("HC_RESID_WIDX", "1:1,4:0.5")
    with pytest.raises(RuntimeError, match="residual checkpoint of base"):
        build(st)
    monkeypatch.setenv("HC_RESID_WIDX", "1:1,4:0.3")
    other = tmp_path / "other.ckpt"
    torch.save({"model": plain}, other)
    monkeypatch.setenv("HC_RESID_BASE", str(other))
    with pytest.raises(RuntimeError, match="residual checkpoint of base"):
        build(st)
    marked = tmp_path / "marked.ckpt"
    torch.save({"model": st}, marked)
    monkeypatch.setenv("HC_RESID_BASE", str(marked))
    with pytest.raises(RuntimeError, match="itself a residual"):
        build()
    monkeypatch.delenv("HC_RESID_BASE")
    with pytest.raises(RuntimeError, match="without HC_RESID"):
        build(st)


def test_bad_settings_are_refused(parent, monkeypatch):
    _, f, _ = parent
    on(monkeypatch, f, WIDX=f"{OUT}:1")
    with pytest.raises(ValueError):
        Wrap()
    monkeypatch.setenv("HC_RESID_WIDX", "1:1,1:0.5")
    with pytest.raises(ValueError):
        Wrap()
    monkeypatch.setenv("HC_RESID_WIDX", "1:1")
    monkeypatch.setenv("HC_RESID_BASE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="SHA256"):
        Wrap()


@pytest.fixture
def first(parent, monkeypatch, tmp_path):
    """a finished residual run on the parent: output 1 open, output 4 at 0.3"""
    _, f, _ = parent
    on(monkeypatch, f, WIDX="1:1,4:0.3")
    w = build(parent[0].state_dict())
    shake(w)
    g = tmp_path / "first.ckpt"
    torch.save({"model": w.state_dict()}, g)
    return w, g, mean(w)


def test_residual_on_a_residual(parent, first, monkeypatch, tmp_path):
    p, f, _ = parent
    w1, g, want = first
    on(monkeypatch, g, WIDX="1:1,4:1,6:0.5", ROOT=str(f))
    w = build(w1.state_dict())
    assert torch.equal(mean(w), want)                                              # starts as the first run's policy although output 4 goes 0.3 -> 1
    raw0 = w1._actor.mu(obs())["trunk"]
    shake(w, 6)
    got, raw = mean(w), w._actor.mu(obs())["trunk"]
    locked = [0, 2, 3, 5, 7]
    assert torch.equal(got[:, locked], mean(p_plain(p, monkeypatch))[:, locked])   # never opened: still the original parent's
    on(monkeypatch, g, WIDX="1:1,4:1,6:0.5", ROOT=str(f))
    assert torch.allclose(got, want + w._actor._hc_resid_cfg["w"] * (raw - raw0), atol=1e-6) and (got[:, 4] - want[:, 4]).abs().max() > 0.05
    st = copy.deepcopy(w.state_dict())
    assert torch.equal(mean(build(st)), got)                                       # its own checkpoint, same settings
    assert bytes(st["_actor.hc_resid_base_sha"].tolist()).hex() == hashlib.sha256(g.read_bytes()).hexdigest()
    monkeypatch.setenv("HC_RESID_ROOT", str(g))                                    # wrong root
    with pytest.raises(RuntimeError, match="stands on"):
        build(st)
    monkeypatch.delenv("HC_RESID_ROOT")
    with pytest.raises(RuntimeError, match="set HC_RESID_ROOT"):
        build(st)
    monkeypatch.setenv("HC_RESID_ROOT", str(f))
    other = {k: v + 0.01 if k == "_actor.mu.mlp.0.weight" else v for k, v in w1.state_dict().items()}      # a later checkpoint of the first run, not the base
    with pytest.raises(RuntimeError, match="another run"):
        build(other)
    second = tmp_path / "second.ckpt"
    torch.save({"model": st}, second)
    on(monkeypatch, second, ROOT=str(g))
    with pytest.raises(RuntimeError, match="itself a residual"):                   # one level only
        build()
    on(monkeypatch, f, ROOT=str(f))
    with pytest.raises(RuntimeError, match="is not a residual checkpoint"):
        build()


def p_plain(p, monkeypatch):
    for k in ("BASE", "ROOT", "WIDX"):
        monkeypatch.delenv("HC_RESID_" + k, raising=False)
    return build(p.state_dict())


# ---- 2026-12-31 HC_RESID_GATE: the residual is off at the centre of the commanded step-rate ratio
def rho_obs(r, seed=0, n=64):
    o = obs(seed, n)
    o["cadence_cond"] = torch.full((n, 1), float(r)) if not torch.is_tensor(r) else r
    return o


def test_gate_keeps_the_base_exactly_at_the_centre_and_opens_linearly(parent, first, monkeypatch, tmp_path):
    _, f, _ = parent
    w1, g, _ = first
    on(monkeypatch, g, WIDX="1:1,4:1,6:0.5", ROOT=str(f), GATE="1:0.1")
    w = build(w1.state_dict())                                                     # starts from the base file, which has no gate mark
    base = {r: mean(w1, rho_obs(r)) for r in (1.0, 0.8, 1.05, 1.35)}
    for r in base:
        assert torch.equal(mean(w, rho_obs(r)), base[r])                           # residual 0 at the start, any ratio
    shake(w, 6)
    assert torch.equal(mean(w, rho_obs(1.0)), base[1.0])                           # trained, centre: bit for bit the base
    d = {r: mean(w, rho_obs(r)) - base[r] for r in base}
    assert d[0.8].abs().max() > 0.05 and torch.allclose(d[0.8], d[1.35]) and torch.allclose(d[1.05], 0.5 * d[0.8], atol=2e-6)
    r = torch.linspace(0.8, 1.35, 64)[:, None]                                     # mixed batch = each row on its own
    assert torch.allclose(mean(w, rho_obs(r)), w1._actor(rho_obs(r))["mean_action"] + ((r - 1).abs() / 0.1).clamp(max=1) * d[0.8], atol=2e-6)
    o = rho_obs(1.0)
    p = [x for x in w._actor.mu.parameters()]
    gr = torch.autograd.grad(w._actor(o)["mean_action"].square().sum(), p, allow_unused=True)
    assert all(x is None or not x.any() for x in gr)                               # samples at the centre do not train the actor

    st = copy.deepcopy(w.state_dict())
    assert st["_actor.hc_resid_gate_e6"].tolist() == [1000000, 100000]
    assert torch.equal(mean(build(st), rho_obs(0.8)), base[0.8] + d[0.8])
    for bad in ("1:0.2", None):                                                    # another gate, or none
        monkeypatch.setenv("HC_RESID_GATE", bad) if bad else monkeypatch.delenv("HC_RESID_GATE")
        with pytest.raises(RuntimeError, match="with gate 1:0.1"):
            build(st)
    ungated = build(w1.state_dict()); shake(ungated, 7); st2 = ungated.state_dict()
    monkeypatch.setenv("HC_RESID_GATE", "1:0.1")
    with pytest.raises(RuntimeError, match="with gate None"):
        build(st2)
    second = tmp_path / "gated.ckpt"
    torch.save({"model": st}, second)
    on(monkeypatch, second, ROOT=f"{g},{f}")
    monkeypatch.delenv("HC_RESID_GATE")
    with pytest.raises(NotImplementedError, match="gated"):
        build()


def test_bad_gate_settings(parent, monkeypatch):
    _, f, _ = parent
    monkeypatch.setenv("HC_RESID_GATE", "1:0.1")
    with pytest.raises(ValueError, match="without HC_RESID_BASE"):
        Wrap()
    on(monkeypatch, f, WIDX="1:1", GATE="1:0")
    with pytest.raises(ValueError, match="width"):
        Wrap()
