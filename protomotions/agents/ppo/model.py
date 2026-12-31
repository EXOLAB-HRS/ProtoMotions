# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""PPO model implementation with actor-critic architecture.

This module implements the neural network models for Proximal Policy Optimization.
The actor outputs a Gaussian policy distribution, and the critic estimates state values.

Key Classes:
    - PPOActor: Policy network with Gaussian action distribution
    - PPOModel: Complete actor-critic model for PPO
"""

import torch
from torch import distributions, nn
from protomotions.utils.hydra_replacement import get_class
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from protomotions.agents.common.common import ModuleContainer
from protomotions.agents.ppo.config import PPOActorConfig, PPOModelConfig
from protomotions.agents.base_agent.model import BaseModel


def _hc_resid_spec(num_out: int):
    """Residual settings from the environment, None when HC_RESID_BASE is not set (= no residual, nothing changes).
    Weight per action index, later ones win: HC_RESID_W everywhere (default 0), 1 on HC_RESID_IDX ("i,j"), w on HC_RESID_WIDX
    ("i:w,j:w", 2026-12-26), 0 on HC_RESID_ZERO_IDX. HC_RESID_BASE_SHA256 (optional): refuse another base file.
    HC_RESID_ROOT: only when HC_RESID_BASE is itself a residual checkpoint: the file ITS residual stands on (checked against its mark).
    HC_RESID_GATE="1:0.1" (2026-12-31, off when unset): the residual is multiplied by clamp(|rho - 1| / 0.1, 0, 1), rho = the commanded
    step-rate ratio (observation HC_GATE_KEY), so at rho = 1 the policy is exactly the frozen base (_hc_gate)."""
    import hashlib
    import os
    path = os.environ.get("HC_RESID_BASE")
    if not path:
        if os.environ.get("HC_RESID_GATE"):
            raise ValueError("HC_RESID_GATE is set without HC_RESID_BASE")
        return None

    def ints(key):
        return [int(i) for i in os.environ.get(key, "").split(",") if i.strip()]

    widx = [(int(i), float(x)) for i, x in (p.split(":") for p in os.environ.get("HC_RESID_WIDX", "").split(",") if p.strip())]
    if len({i for i, _ in widx}) != len(widx) or any(not (0 <= i < num_out and 0.0 <= x <= 1.0) for i, x in widx):
        raise ValueError(f"HC_RESID_WIDX {widx}: indices must be unique and in 0..{num_out - 1}, weights in 0..1")
    other, idx = float(os.environ.get("HC_RESID_W", "0")), ints("HC_RESID_IDX")
    w = torch.full((num_out,), other)
    w[idx] = 1.0
    for i, x in widx:
        w[i] = x
    w[ints("HC_RESID_ZERO_IDX")] = 0.0   # 2026-11-13: locked outputs
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    want = os.environ.get("HC_RESID_BASE_SHA256")
    if want and want != h.hexdigest():
        raise RuntimeError(f"HC_RESID_BASE {path} has SHA256 {h.hexdigest()}, HC_RESID_BASE_SHA256 says {want}")
    gate = tuple(float(x) for x in os.environ["HC_RESID_GATE"].split(":")) if os.environ.get("HC_RESID_GATE") else None
    if gate is not None and (len(gate) != 2 or not gate[1] > 0):
        raise ValueError(f"HC_RESID_GATE {gate}: centre:width with width > 0")
    return dict(path=path, w=w, sha=h.hexdigest(), idx=idx, widx=widx, other=other, root=os.environ.get("HC_RESID_ROOT") or None, gate=gate)


HC_GATE_KEY = "cadence_cond"      # [N, 1], the commanded step-rate ratio; 1 while standing (cadence_steering.target_ratio)


def _hc_gate(gate, tensordict):
    """[N, 1] in 0..1: 0 where the commanded ratio is the centre (the base's own policy), 1 from `width` away on."""
    return ((tensordict[HC_GATE_KEY][..., :1] - gate[0]).abs() / gate[1]).clamp(0.0, 1.0)


def _hc_trunk_split(mu):
    """Side-bend of the three trunk joints spread evenly (2027-01-01, off when HC_TRUNK_SPLIT is unset, nothing changes). HC_TRUNK_SPLIT =
    "15,18,21:w": these outputs (Torso_x, Spine_x, Chest_x: same range of motion, so the same scale) become (1 - w) * own + w * their mean.
    Their sum, the side tilt of the chest against the pelvis, stays. Why: teacher N bends the lowest joint 15 deg to one side and the top one
    11 deg back (people 4 / 4 / 4), so that the upright chest is carried 73 mm from side to side (people 39 +- 15).
    Applied to the mean of the whole policy, after every residual level; the sampling noise is not changed."""
    import os
    v = os.environ.get("HC_TRUNK_SPLIT")
    if not v:
        return mu
    idx, w = v.split(":")
    idx, w = [int(i) for i in idx.split(",")], float(w)
    if len(set(idx)) != 3 or not all(0 <= i < mu.shape[-1] for i in idx) or not 0.0 <= w <= 1.0:
        raise ValueError(f"HC_TRUNK_SPLIT {v}: three different output indices and a weight in 0..1")
    out = mu.clone()
    out[..., idx] = (1.0 - w) * mu[..., idx] + w * mu[..., idx].mean(-1, keepdim=True)
    if not _hc_trunk_split.__dict__.get("told"):
        _hc_trunk_split.told = True
        print(f"[hc_trunk] side-bend outputs {idx} spread evenly, weight {w:g}", flush=True)
    return out


def _hc_resid_base_mu(path, root=None):
    """(actor mean weights of the base checkpoint, None), keys without the "_actor.mu." prefix. A base that is itself a residual
    checkpoint (2026-12-26) needs root = the file it stands on, and gives (its mean weights, dict(mu=root's mean weights, w_e6, sha, below)).
    root = "f1,f2" (2026-12-27): f1 is itself a residual checkpoint and stands on f2, and so on; below = the same dict one level further down,
    None at the ordinary checkpoint at the bottom."""
    import hashlib
    root, *deeper = [r for r in (root or "").split(",") if r] or [None]
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    mu = {k[len("_actor.mu."):]: v for k, v in sd.items() if k.startswith("_actor.mu.")}
    marked = any(k.startswith("_actor.hc_resid_") for k in sd)
    if marked != bool(root):
        raise RuntimeError(f"HC_RESID_BASE {path} is itself a residual checkpoint: its actor mean alone is not its policy, set HC_RESID_ROOT" if marked
                           else f"HC_RESID_ROOT is set, but HC_RESID_BASE {path} is not a residual checkpoint")
    if not marked:
        return mu, None
    if "_actor.hc_resid_gate_e6" in sd:
        raise NotImplementedError(f"HC_RESID_BASE {path} is a gated residual checkpoint: it cannot be a frozen base")
    sha = bytes(sd["_actor.hc_resid_base_sha"].cpu().tolist()).hex()
    h = hashlib.sha256()
    with open(root, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != sha:
        raise RuntimeError(f"HC_RESID_ROOT {root} has SHA256 {h.hexdigest()}, HC_RESID_BASE stands on {sha}")
    mu_root, below = _hc_resid_base_mu(root, ",".join(deeper) or None)                                   # root itself residual without its own root: refused
    return mu, dict(mu=mu_root, w_e6=sd["_actor.hc_resid_w_e6"].cpu(), sha=sha, below=below)


def _hc_residual(actor, tensordict, mu):
    """Residual teacher (2026-11-12, human-controller arm fix on teacher 344, off unless HC_RESID_BASE is set).
    mu_out = mu_base + w * (mu - mu_base): mu_base is a frozen copy of the actor mean loaded from HC_RESID_BASE (the
    parent checkpoint), mu the trainable actor (initialised from the same parent, so the residual starts at 0).
    w per action index: _hc_resid_spec (default 0: those outputs stay exactly the parent's). The frozen copy is kept out of the
    module tree (not in state_dict / optimiser); w and the SHA256 of the base are in the state_dict (PPOActor).
    Base that is itself a residual policy on root (HC_RESID_ROOT, 2026-12-26), all of it frozen:
      mu_out = [mu_root + w_base * (mu_base - mu_root)] + w * (mu - mu_base): starts as the base's policy for ANY w, and with
    w = 1 where the base had 0.3 the new run can move that output fully.
    Longer chains (2026-12-27, HC_RESID_ROOT = "f1,f2"): the same rule at every level, p_k = p_(k-1) + w_k * (mu_k - mu_(k-1)), p_0 = mu_0.
    HC_RESID_GATE (2026-12-31): only the trained residual on top is multiplied by _hc_gate; the frozen levels are not."""
    spec = actor.__dict__.get("_hc_resid_cfg")
    if spec is None:
        return mu
    st = actor.__dict__.get("_hc_resid")
    if st is None:
        import copy
        shared = {id(m.fabric): m.fabric for m in actor.mu.modules() if getattr(m, "fabric", None) is not None}   # not copied

        def frozen(weights):
            net = copy.deepcopy(actor.mu, dict(shared))      # deepcopy writes into the memo: a new one per copy
            net.load_state_dict(weights)
            net = net.to(mu.device).eval()
            for p_ in net.parameters():
                p_.requires_grad_(False)
            return net

        weights, below = _hc_resid_base_mu(spec["path"], spec["root"])
        st = actor.__dict__["_hc_resid"] = dict(base=frozen(weights), w=spec["w"].to(mu.device), chain=[])      # chain, top down: (network, weights of the level above it)
        while below is not None:
            st["chain"].append((frozen(below["mu"]), (below["w_e6"].double() / 1e6).float().to(mu.device)))
            if len(st["chain"]) == 1:
                print(f"[hc_resid] base is itself a residual on {spec['root']} sha {below['sha'][:16]}, frozen with it", flush=True)
            else:
                print(f"[hc_resid] and that file stands on sha {below['sha'][:16]} (level {len(st['chain'])} below the base)", flush=True)
            below = below["below"]
        print(f"[hc_resid] base {spec['path']} sha {spec['sha'][:16]} trainable idx {spec['idx']} per-index w {spec['widx']} "
              f"other w {spec['other']}" + (f" | gate on {HC_GATE_KEY}: centre {spec['gate'][0]:g} width {spec['gate'][1]:g}" if spec.get("gate") else ""), flush=True)
    with torch.no_grad():
        mb = st["base"](tensordict.clone(False))[actor.config.mu_key]
        levels = [mb] + [net(tensordict.clone(False))[actor.config.mu_key] for net, _ in st["chain"]]           # top down
        start = levels[-1]
        for k in range(len(st["chain"]) - 1, -1, -1):
            start = start + st["chain"][k][1] * (levels[k] - levels[k + 1])
    if spec.get("gate") is not None:                       # 2026-12-31: exactly `start` (no rounding) where the gate is 0
        g = _hc_gate(spec["gate"], tensordict)
        return torch.where(g > 0, start + g * st["w"] * (mu - mb), start)
    return start + st["w"] * (mu - mb)


class PPOActor(TensorDictModuleBase):
    """PPO policy network (actor).

    Self-contained policy that computes distribution parameters, samples actions,
    and computes log probabilities all in a single forward pass.

    Args:
        config: Actor configuration including network architecture and initial log std.

    Attributes:
        logstd: Log standard deviation parameter (typically fixed during training).
        mu: Neural network that outputs action means.
        in_keys: List of input keys from mu model.
        out_keys: List of output keys (action, mean_action, neglogp).
    """

    def __init__(self, config: PPOActorConfig):
        super().__init__()
        self.config = config
        logstd = torch.ones(self.config.num_out) * self.config.actor_logstd
        for start, end, value in getattr(self.config, "logstd_slices", None) or []:
            logstd[int(start):int(end)] = float(value)
        self.logstd = nn.Parameter(logstd, requires_grad=self.config.learnable_std)
        MuClass = get_class(self.config.mu_model._target_)
        self.mu: TensorDictModuleBase = MuClass(config=self.config.mu_model)

        # Residual teacher (off unless HC_RESID_BASE is set). The integer buffers mark every checkpoint of a residual run, so that it
        # cannot be loaded as an ordinary policy (_load_from_state_dict below; older code refuses the unknown keys).
        spec = _hc_resid_spec(self.config.num_out)
        if spec is not None:
            self.__dict__["_hc_resid_cfg"] = spec
            self.register_buffer("hc_resid_w_e6", (spec["w"].double() * 1e6).round().long())
            self.register_buffer("hc_resid_base_sha", torch.tensor(list(bytes.fromhex(spec["sha"])), dtype=torch.uint8))
            if spec["gate"] is not None:
                self.register_buffer("hc_resid_gate_e6", (torch.tensor(spec["gate"], dtype=torch.float64) * 1e6).round().long())

        self.in_keys = self.config.in_keys
        self.out_keys = self.config.out_keys
        for key in ["action", "mean_action", "neglogp"]:
            assert (
                key in self.out_keys
            ), f"PPOActor output key {key} not in out_keys {self.out_keys}"

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Refuse a residual checkpoint without its own residual settings (it would silently be another policy), and vice versa."""
        spec = self.__dict__.get("_hc_resid_cfg")
        kw, ks, kg = prefix + "hc_resid_w_e6", prefix + "hc_resid_base_sha", prefix + "hc_resid_gate_e6"
        gate = None if spec is None else spec["gate"]
        if spec is not None and spec["root"] and kw in state_dict and bytes(state_dict[ks].cpu().tolist()).hex() != spec["sha"]:
            # start of a run whose base is itself a residual checkpoint: accepted only when it is that base; from now on this run's marks
            base, below = _hc_resid_base_mu(spec["path"], spec["root"])
            same = torch.equal(state_dict[kw].cpu(), below["w_e6"]) and bytes(state_dict[ks].cpu().tolist()).hex() == below["sha"]
            if not same or any(not torch.equal(v.cpu(), state_dict[prefix + "mu." + k].cpu()) for k, v in base.items()):
                raise RuntimeError("residual checkpoint of another run: neither a checkpoint of this residual (HC_RESID_*) nor its base")
            state_dict[kw], state_dict[ks] = self.hc_resid_w_e6.clone(), self.hc_resid_base_sha.clone()
            if gate is not None:                           # the start (residual 0) is the base for any gate
                state_dict[kg] = self.hc_resid_gate_e6.clone()
        if kw in state_dict or ks in state_dict:
            sha = bytes(state_dict[ks].cpu().tolist()).hex()
            widx = ",".join(f"{i}:{x / 1e6:g}" for i, x in enumerate(state_dict[kw].cpu().tolist()) if x)
            if spec is None:
                raise RuntimeError(f"residual checkpoint loaded without HC_RESID_*: set HC_RESID_BASE to the file with SHA256 {sha} and "
                                   f"HC_RESID_WIDX={widx} (hc_residual.json in the run's model folder has both)")
            if sha != spec["sha"] or not torch.equal(state_dict[kw].cpu(), self.hc_resid_w_e6.cpu()):
                raise RuntimeError(f"residual checkpoint of base {sha} with weights {widx}, but HC_RESID_* gives base {spec['sha']} with "
                                   f"weights {[(i, round(x, 6)) for i, x in enumerate(spec['w'].tolist()) if x]}")
            if (kg in state_dict) != (gate is not None) or (gate is not None and not torch.equal(state_dict[kg].cpu(), self.hc_resid_gate_e6.cpu())):
                have = ":".join(f"{x / 1e6:g}" for x in state_dict[kg].cpu().tolist()) if kg in state_dict else None
                raise RuntimeError(f"residual checkpoint with gate {have}, but HC_RESID_GATE gives {gate} (hc_residual.json has the settings)")
        elif spec is not None:
            if spec["widx"]:      # an ordinary checkpoint is only accepted as the start of the run, i.e. when it is the base itself
                for k, v in _hc_resid_base_mu(spec["path"], spec["root"])[0].items():
                    if not torch.equal(v.cpu(), state_dict[prefix + "mu." + k].cpu()):
                        raise RuntimeError(f"HC_RESID_WIDX is set, but this checkpoint is neither marked as a residual checkpoint nor the base ({k})")
            else:
                print("[hc_resid] checkpoint without residual marks (written before 2026-12-26, or the base itself): not checked", flush=True)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        if spec is not None and kw not in state_dict:
            missing_keys[:] = [k for k in missing_keys if k not in (kw, ks, kg)]

    def forward(self, tensordict: TensorDict) -> TensorDict:
        """Forward pass: compute mu/std, sample action, compute neglogp.

        Args:
            tensordict: TensorDict containing observations.

        Returns:
            TensorDict with action, mean_action, and neglogp added.
        """
        # Compute distribution parameters
        tensordict = self.mu(tensordict)
        mu = tensordict[self.config.mu_key]
        mu = _hc_trunk_split(_hc_residual(self, tensordict, mu))
        tensordict[self.config.mu_key] = mu
        std = torch.exp(self.logstd)

        # Sample action from distribution
        # mu * 0 + std broadcasts std to match mu's batch shape while preserving
        # the computational graph when std is learnable
        dist = distributions.Normal(mu, mu * 0 + std)
        action = dist.sample()

        # Compute negative log probability
        neglogp = -dist.log_prob(action).sum(dim=-1)

        # Store all outputs
        tensordict["action"] = action
        tensordict["mean_action"] = mu
        tensordict["neglogp"] = neglogp

        return tensordict


class PPOModel(BaseModel):
    """Complete PPO model with actor and critic networks.

    Pure forward function that computes all model outputs in TensorDict.
    The forward pass adds action distribution parameters and value estimates.

    Args:
        config: Model configuration specifying actor and critic architectures.

    Attributes:
        _actor: Policy network.
        _critic: Value network.
    """

    config: PPOModelConfig

    def __init__(self, config: PPOModelConfig):
        super().__init__(config)

        # create networks
        ActorClass = get_class(self.config.actor._target_)
        self._actor: PPOActor = ActorClass(config=self.config.actor)

        CriticClass = get_class(self.config.critic._target_)
        self._critic: ModuleContainer = CriticClass(config=self.config.critic)

        # Set in_keys from actor (actor inherits from mu model)
        actor_critic_in_keys = list(set(self._actor.in_keys + self._critic.in_keys))
        actor_critic_out_keys = list(set(self._actor.out_keys + self._critic.out_keys))
        for key in actor_critic_out_keys:
            assert (
                key in self.config.out_keys
            ), f"PPOModel output key {key} not in out_keys {self.config.out_keys}"
        for key in actor_critic_in_keys:
            assert (
                key in self.config.in_keys
            ), f"PPOModel input key {key} not in in_keys {self.config.in_keys}"

        self.in_keys = self.config.in_keys
        self.out_keys = self.config.out_keys

    def forward(self, tensordict: TensorDict) -> TensorDict:
        """Forward pass through actor and critic.

        Computes all outputs:
        - action: Sampled action
        - mean_action: Deterministic action (mean)
        - neglogp: Negative log probability of sampled action
        - value: State value estimate

        Args:
            tensordict: TensorDict containing observations.

        Returns:
            TensorDict with all model outputs added.
        """
        # Actor forward: adds action, mean_action, neglogp
        tensordict = self._actor(tensordict)

        # Critic forward: adds value estimate
        tensordict = self._critic(tensordict)

        return tensordict
