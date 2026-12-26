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
    ("i:w,j:w", 2026-12-26), 0 on HC_RESID_ZERO_IDX. HC_RESID_BASE_SHA256 (optional): refuse another base file."""
    import hashlib
    import os
    path = os.environ.get("HC_RESID_BASE")
    if not path:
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
    return dict(path=path, w=w, sha=h.hexdigest(), idx=idx, widx=widx, other=other)


def _hc_resid_base_mu(path):
    """Actor mean weights of the base checkpoint, keys without the "_actor.mu." prefix."""
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    if any(k.startswith("_actor.hc_resid_") for k in sd):
        raise RuntimeError(f"HC_RESID_BASE {path} is itself a residual checkpoint: its actor mean alone is not its policy")
    return {k[len("_actor.mu."):]: v for k, v in sd.items() if k.startswith("_actor.mu.")}


def _hc_residual(actor, tensordict, mu):
    """Residual teacher (2026-11-12, human-controller arm fix on teacher 344, off unless HC_RESID_BASE is set).
    mu_out = mu_base + w * (mu - mu_base): mu_base is a frozen copy of the actor mean loaded from HC_RESID_BASE (the
    parent checkpoint), mu the trainable actor (initialised from the same parent, so the residual starts at 0).
    w per action index: _hc_resid_spec (default 0: those outputs stay exactly the parent's). The frozen copy is kept out of the
    module tree (not in state_dict / optimiser); w and the SHA256 of the base are in the state_dict (PPOActor)."""
    spec = actor.__dict__.get("_hc_resid_cfg")
    if spec is None:
        return mu
    st = actor.__dict__.get("_hc_resid")
    if st is None:
        import copy
        shared = {id(m.fabric): m.fabric for m in actor.mu.modules() if getattr(m, "fabric", None) is not None}   # not copied
        base = copy.deepcopy(actor.mu, shared)
        base.load_state_dict(_hc_resid_base_mu(spec["path"]))
        base = base.to(mu.device).eval()
        for p_ in base.parameters():
            p_.requires_grad_(False)
        st = actor.__dict__["_hc_resid"] = dict(base=base, w=spec["w"].to(mu.device))
        print(f"[hc_resid] base {spec['path']} sha {spec['sha'][:16]} trainable idx {spec['idx']} per-index w {spec['widx']} "
              f"other w {spec['other']}", flush=True)
    with torch.no_grad():
        mb = st["base"](tensordict.clone(False))[actor.config.mu_key]
    return mb + st["w"] * (mu - mb)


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

        self.in_keys = self.config.in_keys
        self.out_keys = self.config.out_keys
        for key in ["action", "mean_action", "neglogp"]:
            assert (
                key in self.out_keys
            ), f"PPOActor output key {key} not in out_keys {self.out_keys}"

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Refuse a residual checkpoint without its own residual settings (it would silently be another policy), and vice versa."""
        spec = self.__dict__.get("_hc_resid_cfg")
        kw, ks = prefix + "hc_resid_w_e6", prefix + "hc_resid_base_sha"
        if kw in state_dict or ks in state_dict:
            sha = bytes(state_dict[ks].cpu().tolist()).hex()
            widx = ",".join(f"{i}:{x / 1e6:g}" for i, x in enumerate(state_dict[kw].cpu().tolist()) if x)
            if spec is None:
                raise RuntimeError(f"residual checkpoint loaded without HC_RESID_*: set HC_RESID_BASE to the file with SHA256 {sha} and "
                                   f"HC_RESID_WIDX={widx} (hc_residual.json in the run's model folder has both)")
            if sha != spec["sha"] or not torch.equal(state_dict[kw].cpu(), self.hc_resid_w_e6.cpu()):
                raise RuntimeError(f"residual checkpoint of base {sha} with weights {widx}, but HC_RESID_* gives base {spec['sha']} with "
                                   f"weights {[(i, round(x, 6)) for i, x in enumerate(spec['w'].tolist()) if x]}")
        elif spec is not None:
            if spec["widx"]:      # an ordinary checkpoint is only accepted as the start of the run, i.e. when it is the base itself
                for k, v in _hc_resid_base_mu(spec["path"]).items():
                    if not torch.equal(v.cpu(), state_dict[prefix + "mu." + k].cpu()):
                        raise RuntimeError(f"HC_RESID_WIDX is set, but this checkpoint is neither marked as a residual checkpoint nor the base ({k})")
            else:
                print("[hc_resid] checkpoint without residual marks (written before 2026-12-26, or the base itself): not checked", flush=True)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        if spec is not None and kw not in state_dict:
            missing_keys[:] = [k for k in missing_keys if k not in (kw, ks)]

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
        mu = _hc_residual(self, tensordict, mu)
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
