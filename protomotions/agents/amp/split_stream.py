# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""AMP agent with a second, separate learning signal for the head and arm outputs (candidate, 2026-12-27, no version name; human-plant-v2
output/261227/e03_teacher_v54_gv2t_headarm). New file: AMP / PPO are not changed.

Why: the task reward is one sum of 37 terms and its advantage moves every actor output. In the residual runs of 2026-12-26 the weights moved 5-10 %
while the scores of the targeted terms hardly changed (fore-aft force 0.726 -> 0.734 in 900 epochs), and the arm terms did nothing for the elbow.

  outputs U (action_idx: neck, head, shoulders, elbow flexion), all other outputs R; the policy is a diagonal Gaussian, so log p = log p_R + log p_U
  loss = PPO(A, p_R) + PPO(A_U, p_U)
    A    the AMP agent's advantage (task + AMP), unchanged
    A_U  = gain * clamp((G - mean G) / std G, +-clamp) + main_mix * A;   G = GAE of the stream reward sum_k w_k raw_r[k] (terms) with its own critic
  The second loss moves only the rows U of the actor's LAST layer (features detached), so it cannot move a leg output. The first loss no longer
  contains the outputs U, so it does not move their rows; they still follow the shared features, and the second loss corrects that.
  mean G is taken over the environments at each rollout step, so a critic that is still off by a constant adds no noise that depends on the step.
  Critic of the stream: a copy of the trained task critic with a zero last layer, own optimizer, observation statistics fixed; saved in the checkpoint as
  "upper_critic", outside "model", so evaluation loads the same keys as before. For the first warmup_epochs only this critic learns. Its values are returns x a
  FIXED scale, value_range (1 - gamma) / sum |w_k|: the scores lie in 0-1, so values lie in 0-value_range. (Not RewardRunningMeanStd: it divides by the SD only
  and clamps at 5, and these rewards are nearly always positive, so the mean return can lie above the clamp; code review 2026-12-27.)
  A fall ends the episode for this stream too (value 0 after a termination).
A stream term may have environment weight 0: then it is not in the task reward, only here.
2026-12-29: residual runs that freeze every output R (residual weight 0). PPO(A, p_R) then has the gradient 0 everywhere, but with the parent's optimizer state (keep_state)
Adam would still move the shared features by its old averages. Those averages are set to 0 at the start of the fit, for every weight but the rows U of the last layer: the
update is then exactly 0 and only the rows U learn. (The loss stays as it is: the trainer wraps the actor in DDP, which refuses a parameter without any gradient.)
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple
import copy

import torch
from torch import Tensor
from tensordict import TensorDict

from protomotions.agents.amp.agent import AMP
from protomotions.agents.amp.config import AMPAgentConfig
from protomotions.agents.ppo.utils import discount_values
from protomotions.agents.utils.training import handle_model_grad_clipping
from protomotions.utils.hydra_replacement import instantiate


@dataclass
class SplitStreamConfig:
    action_idx: Tuple[int, ...] = ()
    terms: Dict[str, float] = field(default_factory=dict)
    gain: float = 1.0
    main_mix: float = 0.2
    clamp: float = 4.0
    warmup_epochs: int = 25
    value_range: float = 4.0


@dataclass
class SplitStreamAMPAgentConfig(AMPAgentConfig):
    _target_: str = "protomotions.agents.amp.split_stream.SplitStreamAMP"
    split_stream: SplitStreamConfig = field(default_factory=SplitStreamConfig)


def split_ppo_loss(mu: Tensor, features: Tensor, weight: Tensor, bias: Tensor, out_scale: Tensor, old_mu: Tensor, action: Tensor, std: Tensor,
                   adv: Tensor, adv_u: Tensor, idx: Tensor, e_clip: float) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """(loss of the outputs R, loss of the outputs U, clipped share R, clipped share U). weight / bias = the actor's last layer, out_scale = d mu / d (its
    output) of the outputs U (residual weights, 1 without a residual)."""
    rest = torch.ones(mu.shape[-1], dtype=torch.bool, device=mu.device)
    rest[idx] = False
    lin = torch.nn.functional.linear(features.detach(), weight[idx], None if bias is None else bias[idx])
    mu_u = mu[:, idx].detach() + out_scale * (lin - lin.detach())              # value of mu, gradient only to the rows U
    out = []
    for new, sel, a in ((mu[:, rest], rest, adv), (mu_u, idx, adv_u)):
        x, s = action[:, sel], std[sel]
        ratio = torch.exp((((x - old_mu[:, sel]) ** 2 - (x - new) ** 2) / (2 * s ** 2)).sum(-1))
        loss = torch.max(-a * ratio, -a * ratio.clamp(1.0 - e_clip, 1.0 + e_clip)).mean()
        out.append((loss, ((ratio - 1.0).abs() > e_clip).float().mean().detach()))
    return out[0][0], out[1][0], out[0][1], out[1][1]


class SplitStreamAMP(AMP):
    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        self._us_saved = state_dict.get("upper_critic")

    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        if hasattr(self, "_us_critic"):
            state_dict["upper_critic"] = dict(model=self._us_critic.state_dict(), optimizer=self._us_opt.state_dict(),
                                              warm_epochs=self._us_epochs)
        return state_dict

    # ------------------------------------------------------------------ setup (start of fit: the parent's critic is loaded)
    def _stream_critic(self):
        """(critic, optimizer) of a stream: a copy of the task critic with a zero last layer; its observation statistics stay the task critic's."""
        src = self.model._critic
        critic = copy.deepcopy(src, {id(m.fabric): m.fabric for m in src.modules() if getattr(m, "fabric", None) is not None})
        last = [m for m in critic.modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():
            last.weight.zero_()
            last.bias.zero_()
        opt = instantiate(self.config.model.critic_optimizer, params=list(critic.parameters()))
        critic, opt = self.fabric.setup(critic, opt)
        critic.eval()
        return critic, opt

    def _us_setup(self):
        c = self.config.split_stream
        if self.config.model.actor.learnable_std or self.config.adaptive_lr.enabled or self.config.bounds_loss_coef > 0 or self.fabric.world_size > 1:
            raise NotImplementedError("split_stream: fixed std, fixed learning rate, no bounds loss and one process only")
        n_out = self.config.model.actor.num_out
        if not c.action_idx or len(set(c.action_idx)) != len(c.action_idx) or not all(0 <= i < n_out for i in c.action_idx) or not c.terms:
            raise ValueError(f"split_stream: action_idx {c.action_idx}, terms {c.terms}")
        missing = [k for k in c.terms if k not in self.env.config.reward_components]
        if missing:
            raise ValueError(f"split_stream: no reward term {missing}")
        self._us_idx = torch.tensor(sorted(c.action_idx), device=self.device)
        self._us_last = [m for m in self.model._actor.mu.modules() if isinstance(m, torch.nn.Linear)][-1]
        if self._us_last.weight.shape[0] != n_out:
            raise RuntimeError("split_stream: the actor's last layer is not the output layer")
        spec = self.model._actor.__dict__.get("_hc_resid_cfg")
        self._us_scale = torch.ones(len(c.action_idx), device=self.device) if spec is None else spec["w"].to(self.device)[self._us_idx]
        if not bool((self._us_scale > 0).all()):
            raise RuntimeError(f"split_stream: outputs {self._us_idx[self._us_scale <= 0].tolist()} are frozen by the residual weights")
        rest = torch.ones(n_out, dtype=torch.bool, device=self.device)
        rest[self._us_idx] = False
        self._us_rest_learns = bool(rest.any()) if spec is None else bool((spec["w"].to(self.device)[rest] > 0).any())
        if not self._us_rest_learns:
            self._us_hold_rest(rest)
            print("[split_stream] every other output is frozen by the residual weights: the task / AMP signal moves nothing, the shared layers stay as they are", flush=True)
        self._us_critic, self._us_opt = self._stream_critic()
        self._us_unit = c.value_range * (1.0 - self.gamma) / sum(abs(w) for w in c.terms.values())          # critic value = return x this
        self._us_epochs = 0
        saved = getattr(self, "_us_saved", None)
        if saved is not None:
            self._us_critic.load_state_dict(saved["model"])
            self._us_opt.load_state_dict(saved["optimizer"])
            self._us_epochs = int(saved["warm_epochs"])
        print(f"[split_stream] outputs {self._us_idx.tolist()} learn from {c.terms} only (gain {c.gain:g}, main mix {c.main_mix:g}, warm-up {c.warmup_epochs} epochs, "
              f"critic {'loaded' if saved is not None else 'new'}); last layer rows only", flush=True)

    @torch.no_grad()
    def _us_hold_rest(self, rest: Tensor):
        """Adam's running mean of the gradient = 0 for the shared layers and the rows `rest` of the last layer: with gradient 0 they do not move at all."""
        opt = getattr(self.actor_optimizer, "optimizer", self.actor_optimizer)
        if any(g.get("weight_decay", 0) for g in opt.param_groups):
            raise NotImplementedError("split_stream: weight decay would move the shared layers of a run that freezes every other output")
        last = (self._us_last.weight, self._us_last.bias)
        for p in self.model._actor.mu.parameters():
            avg = opt.state.get(p, {}).get("exp_avg")
            if avg is not None:
                avg[rest if any(p is x for x in last) else slice(None)] = 0.0

    def register_algorithm_experience_buffer_keys(self):
        super().register_algorithm_experience_buffer_keys()
        self._us_setup()
        shape = getattr(self.experience_buffer, "value").shape[2:]
        for k in ("upper_value", "next_upper_value"):
            self.experience_buffer.register_key(k, shape=shape)
        for k in ("upper_rewards", "upper_returns", "upper_advantages"):
            self.experience_buffer.register_key(k)

    # ------------------------------------------------------------------ rollout
    def _stream_value(self, critic, td: TensorDict) -> Tensor:
        return critic(td.clone(False))[self.model._critic.config.out_keys[0]]

    def _us_value(self, td: TensorDict) -> Tensor:
        return self._stream_value(self._us_critic, td)

    def collect_rollout_step(self, obs_td: TensorDict, step):
        out = super().collect_rollout_step(obs_td, step)
        with torch.no_grad():
            self.experience_buffer.update_data("upper_value", step, self._us_value(obs_td))
        return out

    @torch.no_grad()
    def record_rollout_step(self, next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step):
        super().record_rollout_step(next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step)
        r = sum(w * extras[f"raw_r/{k}"] for k, w in self.config.split_stream.terms.items()).float()
        self.experience_buffer.update_data("upper_rewards", step, r)
        self.experience_buffer.update_data("next_upper_value", step, self._us_value(next_obs_td) * (1 - terminated.float()).unsqueeze(-1))

    # ------------------------------------------------------------------ advantages
    @torch.no_grad()
    def compute_advantages(self):
        out = super().compute_advantages()
        b, un = self.experience_buffer, lambda v: v.squeeze(-1) / self._us_unit
        v = un(b.upper_value)
        g = discount_values(b.dones, v, b.upper_rewards, un(b.next_upper_value), self.gamma, self.tau)
        b.batch_update_data("upper_returns", (g + v) * self._us_unit)
        b.batch_update_data("upper_advantages", g)
        return out

    @torch.no_grad()
    def pre_process_dataset(self):
        super().pre_process_dataset()
        c, b = self.config.split_stream, self.experience_buffer
        g = b.upper_advantages.clone()
        g = g - g.mean(1, keepdim=True)                                          # [steps, envs]
        z = (g / g.std().clamp_min(1e-6)).clamp(-c.clamp, c.clamp)
        on = float(self._us_epochs >= c.warmup_epochs)
        self._ua_main = b.advantages.clone()                                     # A before a subclass changes it (upper_style.py trunk outputs)
        b.batch_update_data("upper_advantages", on * (c.gain * z + c.main_mix * b.advantages))
        ret = b.upper_returns
        self._us_log = {"split_stream/reward_mean": b.upper_rewards.mean().item(), "split_stream/advantage_std": g.std().item(), "split_stream/on": on, "split_stream/value_mean": b.upper_value.mean().item(), "split_stream/return_mean": ret.mean().item(),
                        "split_stream/critic_explained": (1 - (ret - b.upper_value.squeeze(-1)).var() / ret.var().clamp_min(1e-9)).item()}
        if hasattr(self, "_adv_norm_log"):
            self._adv_norm_log.update(self._us_log)
        self._us_epochs += 1

    # ------------------------------------------------------------------ optimisation
    def actor_step(self, batch_dict) -> Tuple[Tensor, Dict]:
        feats = []
        hook = self._us_last.register_forward_hook(lambda m, i, o: feats.append(i[0]))
        try:
            batch_td = self.actor(TensorDict(batch_dict, batch_size=batch_dict["action"].shape[0]))
        finally:
            hook.remove()
        if len(feats) != 1:
            raise RuntimeError(f"split_stream: the actor's last layer ran {len(feats)} times in one forward pass")
        loss_r, loss_u, clip_r, clip_u = split_ppo_loss(
            batch_td["mean_action"], feats[0], self._us_last.weight, self._us_last.bias, self._us_scale, batch_dict["mean_action"], batch_dict["action"],
            torch.exp(self.actor.logstd).detach(), batch_dict["advantages"], batch_dict["upper_advantages"], self._us_idx, self.e_clip)
        extra, extra_log = self.calculate_extra_actor_loss(batch_td)
        loss = loss_r + loss_u + extra
        zero = torch.zeros((), device=self.device)
        return loss, {"actor/ppo_loss": loss_r.detach(), "actor/upper_loss": loss_u.detach(), "actor/bounds_loss": zero, "actor/extra_loss": extra.detach(),
                      "actor/entropy_loss": zero, "actor/clip_frac": clip_r, "actor/upper_clip_frac": clip_u, "losses/actor_loss": loss.detach(), **extra_log}

    def _stream_critic_step(self, batch_dict, critic, opt, name: str) -> Dict:
        """one step of a stream's critic on <name>_returns / <name>_value (clipped value loss as PPO's critic)."""
        v = self._stream_value(critic, TensorDict(batch_dict, batch_size=batch_dict["action"].shape[0]))
        ret, old = batch_dict[f"{name}_returns"].unsqueeze(-1), batch_dict[f"{name}_value"]
        loss = (ret - v).pow(2)
        if self.config.clip_critic_loss:
            loss = torch.max(loss, (old + (v - old).clamp(-self.config.e_clip, self.config.e_clip) - ret).pow(2))
        loss = loss.mean()
        opt.zero_grad(set_to_none=True)
        self.fabric.backward(loss)
        log = handle_model_grad_clipping(config=self.config, fabric=self.fabric, model=critic, optimizer=opt, model_name=f"{name}_critic")
        opt.step()
        log[f"losses/{name}_critic_loss"] = loss.detach()
        return log

    def perform_optimization_step(self, batch_dict, batch_idx: int) -> Dict:
        log = super().perform_optimization_step(batch_dict, batch_idx)
        log.update(self._stream_critic_step(batch_dict, self._us_critic, self._us_opt, "upper"))
        return log
