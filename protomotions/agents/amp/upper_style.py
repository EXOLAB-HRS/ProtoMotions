# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Force stream agent + a second, small judge for the arms and the neck (candidate, 2026-12-29, no version name; human-plant-v2 output/261229/e04_upper_body_amp).
New file: AMP / PPO / SplitStreamAMP / ForceStreamAMP are not changed.

Why: the AMP discriminator has not seen the neck, the head or the arms since 2026-12-22 (it told them apart at once and its reward then fell for the legs too). All arm motion since then came from
hand-written terms, one angle at a time: neck 30 deg forward, left upper arm turned 60 deg inward. Here a judge that sees ONLY neck, head and arms (envs/obs/upper_style.py) is compared with
people's walking (the AMP motion pack), and its reward moves ONLY the head and arm outputs U (the last-layer rows of split_stream). The leg outputs keep their signals; the main judge is unchanged.

  x' = (x - people's mean) / sqrt(people's variance + noise^2) + noise;  noise: Gaussian, SD `noise` (0.07 = about 4 deg) on every direction cosine / angle, for people AND the policy, drawn anew each
       time. Without it one exact detail of the pack (the retargeting splits neck = head) tells the two apart for ever.
  judge D: least squares, people +1, policy -1 (half the present rollout, half a store of old ones), gradient penalty on people's samples, L2 on the last layer
  r = (clamp(D, -2, 2) + 2) / 4: a straight line, so the reward still has a slope when the policy is far away (max(0, 1 - 0.25 (D - 1)^2) is flat at D = -1). D = 0, cannot tell: r = 0.5.
  walking command only (mask_key), others get the mean of the walking ones and do not enter the judge's training.
  G_s = GAE of r with its own critic (as the other streams);  G_t = GAE of the head and arm terms (split_stream), both minus their mean over the environments at each step
  G = share * G_s / SD(G_s) + (1 - share) * G_t / SD(G_t)     then as before: A_U = gain * clamp(G / SD(G)) + main_mix * A
  For the first warmup_epochs only the judge and its critic learn; G = G_t until then.
Saved as "upper_style", outside "model": evaluation loads the same keys as before.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

from protomotions.agents.amp.expert_speed import ExpertSpeedSampler
from protomotions.agents.amp.force_stream import ForceStreamAMP, ForceStreamAMPAgentConfig
from protomotions.agents.ppo.utils import discount_values
from protomotions.envs.obs.upper_style import compute_upper_style_obs_from_motion_lib


@dataclass
class UpperStyleConfig:
    obs_key: str = "upper_style_obs"
    mask_key: str = "amp_walk_mask"
    static: Dict = field(default_factory=dict)          # chains, trunk, hips, frame_steps (envs/obs/upper_style.py upper_style_ids)
    share: float = 0.7
    noise: float = 0.07
    hidden: Tuple[int, ...] = (256, 128)
    lr: float = 5e-5
    grad_penalty: float = 10.0
    logit_weight_decay: float = 0.05
    batch_size: int = 4096
    replay_size: int = 200000
    expert_min_speed: float = 0.3                        # m/s, centred 0.5 s mean of the pelvis speed: no standing part of a clip
    warmup_epochs: int = 25
    value_range: float = 4.0


@dataclass
class UpperStyleAMPAgentConfig(ForceStreamAMPAgentConfig):
    _target_: str = "protomotions.agents.amp.upper_style.UpperStyleAMP"
    upper_style: UpperStyleConfig = field(default_factory=UpperStyleConfig)


def style_reward(d: torch.Tensor) -> torch.Tensor:
    return (d.clamp(-2.0, 2.0) + 2.0) / 4.0


def make_judge(dim: int, hidden) -> torch.nn.Sequential:
    layers: List[torch.nn.Module] = []
    for h in hidden:
        layers += [torch.nn.Linear(dim, h), torch.nn.ReLU()]
        dim = h
    last = torch.nn.Linear(dim, 1)
    torch.nn.init.uniform_(last.weight, -0.05, 0.05)
    torch.nn.init.zeros_(last.bias)
    return torch.nn.Sequential(*layers, last)


def judge_loss(judge, people: torch.Tensor, policy: torch.Tensor, grad_penalty: float, logit_weight_decay: float):
    """(loss, D people, D policy, squared gradient norm); inputs already normalised and with noise"""
    people = people.detach().requires_grad_(True)
    dp = judge(people)[:, 0]
    da = judge(policy.detach())[:, 0]
    g = torch.autograd.grad(dp.sum(), people, create_graph=True)[0].square().sum(-1).mean()
    loss = 0.5 * ((dp - 1).square().mean() + (da + 1).square().mean()) + grad_penalty * g + logit_weight_decay * judge[-1].weight.square().sum()
    return loss, dp.detach(), da.detach(), g.detach()


def mix_advantages(terms: torch.Tensor, style: torch.Tensor, share: float) -> torch.Tensor:
    """[steps, envs]; each minus its mean over the environments at each step, unit SD, weights 1 - share and share"""
    t, s = (x - x.mean(1, keepdim=True) for x in (terms, style))
    return (1.0 - share) * t / t.std().clamp_min(1e-6) + share * s / s.std().clamp_min(1e-6)


class UpperStyleAMP(ForceStreamAMP):
    def _ua_key(self):
        c = self.config.upper_style
        return dict(static={k: [list(x) if isinstance(x, (list, tuple)) else x for x in v] for k, v in c.static.items()}, hidden=list(c.hidden), noise=c.noise, value_range=c.value_range)

    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        self._ua_saved = state_dict.get("upper_style")
        if self._ua_saved is not None and self._ua_saved["key"] != self._ua_key():
            print("[upper_style] the judge of the checkpoint sees something else: not used, a new one starts", flush=True)
            self._ua_saved = None

    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        if hasattr(self, "_ua_judge"):
            state_dict["upper_style"] = dict(judge=self._ua_judge.state_dict(), judge_optimizer=self._ua_judge_opt.state_dict(), critic=self._ua_critic.state_dict(), critic_optimizer=self._ua_opt.state_dict(),
                                             mean=self._ua_mean, sd=self._ua_sd, warm_epochs=self._ua_epochs, key=self._ua_key())
        return state_dict

    # ------------------------------------------------------------------ setup
    @torch.no_grad()
    def _ua_people(self, n: int):
        ids, times = self._ua_sampler.sample(n)
        return compute_upper_style_obs_from_motion_lib(self.motion_lib, ids, times, self.env.simulator.dt, **self.config.upper_style.static).float()

    def _ua_norm(self, x):
        return (x + self.config.upper_style.noise * torch.randn_like(x) - self._ua_mean) / self._ua_sd

    def _us_setup(self):
        super()._us_setup()
        c = self.config.upper_style
        if not 0.0 <= c.share <= 1.0 or c.noise <= 0 or not c.static:
            raise ValueError(f"upper_style: {c}")
        self._ua_sampler = ExpertSpeedSampler(self.motion_lib, self.motion_manager, c.expert_min_speed)
        x = self._ua_people(20000)
        self._ua_mean, self._ua_sd = x.mean(0), (x.var(0) + c.noise ** 2).sqrt()
        self._ua_judge = make_judge(x.shape[1], c.hidden).to(self.device)
        self._ua_judge_opt = torch.optim.Adam(self._ua_judge.parameters(), lr=c.lr)
        self._ua_critic, self._ua_opt = self._stream_critic()
        self._ua_unit = c.value_range * (1.0 - self.gamma)
        self._ua_store, self._ua_stored, self._ua_at = torch.zeros(c.replay_size, x.shape[1], device=self.device), 0, 0
        self._ua_epochs, self._ua_stats, s = 0, [], getattr(self, "_ua_saved", None)
        if s is not None:
            self._ua_judge.load_state_dict(s["judge"]); self._ua_judge_opt.load_state_dict(s["judge_optimizer"])
            self._ua_critic.load_state_dict(s["critic"]); self._ua_opt.load_state_dict(s["critic_optimizer"])
            self._ua_mean, self._ua_sd, self._ua_epochs = s["mean"].to(self.device), s["sd"].to(self.device), int(s["warm_epochs"])
        print(f"[upper_style] judge of neck, head and arms: {x.shape[1]} inputs, share {c.share:g} of the head and arm signal, noise {c.noise:g} (about {57.2958 * c.noise:.1f} deg), warm-up {c.warmup_epochs} epochs, "
              f"judge {'loaded' if s is not None else 'new'}", flush=True)

    def register_algorithm_experience_buffer_keys(self):
        super().register_algorithm_experience_buffer_keys()
        shape = getattr(self.experience_buffer, "value").shape[2:]
        for k in ("style_value", "next_style_value"):
            self.experience_buffer.register_key(k, shape=shape)
        for k in ("style_rewards", "style_returns"):
            self.experience_buffer.register_key(k)

    # ------------------------------------------------------------------ rollout
    def collect_rollout_step(self, obs_td, step):
        out = super().collect_rollout_step(obs_td, step)
        with torch.no_grad():
            self.experience_buffer.update_data("style_value", step, self._stream_value(self._ua_critic, obs_td))
        return out

    @torch.no_grad()
    def record_rollout_step(self, next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step):
        super().record_rollout_step(next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step)
        c = self.config.upper_style
        r = style_reward(self._ua_judge(self._ua_norm(next_obs_td[c.obs_key]))[:, 0])
        on = self.flat_mask(next_obs_td[c.mask_key], c.mask_key) > 0.5
        r = torch.where(on, r, (r * on).sum() / on.sum().clamp_min(1) if bool(on.any()) else torch.full_like(r[0], 0.5))
        self.experience_buffer.update_data("style_rewards", step, r)
        self.experience_buffer.update_data("next_style_value", step, self._stream_value(self._ua_critic, next_obs_td) * (1 - terminated.float()).unsqueeze(-1))

    # ------------------------------------------------------------------ advantages
    @torch.no_grad()
    def compute_advantages(self):
        out = super().compute_advantages()
        c, b, un = self.config.upper_style, self.experience_buffer, lambda v: v.squeeze(-1) / self._ua_unit
        v = un(b.style_value)
        g = discount_values(b.dones, v, b.style_rewards, un(b.next_style_value), self.gamma, self.tau)
        b.batch_update_data("style_returns", (g + v) * self._ua_unit)
        on = self._ua_epochs >= c.warmup_epochs
        t = b.upper_advantages.clone()
        if on:
            b.batch_update_data("upper_advantages", mix_advantages(t, g, c.share))
        ret = b.style_returns
        s = torch.stack(self._ua_stats).mean(0).tolist() if self._ua_stats else [0.0] * 5      # the judge's steps of the last epoch
        self._ua_log = {"upper_style/on": float(on), "upper_style/reward_mean": b.style_rewards.mean().item(), "upper_style/advantage_std": (g - g.mean(1, keepdim=True)).std().item(),
                        "upper_style/corr_with_terms": torch.corrcoef(torch.stack([t.flatten(), g.flatten()]))[0, 1].item(),
                        "upper_style/critic_explained": (1 - (ret - b.style_value.squeeze(-1)).var() / ret.var().clamp_min(1e-9)).item(),
                        **{f"upper_style/{k}": x for k, x in zip(("d_people", "d_policy", "acc_people", "acc_policy", "grad_sq"), s)}}
        self._ua_stats = []
        return out

    @torch.no_grad()
    def pre_process_dataset(self):
        super().pre_process_dataset()
        c, b = self.config.upper_style, self.experience_buffer
        if hasattr(self, "_adv_norm_log"):
            self._adv_norm_log.update(self._ua_log)
        self._ua_pool = self._ua_people(8 * c.batch_size)                         # people's samples of this epoch
        x = getattr(b, c.obs_key).flatten(0, 1)
        x = x[self.flat_mask(getattr(b, c.mask_key).flatten(0, 1), c.mask_key) > 0.5]
        x = x[torch.randperm(len(x), device=x.device)[:8192]]                      # store of old rollouts: 8192 states of each epoch
        i = (self._ua_at + torch.arange(len(x), device=x.device)) % c.replay_size
        self._ua_store[i] = x
        self._ua_at, self._ua_stored = int((self._ua_at + len(x)) % c.replay_size), min(self._ua_stored + len(x), c.replay_size)
        self._ua_epochs += 1

    # ------------------------------------------------------------------ optimisation
    def _ua_judge_step(self, batch_dict):
        c = self.config.upper_style
        x = batch_dict[c.obs_key][self.flat_mask(batch_dict[c.mask_key], c.mask_key) > 0.5][: c.batch_size // 2]
        if self._ua_stored:
            x = torch.cat([x, self._ua_store[torch.randint(self._ua_stored, (c.batch_size - len(x),), device=self.device)]])
        if len(x) < 2:
            return
        p = self._ua_pool[torch.randint(len(self._ua_pool), (c.batch_size,), device=self.device)]
        loss, dp, da, g = judge_loss(self._ua_judge, self._ua_norm(p), self._ua_norm(x), c.grad_penalty, c.logit_weight_decay)
        self._ua_judge_opt.zero_grad(set_to_none=True)
        loss.backward()
        self._ua_judge_opt.step()
        self._ua_stats.append(torch.stack([dp.mean(), da.mean(), (dp > 0).float().mean(), (da < 0).float().mean(), g]))

    def perform_optimization_step(self, batch_dict, batch_idx: int) -> Dict:
        log = super().perform_optimization_step(batch_dict, batch_idx)
        log.update(self._stream_critic_step(batch_dict, self._ua_critic, self._ua_opt, "style"))
        self._ua_judge_step(batch_dict)
        return log
