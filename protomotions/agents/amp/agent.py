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
"""Adversarial Motion Priors (AMP) agent implementation.

This module implements the AMP algorithm which extends PPO with a discriminator
network that provides style rewards. The discriminator learns to distinguish between
agent and reference motion data, encouraging the agent to produce naturalistic movements
while accomplishing tasks.

Key Classes:
    - AMP: Main AMP agent class extending PPO

References:
    Peng et al. "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control" (2021)
"""

import torch
import logging

from torch import Tensor
from tensordict import TensorDict
from lightning.fabric import Fabric
from protomotions.utils.hydra_replacement import instantiate

from protomotions.agents.utils.replay_buffer import ReplayBuffer
from protomotions.agents.amp.model import AMPModel
from protomotions.envs.base_env.env import BaseEnv
from protomotions.agents.utils.normalization import RewardRunningMeanStd
from protomotions.agents.ppo.agent import PPO
from protomotions.agents.ppo.utils import discount_values
from protomotions.agents.amp.config import AMPAgentConfig
from protomotions.agents.amp.expert_speed import ExpertSpeedSampler
from pathlib import Path
from typing import Optional, Dict, Tuple

from protomotions.agents.utils.training import handle_model_grad_clipping

log = logging.getLogger(__name__)


class AMP(PPO):
    """Adversarial Motion Priors (AMP) agent.

    Extends PPO with a discriminator network that learns to distinguish between
    agent and reference motion data. The discriminator provides a style reward that
    encourages the agent to produce motions with similar characteristics to the
    reference dataset. This enables training agents that perform tasks while
    maintaining natural motion styles.

    The agent combines task rewards with discriminator-based style rewards:
    - Task reward: From environment (e.g., reaching a target)
    - Style reward: From discriminator (similarity to reference motions)

    Args:
        fabric: Lightning Fabric instance for distributed training.
        env: Environment instance with motion library for reference data.
        config: AMP-specific configuration including discriminator parameters.
        root_dir: Optional root directory for saving outputs.

    Attributes:
        amp_replay_buffer: Replay buffer storing agent transitions for discriminator training.
        discriminator: Network that distinguishes agent from reference motions.

    Example:
        >>> fabric = Fabric(devices=4)
        >>> env = Mimic(config, robot_config, simulator_config, device)
        >>> agent = AMP(fabric, env, config)
        >>> agent.setup()
        >>> agent.train()

    Note:
        Requires environment with motion library (motion_lib) for sampling reference data.
    """

    # -----------------------------
    # Initialization and Setup
    # -----------------------------
    config: AMPAgentConfig

    def __init__(
        self, fabric: Fabric, env: BaseEnv, config, root_dir: Optional[Path] = None
    ):
        super().__init__(fabric, env, config, root_dir=root_dir)
        self.amp_replay_buffer = ReplayBuffer(
            self.config.amp_parameters.discriminator_replay_size, device=self.device
        )
        self.num_cumulative_bad_transitions = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int32
        )
        self._region_key = getattr(self.config.amp_parameters, "region_weight_key", None)
        self._region_mean = None                                   # running style reward of well-covered commands
        self._disc_loss = getattr(self.config.amp_parameters, "discriminator_loss", "bce")   # 2026-12-21: "bce" | "lsgan"
        if self._disc_loss not in ("bce", "lsgan"):
            raise ValueError(f"amp_parameters.discriminator_loss {self._disc_loss!r}: expected 'bce' or 'lsgan'")
        self._amp_gain_ema = None                                  # advantage_stream_balance: smoothed gain (None = no value yet)
        self._disc_mask_key = getattr(self.config.amp_parameters, "discriminator_mask_key", None)
        if self._disc_mask_key is not None and self.fabric.world_size > 1:
            raise NotImplementedError("amp_parameters.discriminator_mask_key: single process only (a rank without a valid sample "
                                      "would skip the gather of the observation normaliser)")
        self._expert_speed_sampler = None                          # expert_min_speed: built at the first use (evaluation needs no pack)
        if self.config.normalize_rewards:
            self.running_amp_reward_norm = RewardRunningMeanStd(
                shape=(1,),
                fabric=self.fabric,
                gamma=self.gamma,
                device=self.device,
                clamp_value=self.config.normalized_reward_clamp_value,
            )
        else:
            self.running_amp_reward_norm = None

    def create_optimizers(self, model: AMPModel):
        super().create_optimizers(model)
        discriminator_optimizer = instantiate(
            self.config.model.discriminator_optimizer,
            params=list(model._discriminator.parameters()),
        )
        self.discriminator, self.discriminator_optimizer = self.fabric.setup(
            model._discriminator, discriminator_optimizer
        )
        disc_critic_optimizer = instantiate(
            self.config.model.disc_critic_optimizer,
            params=list(model._disc_critic.parameters()),
        )
        self.disc_critic, self.disc_critic_optimizer = self.fabric.setup(
            model._disc_critic, disc_critic_optimizer
        )

    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        self.discriminator_optimizer.load_state_dict(
            state_dict["discriminator_optimizer"]
        )
        self.disc_critic_optimizer.load_state_dict(
            state_dict["disc_critic_optimizer"]
        )
        if self._region_key is not None and state_dict.get("amp_region_mean") is not None:
            self._region_mean = state_dict["amp_region_mean"].to(self.device)
        if getattr(self.config.amp_parameters, "advantage_stream_balance", False):
            self._amp_gain_ema = state_dict.get("amp_advantage_gain_ema")            # absent in a parent without the option
        if self.config.normalize_rewards:
            self.running_amp_reward_norm.load_state_dict(
                state_dict["running_amp_reward_norm"]
            )

    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        state_dict["discriminator_optimizer"] = (
            self.discriminator_optimizer.state_dict()
        )
        state_dict["disc_critic_optimizer"] = self.disc_critic_optimizer.state_dict()
        if self._region_key is not None:
            state_dict["amp_region_mean"] = self._region_mean
        if getattr(self.config.amp_parameters, "advantage_stream_balance", False):
            state_dict["amp_advantage_gain_ema"] = self._amp_gain_ema
        if self.config.normalize_rewards:
            state_dict["running_amp_reward_norm"] = (
                self.running_amp_reward_norm.state_dict()
            )
        return state_dict

    # -----------------------------
    # Experience Buffer and Dataset Processing
    # -----------------------------
    def register_algorithm_experience_buffer_keys(self):
        super().register_algorithm_experience_buffer_keys()
        self.experience_buffer.register_key("amp_rewards")
        if self.config.normalize_rewards:
            self.experience_buffer.register_key("unnormalized_amp_rewards")

        value_shape = getattr(self.experience_buffer, "value").shape[2:]
        self.experience_buffer.register_key("next_disc_value", shape=value_shape)
        self.experience_buffer.register_key("disc_returns")
        if self.config.normalize_rewards:
            self.experience_buffer.register_key("unnormalized_disc_value", shape=value_shape)
            self.experience_buffer.register_key("unnormalized_next_disc_value", shape=value_shape)

    def update_disc_replay_buffer(self, data_dict):
        buf_size = self.amp_replay_buffer.get_buffer_size()
        buf_total_count = len(self.amp_replay_buffer)

        values = list(data_dict.values())
        numel = values[0].shape[0]

        for i in range(1, len(values)):
            assert numel == values[i].shape[0]

        full = (self.amp_replay_buffer._is_full if getattr(self.config.amp_parameters, "discriminator_replay_fix", False)
                else buf_total_count > buf_size)   # old upstream condition, never true (see config)
        if full:
            keep_probs = (
                torch.ones(numel, device=self.device)
                * self.config.amp_parameters.discriminator_replay_keep_prob
            )
            keep_mask = torch.bernoulli(keep_probs) == 1.0
            for k, v in data_dict.items():
                data_dict[k] = v[keep_mask]

        if numel > buf_size:
            rand_idx = torch.randperm(numel)
            rand_idx = rand_idx[:buf_size]
            for k, v in data_dict.items():
                data_dict[k] = v[rand_idx]

        self.amp_replay_buffer.store(data_dict)

    @torch.no_grad()
    def process_dataset(self, dataset):
        discriminator_keys = list(self.model._discriminator.in_keys)
        stored_keys = discriminator_keys + ([self._region_key] if self._region_key is not None else [])
        if self._disc_mask_key is not None:
            if self._disc_mask_key not in dataset:
                raise KeyError(f"amp_parameters.discriminator_mask_key {self._disc_mask_key!r} is not in the experience buffer: add an "
                               f"observation component of that name to the env config (observation_components) and to model.in_keys")
            stored_keys += [k for k in [self._disc_mask_key] if k not in stored_keys]

        num_samples = dataset[discriminator_keys[0]].shape[0]

        if len(self.amp_replay_buffer) == 0:
            replay_disc_obs = {}
            for key in stored_keys:
                replay_disc_obs[key] = dataset[key]
        else:
            replay_disc_obs = self.amp_replay_buffer.sample(num_samples)

        expert_disc_obs = self.get_expert_disc_obs(num_samples)

        discriminator_training_data_dict = {}
        for key in discriminator_keys:
            discriminator_training_data_dict[f"agent_{key}"] = dataset[key]
            discriminator_training_data_dict[f"replay_{key}"] = replay_disc_obs[key]
            discriminator_training_data_dict[f"expert_{key}"] = expert_disc_obs[key]

        if self._region_key is not None:
            discriminator_training_data_dict["region_w_current"] = dataset[self._region_key][:, 0]
            discriminator_training_data_dict["region_w_stored"] = replay_disc_obs[self._region_key][:, 0]
        if self._disc_mask_key is not None:                        # names without agent_ / replay_ / expert_ (see discriminator_step)
            discriminator_training_data_dict["disc_mask_current"] = self.flat_mask(dataset[self._disc_mask_key], self._disc_mask_key)
            discriminator_training_data_dict["disc_mask_stored"] = self.flat_mask(replay_disc_obs[self._disc_mask_key], self._disc_mask_key)

        dataset.update(discriminator_training_data_dict)

        # Add observations to the disc replay buffer
        disc_data_dict = {}
        for key in stored_keys:
            disc_data_dict[key] = dataset[key]
        self.update_disc_replay_buffer(disc_data_dict)

        return super().process_dataset(dataset)

    @staticmethod
    def flat_mask(mask: Tensor, key: str) -> Tensor:
        """[N] or [N, 1] -> float [N]."""
        if mask.dim() == 2 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.dim() != 1:
            raise ValueError(f"discriminator_mask_key {key!r}: shape {tuple(mask.shape)}, expected [N] or [N, 1]")
        return mask.float()

    def get_expert_disc_obs(self, num_samples: int):
        """Build expert observations from motion library for discriminator training.
        
        Iterates over reference_obs_components defined in AMPAgentConfig
        and uses them to compute demo observations from sampled motions.
        
        reference_obs_components uses MdpComponent format::

            {
                "historical_max_coords_obs": MdpComponent(
                    compute_func=compute_historical_max_coords_from_motion_lib,
                    dynamic_vars={},  # Agent injects params
                    static_params={"history_steps": 16},
                ),
            }

        The agent injects motion_lib, motion_ids, motion_times, and dt parameters
        at runtime since these are not available in EnvContext.
        """
        min_speed = float(getattr(self.config.amp_parameters, "expert_min_speed", 0.0))
        if min_speed > 0:
            if self._expert_speed_sampler is None:
                self._expert_speed_sampler = ExpertSpeedSampler(self.motion_lib, self.motion_manager, min_speed)
            motion_ids, motion_times = self._expert_speed_sampler.sample(num_samples)
        else:
            motion_ids = self.motion_manager.sample_n_motion_ids(num_samples)
            motion_times = self.motion_manager.sample_time(motion_ids)

        ref_obs_components = self.config.reference_obs_components or {}
        
        if not ref_obs_components:
            raise ValueError(
                "AMP requires reference_obs_components to be defined in AMPAgentConfig. "
                "Use MdpComponent instances (agent injects motion_lib params at runtime)."
            )
        
        all_demo_obs = {}
        
        # Iterate over reference observation components (MdpComponent format)
        for obs_name, router in ref_obs_components.items():
            # Extract compute_func and static params from MdpComponent
            fn = router.get_compute_func()
            params = router.get_params().copy()
            
            # Inject required motion lib parameters at runtime
            # These are not available in EnvContext, so agent provides them
            obs = fn(
                motion_lib=self.motion_lib,
                motion_ids=motion_ids,
                motion_times=motion_times,
                dt=self.env.simulator.dt,
                **params,
            )
            all_demo_obs[obs_name] = obs.view(num_samples, -1)
        
        # Filter to only keys the discriminator uses
        expert_obs = {}
        for key, value in all_demo_obs.items():
            if key in self.discriminator.in_keys:
                expert_obs[key] = value

        return expert_obs

    # -----------------------------
    # Reward Calculation
    # -----------------------------
    def post_env_step_modifications(self, dones, terminated, extras):
        """Add AMP-specific discriminator-based termination."""

        discriminator_termination = (
            self.num_cumulative_bad_transitions
            >= self.config.amp_parameters.discriminator_max_cumulative_bad_transitions
        )

        terminated = terminated | discriminator_termination
        dones = dones | terminated

        extras["amp_cumulative_bad_transitions"] = self.num_cumulative_bad_transitions
        extras["amp_discriminator_termination"] = discriminator_termination

        return dones, terminated, extras

    @torch.no_grad()
    def record_rollout_step(
        self,
        next_obs_td,
        actions,
        rewards,
        dones,
        terminated,
        done_indices,
        extras,
        step,
    ):
        super().record_rollout_step(
            next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step
        )

        disc_logits = self.discriminator(next_obs_td)[
            self.discriminator.config.out_keys[0]
        ]
        amp_rewards = self.discriminator.compute_disc_reward(disc_logits, loss_type=self._disc_loss).flatten()
        bad_transition = (
            amp_rewards < self.config.amp_parameters.discriminator_reward_threshold
        )
        self.num_cumulative_bad_transitions[bad_transition] += 1
        self.num_cumulative_bad_transitions[~bad_transition] = 0

        if len(done_indices) > 0:
            self.num_cumulative_bad_transitions[done_indices] = 0

        next_disc_value = self.disc_critic(next_obs_td)[self.disc_critic.config.out_keys[0]]
        next_disc_value = next_disc_value * (1 - terminated.float()).unsqueeze(-1)
        self.experience_buffer.update_data("next_disc_value", step, next_disc_value)

        if self._region_key is not None:
            amp_rewards = self.region_style_reward(
                amp_rewards, next_obs_td[self._region_key],
                None if self._disc_mask_key is None else self.flat_mask(next_obs_td[self._disc_mask_key], self._disc_mask_key))
        if self.config.normalize_rewards:
            self.running_amp_reward_norm.record_reward(amp_rewards, terminated)
        self.experience_buffer.update_data("amp_rewards", step, amp_rewards)

    def region_style_reward(self, reward: Tensor, region: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """gate * (w r + (1 - w) m); see AMPParametersConfig.region_weight_key. mask (discriminator_mask_key): m takes the samples with
        mask > 0.5 only, because the discriminator is not trained on the others (a standing command has w = 1)."""
        w, gate = region[:, 0], region[:, 1]
        known = (w >= 0.5).float()
        if mask is not None:
            known = known * (mask > 0.5).float()
        mean = (reward * known).sum() / known.sum().clamp_min(1.0)
        if self._region_mean is None:
            self._region_mean = torch.where(known.sum() > 0, mean, reward.mean())
        else:
            self._region_mean = torch.where(known.sum() > 0, 0.99 * self._region_mean + 0.01 * mean, self._region_mean)
        return gate * (w * reward + (1 - w) * self._region_mean)

    @torch.no_grad()
    def normalize_rewards_in_buffer(self):
        super().normalize_rewards_in_buffer()
        if not self.config.normalize_rewards:
            return

        amp_rewards = self.experience_buffer.amp_rewards
        self.experience_buffer.batch_update_data(
            "unnormalized_amp_rewards", amp_rewards.clone()
        )
        self.experience_buffer.batch_update_data(
            "amp_rewards", self.running_amp_reward_norm.normalize(amp_rewards)
        )

        disc_value = self.experience_buffer.disc_value
        unnorm_disc_value = self.running_amp_reward_norm.normalize(
            disc_value, un_norm=True
        )
        self.experience_buffer.batch_update_data("unnormalized_disc_value", unnorm_disc_value)

        next_disc_value = self.experience_buffer.next_disc_value
        unnorm_next_disc_value = self.running_amp_reward_norm.normalize(
            next_disc_value, un_norm=True
        )
        self.experience_buffer.batch_update_data(
            "unnormalized_next_disc_value", unnorm_next_disc_value
        )

    @staticmethod
    def robust_scale(x: Tensor, max_samples: int = 1_000_000) -> Tensor:
        """Half the 16-84 percentile width (= the SD of a normal distribution); evenly subsampled above max_samples (the size
        limit of torch.quantile is 2**24)."""
        x = x.detach().flatten().float()
        if x.numel() > max_samples:
            x = x[:: -(-x.numel() // max_samples)]
        q = torch.quantile(x, torch.tensor([0.16, 0.84], device=x.device))
        return 0.5 * (q[1] - q[0])

    def amp_advantage_mask(self, like: Tensor) -> Optional[Tensor]:
        """advantage_mask_key: the observation stored with each rollout step, shaped as the advantages (None = option off)."""
        key = getattr(self.config.amp_parameters, "advantage_mask_key", None)
        if key is None:
            return None
        mask = getattr(self.experience_buffer, key, None)
        if mask is None:
            raise KeyError(f"amp_parameters.advantage_mask_key {key!r} is not in the experience buffer: add an observation "
                           f"component of that name to the env config (observation_components) and to model.in_keys")
        mask = mask.float()
        if mask.dim() == like.dim() + 1 and mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        if mask.shape != like.shape:
            raise ValueError(f"advantage_mask_key {key!r}: shape {tuple(mask.shape)}, expected {tuple(like.shape)} (one value per env)")
        return mask

    def balance_amp_advantage(self, task_part: Tensor, disc_advantages: Tensor, mask: Tensor = None) -> Tuple[Tensor, Dict]:
        """advantage_stream_balance: (discriminator_reward_w x gain x disc_advantages, log). task_part = task advantage x
        task_reward_w (left as it is). A weight of 0 or a task stream without spread gives no ratio: gain 1, EMA untouched.
        mask: both scales over the samples with mask > 0.5; fewer than 2 such samples: the last gain (1 at the start), EMA untouched.
        The mask itself is applied by the caller; the logged share is that of the masked-in samples."""
        eps = 1e-8
        p = self.config.amp_parameters
        w_task, w_disc = float(self.config.task_reward_w), float(p.discriminator_reward_w)
        used = (mask > 0.5) if mask is not None else None
        if used is None:
            s_part, s_disc = self.robust_scale(task_part), self.robust_scale(disc_advantages)
        elif int(used.sum()) >= 2:
            s_part, s_disc = self.robust_scale(task_part[used]), self.robust_scale(disc_advantages[used])
        else:
            s_part = s_disc = torch.zeros((), device=task_part.device)
        if self.fabric.world_size > 1 and torch.distributed.is_initialized():        # same gain on every rank
            both = torch.stack([s_part, s_disc])
            torch.distributed.all_reduce(both)
            s_part, s_disc = (both / self.fabric.world_size).unbind()
        s_part, s_disc = s_part.item(), s_disc.item()
        s_task = s_part / w_task if w_task > 0 else 0.0
        gain, capped = 1.0, 0.0
        if w_task > 0 and w_disc > 0 and s_task > eps:
            raw = s_task / max(s_disc, eps)
            capped = float(raw > p.advantage_balance_max_gain)
            raw = min(raw, float(p.advantage_balance_max_gain))
            self._amp_gain_ema = raw if self._amp_gain_ema is None else 0.9 * self._amp_gain_ema + 0.1 * raw
            gain = self._amp_gain_ema
        elif w_task > 0 and w_disc > 0 and self._amp_gain_ema is not None:
            gain = self._amp_gain_ema
        amp_part = disc_advantages * w_disc * gain
        s_amp = s_disc * w_disc * gain
        log_dict = {"adv_norm/balance_gain": gain, "adv_norm/balance_task_robust_scale": s_task,
                    "adv_norm/balance_amp_robust_scale": s_disc, "adv_norm/balance_gain_capped": capped,
                    "adv_norm/balance_amp_share": s_amp / (s_amp + s_part) if s_amp + s_part > 0 else 0.0}
        return amp_part, log_dict

    @torch.no_grad()
    def compute_advantages(self):
        advantages_dict = super().compute_advantages()
        dones = self.experience_buffer.dones

        if self.config.normalize_rewards:
            disc_rewards = self.experience_buffer.unnormalized_amp_rewards
            disc_values = self.experience_buffer.unnormalized_disc_value.squeeze(-1)
            disc_next_values = self.experience_buffer.unnormalized_next_disc_value.squeeze(-1)
        else:
            disc_rewards = self.experience_buffer.amp_rewards
            disc_values = self.experience_buffer.disc_value.squeeze(-1)
            disc_next_values = self.experience_buffer.next_disc_value.squeeze(-1)

        disc_advantages = discount_values(
            dones, disc_values, disc_rewards, disc_next_values, self.gamma, self.tau
        )
        disc_returns = disc_advantages + disc_values

        if self.config.normalize_rewards:
            disc_returns = self.running_amp_reward_norm.normalize(disc_returns)

        self.experience_buffer.batch_update_data("disc_returns", disc_returns)

        # log only (2026-12-16): size of the two advantage streams before they are added (both in raw reward units and
        # already multiplied by task_reward_w / discriminator_reward_w); the sum is normalised once in pre_process_dataset
        amp_part = disc_advantages * self.config.amp_parameters.discriminator_reward_w
        balance_log = {}
        mask = self.amp_advantage_mask(disc_advantages)
        if getattr(self.config.amp_parameters, "advantage_stream_balance", False):
            amp_part, balance_log = self.balance_amp_advantage(advantages_dict["advantages"], disc_advantages, mask)
        if mask is not None:
            amp_part = amp_part * mask
            balance_log["adv_norm/amp_mask_mean"] = mask.mean().item()
        self._stream_log = {"adv_norm/task_stream_std": advantages_dict["advantages"].std().item(),
                            "adv_norm/amp_stream_std": amp_part.std().item(), **balance_log}
        advantages_dict["advantages"] = advantages_dict["advantages"] + amp_part
        return advantages_dict

    @torch.no_grad()
    def pre_process_dataset(self):
        super().pre_process_dataset()
        if hasattr(self, "_adv_norm_log") and hasattr(self, "_stream_log"):
            self._adv_norm_log.update(self._stream_log)

    # -----------------------------
    # Optimization
    # -----------------------------
    def perform_optimization_step(self, batch_dict, batch_idx: int) -> Dict:
        iter_log_dict = super().perform_optimization_step(batch_dict, batch_idx)

        disc_critic_loss, disc_critic_loss_dict = self.disc_critic_step(batch_dict)
        iter_log_dict.update(disc_critic_loss_dict)
        self.disc_critic_optimizer.zero_grad(set_to_none=True)
        self.fabric.backward(disc_critic_loss)
        disc_critic_grad_clip_dict = handle_model_grad_clipping(
            config=self.config,
            fabric=self.fabric,
            model=self.disc_critic,
            optimizer=self.disc_critic_optimizer,
            model_name="disc_critic",
        )
        iter_log_dict.update(disc_critic_grad_clip_dict)
        self.disc_critic_optimizer.step()

        if batch_idx % self.config.amp_parameters.discriminator_optimization_ratio == 0:
            discriminator_loss, discriminator_loss_dict = self.discriminator_step(
                batch_dict
            )
            iter_log_dict.update(discriminator_loss_dict)
            self.discriminator_optimizer.zero_grad(set_to_none=True)
            self.fabric.backward(discriminator_loss)
            discriminator_grad_clip_dict = handle_model_grad_clipping(
                config=self.config,
                fabric=self.fabric,
                model=self.discriminator,
                optimizer=self.discriminator_optimizer,
                model_name="discriminator",
            )
            iter_log_dict.update(discriminator_grad_clip_dict)
            self.discriminator_optimizer.step()

        return iter_log_dict

    def disc_critic_step(self, batch_dict) -> Tuple[Tensor, Dict]:
        batch_td = TensorDict(batch_dict, batch_size=batch_dict["action"].shape[0])
        batch_td = self.disc_critic(batch_td)
        values = batch_td[self.disc_critic.config.out_keys[0]]

        if self.config.clip_critic_loss:
            disc_critic_loss_unclipped = (
                values - batch_dict["disc_returns"].unsqueeze(-1)
            ).pow(2)
            v_clipped = batch_dict["disc_value"] + torch.clamp(
                values - batch_dict["disc_value"],
                -self.config.e_clip,
                self.config.e_clip,
            )
            disc_critic_loss_clipped = (
                v_clipped - batch_dict["disc_returns"].unsqueeze(-1)
            ).pow(2)
            disc_critic_loss_max = torch.max(
                disc_critic_loss_unclipped, disc_critic_loss_clipped
            )
            disc_critic_loss = disc_critic_loss_max.mean()
        else:
            disc_critic_loss = (
                (batch_dict["disc_returns"].unsqueeze(-1) - values).pow(2).mean()
            )

        log_dict = {"losses/disc_critic_loss": disc_critic_loss.detach()}
        return disc_critic_loss, log_dict

    def discriminator_step(self, batch_dict):
        # The PPO minibatch can be smaller than the configured discriminator batch,
        # in which case the slices below are shorter than that config value. The
        # TensorDicts must follow the data, the way the batch TensorDict above
        # already takes its size from the tensors it holds.
        discriminator_batch_size = min(
            self.config.amp_parameters.discriminator_batch_size,
            batch_dict["action"].shape[0],
        )
        agent_obs = {}
        for key in batch_dict.keys():
            if "agent_" in key:
                agent_obs[key.replace("agent_", "")] = batch_dict[key][
                    : self.config.amp_parameters.discriminator_batch_size
                ]
        replay_obs = {}
        for key in batch_dict.keys():
            if "replay_" in key:
                replay_obs[key.replace("replay_", "")] = batch_dict[key][
                    : self.config.amp_parameters.discriminator_batch_size
                ]
        expert_obs = {}
        for key in batch_dict.keys():
            if "expert_" in key:
                expert_obs[key.replace("expert_", "")] = batch_dict[key][
                    : self.config.amp_parameters.discriminator_batch_size
                ]
                expert_obs[key.replace("expert_", "")].requires_grad_(True)

        # discriminator_mask_key: only the valid agent / replay samples go on (before any forward pass, which updates the normaliser)
        mask_key = getattr(self.config.amp_parameters, "discriminator_mask_key", None)
        agent_on = replay_on = agent_off_obs = None
        if mask_key is not None:
            agent_on = batch_dict["disc_mask_current"][:discriminator_batch_size] > 0.5
            replay_on = batch_dict["disc_mask_stored"][:discriminator_batch_size] > 0.5
            agent_off_obs = {k: v[~agent_on] for k, v in agent_obs.items()}
            agent_obs = {k: v[agent_on] for k, v in agent_obs.items()}
            replay_obs = {k: v[replay_on] for k, v in replay_obs.items()}

        if self.config.amp_parameters.conditional_discriminator:
            negative_expert_obs = self.produce_negative_expert_obs(batch_dict)

        expert_obs_td = TensorDict(
            expert_obs, batch_size=discriminator_batch_size
        )
        expert_obs_td = self.discriminator(expert_obs_td)
        expert_logits = expert_obs_td[self.discriminator.config.out_keys[0]]

        expert_norm_obs = []
        for key in expert_obs_td.keys():
            if "norm_" in key:
                expert_norm_obs.append(expert_obs_td[key])

        def logits_of(obs):
            n = next(iter(obs.values())).shape[0]
            if n == 0:                                             # every sample masked: no forward pass (the normaliser would get NaN)
                return expert_logits.new_zeros((0, *expert_logits.shape[1:]))
            return self.discriminator(TensorDict(obs, batch_size=n))[self.discriminator.config.out_keys[0]]

        agent_logits = logits_of(agent_obs)
        replay_logits = logits_of(replay_obs)

        if self.config.amp_parameters.conditional_discriminator:
            negative_expert_obs_td = TensorDict(
                negative_expert_obs,
                batch_size=discriminator_batch_size,
            )
            negative_expert_obs_td = self.discriminator(negative_expert_obs_td)
            negative_expert_logits = negative_expert_obs_td[
                self.discriminator.config.out_keys[0]
            ]

        # Per-sample losses (2026-12-21 option amp_parameters.discriminator_loss):
        #   bce   (default, unchanged): expert -log sigmoid(d), agent / replay / negative softplus(d) = -log(1 - sigmoid(d))
        #   lsgan (Peng et al. 2021 AMP): expert (d - 1)^2, agent / replay / negative (d + 1)^2 (least-squares targets +1 / -1)
        # The region weighting, the 0.5 averaging, the gradient penalty (on expert samples) and both weight decays are the same.
        if self._disc_loss == "lsgan":
            pos_fn = lambda d: (d - 1.0).pow(2)
            neg_fn = lambda d: (d + 1.0).pow(2)
        else:
            pos_fn = lambda d: -torch.nn.functional.logsigmoid(d)
            neg_fn = torch.nn.functional.softplus
        expert_loss = pos_fn(expert_logits).mean()
        avg = lambda x: x.mean() if x.numel() else x.sum()         # 0 instead of NaN without a valid sample (discriminator_mask_key)
        if self._region_key is not None:
            def weighted(logits, w, on):
                w = w[: logits.shape[0]] if on is None else w[: on.shape[0]][on]
                return (w * neg_fn(logits).flatten()).sum() / w.sum().clamp_min(1e-6)
            unlabeled_loss = weighted(agent_logits, batch_dict["region_w_current"], agent_on)
            replay_loss = weighted(replay_logits, batch_dict["region_w_stored"], replay_on)
        else:
            unlabeled_loss = avg(neg_fn(agent_logits))
            replay_loss = avg(neg_fn(replay_logits))
        if self.config.amp_parameters.conditional_discriminator:
            neg_loss = neg_fn(negative_expert_logits).mean()

        if self.config.amp_parameters.conditional_discriminator:
            neg_loss = 0.5 * (unlabeled_loss + replay_loss + neg_loss)
        else:
            neg_loss = 0.5 * (unlabeled_loss + replay_loss)
        class_loss = 0.5 * (expert_loss + neg_loss)

        # Gradient penalty
        disc_grad = torch.autograd.grad(
            expert_logits,
            expert_norm_obs,
            grad_outputs=torch.ones_like(expert_logits),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        disc_grad_norm = torch.sum(torch.square(disc_grad), dim=-1)
        disc_grad_penalty = torch.mean(disc_grad_norm)
        grad_loss: Tensor = (
            self.config.amp_parameters.discriminator_grad_penalty * disc_grad_penalty
        )

        if self.config.amp_parameters.discriminator_weight_decay > 0:
            all_weight_params = self.discriminator.all_discriminator_weights()
            total: Tensor = sum([p.pow(2).sum() for p in all_weight_params])
            weight_decay_loss: Tensor = (
                total * self.config.amp_parameters.discriminator_weight_decay
            )
        else:
            weight_decay_loss = torch.tensor(0.0, device=self.device)
            total = torch.tensor(0.0, device=self.device)

        if self.config.amp_parameters.discriminator_logit_weight_decay > 0:
            logit_params = self.discriminator.logit_weights()
            logit_total = sum([p.pow(2).sum() for p in logit_params])
            logit_weight_decay_loss: Tensor = (
                logit_total
                * self.config.amp_parameters.discriminator_logit_weight_decay
            )
        else:
            logit_weight_decay_loss = torch.tensor(0.0, device=self.device)
            logit_total = torch.tensor(0.0, device=self.device)

        loss = grad_loss + class_loss + weight_decay_loss + logit_weight_decay_loss

        with torch.no_grad():
            pos_acc = self.compute_pos_acc(expert_logits)
            agent_acc = self.compute_neg_acc(agent_logits) if agent_logits.numel() else avg(agent_logits)
            replay_acc = self.compute_neg_acc(replay_logits) if replay_logits.numel() else avg(replay_logits)
            neg_acc = 0.5 * (agent_acc + replay_acc)

            log_dict = {
                "losses/discriminator_loss": loss.detach(),
                "discriminator/pos_acc": pos_acc.detach(),
                "discriminator/agent_acc": agent_acc.detach(),
                "discriminator/replay_acc": replay_acc.detach(),
                "discriminator/neg_acc": neg_acc.detach(),
                "discriminator/grad_penalty": disc_grad_penalty.detach(),
                "discriminator/grad_loss": grad_loss.detach(),
                "discriminator/class_loss": class_loss.detach(),
                "discriminator/l2_logit_total": logit_total.detach(),
                "discriminator/l2_logit_loss": logit_weight_decay_loss.detach(),
                "discriminator/l2_total": total.detach(),
                "discriminator/l2_loss": weight_decay_loss.detach(),
                "discriminator/expert_logit_mean": expert_logits.detach().mean(),
                "discriminator/agent_logit_mean": avg(agent_logits.detach()),
                "discriminator/replay_logit_mean": avg(replay_logits.detach()),
            }
            if self._disc_loss == "lsgan":                       # reward scale of the samples just judged, r in [0, 1]
                log_dict["discriminator/agent_reward_mean"] = avg(self.discriminator.compute_disc_reward(
                    agent_logits.detach(), loss_type="lsgan"))
                log_dict["discriminator/expert_reward_mean"] = self.discriminator.compute_disc_reward(
                    expert_logits.detach(), loss_type="lsgan").mean()
            if mask_key is not None:
                log_dict.update(self.masked_group_log(agent_logits.detach(), agent_off_obs))
            if self.config.amp_parameters.conditional_discriminator:
                log_dict["discriminator/negative_expert_logit_mean"] = (
                    negative_expert_logits.detach().mean()
                )
                log_dict["discriminator/negative_logit_mean"] = 0.5 * (
                    log_dict["discriminator/agent_logit_mean"]
                    + log_dict["discriminator/replay_logit_mean"]
                    + log_dict["discriminator/negative_expert_logit_mean"]
                )
            else:
                log_dict["discriminator/negative_logit_mean"] = 0.5 * (
                    log_dict["discriminator/agent_logit_mean"]
                    + log_dict["discriminator/replay_logit_mean"]
                )

        return loss, log_dict

    # -----------------------------
    # Discriminator Metrics and Utility
    # -----------------------------
    @torch.no_grad()
    def masked_group_log(self, walk_logits: Tensor, stand_obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """discriminator_mask_key, log only: accuracy / logit of the agent samples used (walk) and left out (stand), and the style reward of
        the used ones. The left-out samples get a forward pass in eval mode, so the normaliser does not move. A group without a
        sample gives no key (the epoch mean then runs over the other minibatches)."""
        out = {}
        if walk_logits.numel():
            out["discriminator/agent_acc_walk"] = self.compute_neg_acc(walk_logits)
            out["discriminator/agent_logit_walk"] = walk_logits.mean()
            out["discriminator/agent_reward_walk"] = self.discriminator.compute_disc_reward(walk_logits, loss_type=self._disc_loss).mean()
        n = next(iter(stand_obs.values())).shape[0]
        if n:
            modes = [(m, m.training) for m in self.discriminator.modules()]        # per module: the Fabric wrapper's own flag can differ
            self.discriminator.eval()
            try:
                logits = self.discriminator(TensorDict(stand_obs, batch_size=n))[self.discriminator.config.out_keys[0]]
            finally:
                for m, training in modes:
                    m.training = training
            out["discriminator/agent_acc_stand"] = self.compute_neg_acc(logits)
            out["discriminator/agent_logit_stand"] = logits.mean()
        return out

    @staticmethod
    def compute_pos_acc(positive_logit: Tensor) -> Tensor:
        return (positive_logit > 0).float().mean()

    @staticmethod
    def compute_neg_acc(negative_logit: Tensor) -> Tensor:
        return (negative_logit < 0).float().mean()

    # -----------------------------
    # Termination and Logging
    # -----------------------------
    def terminate_early(self):
        self._should_stop = True

    def post_epoch_logging(self, training_log_dict):
        training_log_dict["rewards/amp_rewards"] = (
            self.experience_buffer.amp_rewards.mean()
        )
        if self._region_key is not None:
            region = getattr(self.experience_buffer, self._region_key)
            training_log_dict["amp_region/weight_mean"] = region[..., 0].mean().item()
            training_log_dict["amp_region/low_weight_fraction"] = (region[..., 0] < 0.5).float().mean().item()
            training_log_dict["amp_region/gated_fraction"] = (region[..., 1] < 0.5).float().mean().item()
            training_log_dict["amp_region/reward_mean_known"] = float(self._region_mean)
        if self.config.normalize_rewards:
            training_log_dict["rewards/unnormalized_amp_rewards"] = (
                self.experience_buffer.unnormalized_amp_rewards.mean().item()
            )

        super().post_epoch_logging(training_log_dict)
