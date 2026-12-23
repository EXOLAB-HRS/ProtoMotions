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
"""Configuration classes for AMP (Adversarial Motion Priors) agent.

This module defines configurations for the AMP algorithm which uses a discriminator
to learn motion priors from reference motions.
"""

from typing import List, Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from protomotions.envs.mdp_component import MdpComponent

from protomotions.agents.common.config import ModuleContainerConfig
from protomotions.agents.ppo.config import (
    PPOModelConfig,
    PPOAgentConfig,
    OptimizerConfig,
)
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class AMPParametersConfig:
    """Configuration for AMP-specific hyperparameters."""

    conditional_discriminator: bool = field(
        default=False,
        metadata={"help": "Whether to use conditional discriminator based on motion state."}
    )

    discriminator_reward_w: float = field(
        default=1.0,
        metadata={"help": "Weight for discriminator reward in total reward.", "min": 0.0}
    )

    discriminator_weight_decay: float = field(
        default=0.0001,
        metadata={"help": "L2 weight decay for discriminator parameters.", "min": 0.0}
    )
    discriminator_logit_weight_decay: float = field(
        default=0.01,
        metadata={"help": "Weight decay specifically for discriminator logit layer.", "min": 0.0}
    )
    discriminator_batch_size: int = field(
        default=4096,
        metadata={"help": "Batch size for discriminator training.", "min": 1}
    )
    discriminator_grad_penalty: float = field(
        default=5.0,
        metadata={"help": "Gradient penalty coefficient for discriminator stability.", "min": 0.0}
    )
    discriminator_optimization_ratio: int = field(
        default=1,
        metadata={"help": "Ratio of discriminator updates to policy updates.", "min": 1}
    )

    discriminator_replay_keep_prob: float = field(
        default=0.01,
        metadata={"help": "Probability to keep samples in replay buffer.", "min": 0.0, "max": 1.0}
    )
    # 2026-10-30 (user decision, Human Controller): the upstream condition `len(buffer) > buffer_size` is never true
    # (ReplayBuffer.__len__ is capped at its size), so keep_prob never applied and the replay held only the newest
    # ~1.5 epochs. True (default for new runs) applies keep_prob once the buffer is full; False reproduces runs before it.
    # human_model_v5.0 teacher (2026-12-09): observation key [N, 2] = (region weight w of the COMMAND, style gate). None = off.
    # Style reward r' = gate * (w r + (1 - w) m), m = running mean (0.99) of r over samples with w >= 0.5. Discriminator loss of
    # agent and replay samples = sum(w softplus(D)) / sum(w); expert samples and the gradient penalty are unchanged. w is stored
    # in the replay buffer with its sample (e11_amass_pack_v50_r3 README section 6).
    region_weight_key: Optional[str] = None
    discriminator_replay_fix: bool = field(
        default=True,
        metadata={"help": "Apply discriminator_replay_keep_prob once the replay buffer is full (False = old upstream bug)."}
    )
    discriminator_replay_size: int = field(
        default=200000,
        metadata={"help": "Maximum size of discriminator replay buffer.", "min": 1}
    )

    # 2026-12-21 (gv2t LSGAN option): "bce" (default, unchanged) = binary cross-entropy, reward -log(1 - sigmoid(d));
    # "lsgan" = Peng et al. 2021 AMP least squares, loss E_expert[(d - 1)^2] + E_agent/replay[(d + 1)^2] (same 0.5 averaging,
    # region weighting, grad penalty on expert samples and weight decays as bce), reward max(0, 1 - 0.25 (d - 1)^2) in [0, 1].
    discriminator_loss: str = field(
        default="bce",
        metadata={"help": "Discriminator loss / reward form: 'bce' (default) or 'lsgan' (Peng et al. 2021)."}
    )

    # 2026-12-22 (gv2t focus3 option, default off = unchanged): the summed PPO advantage is A_task x task_reward_w + A_disc x
    # discriminator_reward_w, both in raw reward units; in the gv2t runs their SDs are 21.6 and 0.185, so AMP is ~1 % of the update
    # whatever the weights say. True multiplies the AMP part (never the task part) by gain = robust scale(A_task) / robust scale(A_disc)
    # (half the 16-84 percentile width, EMA 0.9, capped), so the two parts have robust scales task_reward_w : discriminator_reward_w.
    advantage_stream_balance: bool = field(
        default=False,
        metadata={"help": "Scale the discriminator advantage to the task advantage's robust scale before the reward weights apply."}
    )
    advantage_balance_max_gain: float = field(
        default=200.0,
        metadata={"help": "Upper limit of the discriminator advantage gain (advantage_stream_balance).", "min": 0.0}
    )

    # 2026-12-22 (default None = unchanged): observation key [N] or [N, 1] with a weight in [0, 1] (e.g. "amp_walk_mask", 0 = standing
    # command: the AMASS walking pack says nothing about quiet standing). The AMP part of the advantage is multiplied by it; the disc
    # critic's returns are not. With advantage_stream_balance both robust scales use the samples with mask > 0.5 only.
    advantage_mask_key: Optional[str] = None

    # 2026-12-23 (default None = unchanged): observation key [N] or [N, 1] in [0, 1] (e.g. "amp_walk_mask"). Agent and replay samples with a
    # value <= 0.5 are left out of the discriminator update: no forward pass in training mode, so neither the loss nor the running
    # observation normaliser sees them (the rollout reward pass runs in eval mode and never updates the normaliser). The value is stored
    # in the replay buffer with its sample. With region_weight_key the region weights of the remaining samples are renormalised, and the
    # running mean reward m takes the remaining samples only. Single process only.
    discriminator_mask_key: Optional[str] = None

    # 2026-12-23 (default 0 = unchanged): > 0 draws expert samples only from the part of each clip whose centred 0.5 s mean horizontal
    # pelvis speed is >= this value (m/s). Clip weights are kept (0 for a clip without such a part); the time is uniform over that part.
    expert_min_speed: float = field(
        default=0.0,
        metadata={"help": "Lowest centred 0.5 s mean horizontal pelvis speed (m/s) of the expert samples; 0 = every frame.", "min": 0.0}
    )

    # Termination: a transition is 'bad' when its UNNORMALISED style reward (before region weighting and reward normalisation)
    # is below this value, on the scale of discriminator_loss: bce reward in [0, -log 1e-4 = 9.2], lsgan reward in [0, 1].
    # A value <= 0 never triggers (the reward is >= 0).
    discriminator_reward_threshold: float = field(
        default=0.05,
        metadata={"help": "Threshold for discriminator reward termination.", "min": 0.0, "max": 1.0}
    )
    discriminator_max_cumulative_bad_transitions: int = field(
        default=10,
        metadata={"help": "Max bad transitions before termination.", "min": 1}
    )


@dataclass
class DiscriminatorConfig(ModuleContainerConfig):
    """Configuration for AMP Discriminator network."""

    _target_: str = "protomotions.agents.amp.model.Discriminator"
    out_keys: List[str] = field(
        default_factory=lambda: ["disc_logits"],
        metadata={"help": "Output key for discriminator logits."}
    )


@dataclass
class AMPModelConfig(PPOModelConfig):
    """Configuration for AMP Model (Actor-Critic with Discriminator)."""

    _target_: str = "protomotions.agents.amp.model.AMPModel"
    discriminator: DiscriminatorConfig = field(
        default_factory=DiscriminatorConfig,
        metadata={"help": "Discriminator network for motion prior learning."}
    )
    discriminator_optimizer: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(lr=1e-4),
        metadata={"help": "Optimizer settings for discriminator."}
    )
    disc_critic: ModuleContainerConfig = field(
        default_factory=ModuleContainerConfig,
        metadata={"help": "Critic network for discriminator reward."}
    )
    disc_critic_optimizer: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(lr=1e-4),
        metadata={"help": "Optimizer settings for discriminator critic."}
    )


@dataclass
class AMPAgentConfig(PPOAgentConfig):
    """Main configuration class for AMP Agent."""

    _target_: str = "protomotions.agents.amp.agent.AMP"

    model: AMPModelConfig = field(
        default_factory=AMPModelConfig,
        metadata={"help": "AMP model configuration including discriminator."}
    )

    amp_parameters: AMPParametersConfig = field(
        default_factory=AMPParametersConfig,
        metadata={"help": "AMP-specific training parameters."}
    )

    reference_obs_components: Dict[str, "MdpComponent"] = field(
        default_factory=dict,
        metadata={"help": "MdpComponent instances for computing reference motion features. Agent injects motion_lib params at runtime."}
    )
