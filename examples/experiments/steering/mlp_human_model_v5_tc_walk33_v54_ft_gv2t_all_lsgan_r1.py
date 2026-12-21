# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T ALL LSGAN r1 (2026-12-21). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1 (F1 + F2 + F5 + F3, AMASS pack, fresh discriminator) with the discriminator
trained with the least-squares loss of Peng et al. 2021 (AMP) instead of binary cross-entropy:
  loss    0.5 (E_expert[(d - 1)^2] + 0.5 (E_agent[(d + 1)^2] + E_replay[(d + 1)^2])) + w_gp E_expert[||grad_x d||^2] + weight decays
  reward  r = max(0, 1 - 0.25 (d - 1)^2) in [0, 1]
Episode termination by the style reward stays OFF (discriminator_reward_threshold -1, max_cumulative_bad_transitions 2**30, from the parent
recipe; the launcher checks it: with the AMPParametersConfig default 0.05 an LSGAN run would end episodes whenever d < -0.95).
(amp_parameters.discriminator_loss = "lsgan"; protomotions/agents/amp/agent.py discriminator_step, model.py compute_disc_reward).
Why: in the running gv2t runs the BCE discriminator saturates (agent_acc 0.986-0.994) and the BCE reward -log(1 - sigmoid(d)) = softplus(d)
goes to ~0 (unnormalised AMP reward 0.03-0.07) although the grad penalty is 20, lr 2.5e-5 and logit weight decay 0.05. The LSGAN
reward stays graded where the agent sits (d near -1 -> 0, between -1 and +1 -> 0 ... 1) instead of vanishing exponentially.
Changed from gv2t_all_r1: discriminator_loss bce -> lsgan; discriminator_grad_penalty 20 -> 5 (review 12-21: our penalty term is
w_gp E||grad||^2 next to a HALVED class loss; Peng writes (w_gp / 2) E||grad||^2 next to an un-halved loss with w_gp 10, i.e. 2.5 on our
scale; 5 = the IsaacGymEnvs / ASE AMP default with this same loss structure; 10 would have been 4 x Peng). Kept: discriminator lr 2.5e-5,
logit weight decay 0.05, fresh discriminator, task 0.6 / AMP 0.4, region weighting, discriminator input (777: whole body, 2 history steps
+ cadence condition).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1 as _all
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1 import *  # noqa: F401,F403

DISC_LOSS = "lsgan"
AMPFIX = dict(discriminator_grad_penalty=5.0, discriminator_lr=2.5e-5, discriminator_logit_weight_decay=0.05)   # F3, w_gp = Peng's scale


def agent_config(robot_cfg, env_cfg, args):
    cfg = _all.apply_ampfix(_all._g.agent_config(robot_cfg, env_cfg, args), AMPFIX)
    cfg.amp_parameters.discriminator_loss = DISC_LOSS
    return cfg
