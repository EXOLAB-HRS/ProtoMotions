# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS2 CHAIN-AMP NOARM GP20 r1 (2026-12-22). Candidate, no version name. Fine-tune from the gv2t_focus_r1 run's last.ckpt.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_noarm_r1 with exactly ONE change: discriminator_grad_penalty 5 -> 20
(LSGAN, lr 2.5e-5, logit wd 0.05, fresh discriminator, no-arm chain input 97 all unchanged).
Why: noarm_r1 still reaches discriminator accuracy 0.999 within ~50 epochs and the AMP reward falls 0.50 -> 0.14; Peng et al. 2021
(AMP) use LSGAN with gradient penalty weight 10 (higher for some tasks). A stronger penalty keeps the style reward's gradient.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_noarm_r1 as _n
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus2_chainamp_noarm_r1 import *  # noqa: F401,F403

DISC_GRAD_PENALTY = 20.0


def agent_config(robot_cfg, env_cfg, args):
    cfg = _n.agent_config(robot_cfg, env_cfg, args)
    cfg.amp_parameters.discriminator_grad_penalty = DISC_GRAD_PENALTY
    return cfg
