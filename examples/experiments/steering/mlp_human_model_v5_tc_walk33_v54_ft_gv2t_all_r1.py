# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T ALL r1 (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets). Candidate, no version name.
"All fixes" line on top of mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 (gv2t terms and weights unchanged):
  F1 focus terms knee_landing_focus 1.0 / head_focus 1.0 / thorax_focus 0.6 (protected; human_target_focus.py), = gv2t_focus_r1
  F2 ws344 adapter arm shift scaled 1 -> 0 over the first 15M env steps (ws_arm_shift_scale_schedule), = gv2t_focus_noshift_r1
  F5 linear part for the kernel-only terms: human_angles / human_moments / trunk_posture (split_score_linear_mix 0.5, span 8) and
     head_angular_stability (linear_mix 0.5, span 8): s = (1 - m) K + m clamp(1 - |z| / span, 0, 1). Why: in the gv2t runs
     human_angles sits flat at ~0.41 and head_angular_stability at ~0.18 (kernels saturated, ~no slope).
  F3 AMP revive ("ampfix"): AMP pack = AMASS (amass_pack_v50_r3_nosoft), discriminator ALWAYS started fresh (whatever the start
     checkpoint), discriminator_grad_penalty 5 -> 20, discriminator lr 1e-4 -> 2.5e-5, discriminator_logit_weight_decay 0.01 -> 0.05.
     Why: the discriminator saturates in the gv2t runs (agent_acc ~0.999, AMP reward ~0.007). Task 0.6 / AMP 0.4 unchanged.
The launcher sets the forked checkpoint's discriminator optimizer lr to the recipe's (the saved param_groups would otherwise keep 1e-4).
gv2t_allnoamp_r1 = this recipe without the three F3 hyper-parameters (same AMASS pack, same fresh discriminator): isolates F3.
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 as _g
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 import *  # noqa: F401,F403
from protomotions.envs.mdp_component import MdpComponent

ARM_SHIFT_SCHEDULE = 15_000_000                                   # F2
SPLIT_MIX, SPLIT_SPAN = 0.5, 8.0                                  # F5
HEAD_ANG_MIX, HEAD_ANG_SPAN = 0.5, 8.0                            # F5
AMPFIX = dict(discriminator_grad_penalty=20.0, discriminator_lr=2.5e-5, discriminator_logit_weight_decay=0.05)   # F3
FRESH_DISCRIMINATOR = True                                        # F3: fresh even when the start checkpoint already uses AMASS
MOTION_TAG = "amass_pack_v50_r3_nosoft"


def add_linear_slopes(cfg):
    cfg.control_components["steering"] = dataclasses.replace(cfg.control_components["steering"], split_score_linear_mix=SPLIT_MIX,
                                                             split_score_span=SPLIT_SPAN)
    ha = cfg.reward_components["head_angular_stability"]
    cfg.reward_components["head_angular_stability"] = MdpComponent(
        compute_func=ha.compute_func, dynamic_vars=dict(ha.dynamic_vars),
        static_params={**ha.static_params, "linear_mix": HEAD_ANG_MIX, "span": HEAD_ANG_SPAN})
    return cfg


def env_config(robot_cfg, args):
    return add_linear_slopes(add_focus(_g.env_config(robot_cfg, args), ARM_SHIFT_SCHEDULE))


def apply_ampfix(cfg, fix):
    if fix:
        cfg.amp_parameters.discriminator_grad_penalty = fix["discriminator_grad_penalty"]
        cfg.amp_parameters.discriminator_logit_weight_decay = fix["discriminator_logit_weight_decay"]
        cfg.model.discriminator_optimizer.lr = fix["discriminator_lr"]
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    return apply_ampfix(_g.agent_config(robot_cfg, env_cfg, args), AMPFIX)
