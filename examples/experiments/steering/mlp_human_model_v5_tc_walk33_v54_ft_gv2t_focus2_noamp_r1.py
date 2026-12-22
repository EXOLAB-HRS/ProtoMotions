# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T FOCUS2 NO-AMP r1 (2026-12-22). Candidate, no version name. Fine-tune from the gv2t_focus_r1 run's last.ckpt.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 (every term, weight and setting; ws pack; ws344 adapter arm shift unchanged,
ARM_SHIFT_SCHEDULE None) with two changes:
  1. upper2_focus 1.0 (protected): the focus scoring of human_target_focus.py, 0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1), on the
     ht_upper features thorax_pelvis_rotation_rom and shoulder_abduction_mean (steering option focus_extra_terms ("upper2_focus",)).
     (No ht_upper feature is called thorax_rotation_rom; thorax_pelvis_rotation_rom = range of the thorax-pelvis transverse rotation.)
  2. AMP reward weight 0 (amp_parameters.discriminator_reward_w 0.4 -> 0): the style advantage enters the PPO advantage as
     disc_advantages x discriminator_reward_w (protomotions/agents/amp/agent.py compute_advantages), so it contributes 0. The
     discriminator and disc critic still train (logged, no effect on the policy); style-reward termination stays off (threshold -1).
     Task weight 0.6 kept (the summed advantage is normalised, so the task scale does not matter).
Why: separates what the task terms alone give against gv2t_focus2_chainamp_r1 (same task terms + a chain-orientation AMP).
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 as _f
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus_r1 import *  # noqa: F401,F403
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_focus import FOCUS_EXTRA
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

FOCUS2_WEIGHTS = {"upper2_focus": 1.0}
AMP_REWARD_W = 0.0
ARM_SHIFT_SCHEDULE = None


def add_focus2(cfg):
    assert set(FOCUS2_WEIGHTS) <= set(FOCUS_EXTRA), FOCUS2_WEIGHTS
    cfg.control_components["steering"] = dataclasses.replace(cfg.control_components["steering"],
                                                             focus_extra_terms=tuple(FOCUS2_WEIGHTS))
    for k, w in FOCUS2_WEIGHTS.items():
        assert k not in cfg.reward_components, k
        cfg.reward_components[k] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path("ht_" + k)},
                                                static_params={"weight": w})
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum,
                                                protected_terms=tuple(cfg.reward_curriculum.protected_terms) + tuple(FOCUS2_WEIGHTS))
    return cfg


def env_config(robot_cfg, args):
    return add_focus2(_f.env_config(robot_cfg, args))


def agent_config(robot_cfg, env_cfg, args):
    cfg = _f.agent_config(robot_cfg, env_cfg, args)
    cfg.amp_parameters.discriminator_reward_w = AMP_REWARD_W
    return cfg
