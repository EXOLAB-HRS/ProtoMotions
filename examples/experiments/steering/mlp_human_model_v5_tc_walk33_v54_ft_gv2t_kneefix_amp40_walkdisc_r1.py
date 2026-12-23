# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 WALKDISC r1 (2026-12-23). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 with exactly
ONE idea changed, the discriminator compares like with like (two amp_parameters + the expert cadence condition):
  1. discriminator_mask_key "amp_walk_mask": agent and replay samples under a standing command enter neither the discriminator loss nor its
     observation normaliser (amp40 already gives them no AMP advantage);
  2. expert_min_speed 0.3 m/s: expert samples only where the centred 0.5 s mean pelvis speed is >= 0.3 m/s;
  3. expert cadence_cond = the commanded ratio (1.0) instead of the frame's own label. This line trains with cadence_ratio_fixed 1.0, so the
     policy side is always exactly 1.0 while 98 % of the walking expert frames are not: the condition only told the two sides apart (K3 e850:
     the logit of the same policy samples is lowest at 1.0, -0.06, and +0.13 at 0.8), a value the policy cannot change.
Why: ~27 % of the expert samples of the AMASS pack are below 0.3 m/s (clip starts / ends) and ~19 % of the policy samples have a standing
command. Standing is what the discriminator separates best (logit -0.47, 97-98 % detected, against -0.05 to -0.11 and 72-82 % in steady
walking without action noise), so its capacity and input normalisation go to a phase that is masked out of the advantage anyway.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 as _a40
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 import *  # noqa: F401,F403

DISC_MASK_KEY = "amp_walk_mask"
EXPERT_MIN_SPEED = 0.3
EXPERT_CADENCE_RATIO = 1.0


def agent_config(robot_cfg, env_cfg, args):
    cfg = _a40.agent_config(robot_cfg, env_cfg, args)
    cfg.amp_parameters.discriminator_mask_key = DISC_MASK_KEY
    cfg.amp_parameters.expert_min_speed = EXPERT_MIN_SPEED
    fixed = env_cfg.control_components["steering"].cadence_ratio_fixed
    if fixed != EXPERT_CADENCE_RATIO:
        raise ValueError(f"walkdisc: expert cadence condition {EXPERT_CADENCE_RATIO} needs the same cadence_ratio_fixed, got {fixed}")
    cfg.reference_obs_components["cadence_cond"].static_params["fixed_ratio"] = EXPERT_CADENCE_RATIO
    return cfg
