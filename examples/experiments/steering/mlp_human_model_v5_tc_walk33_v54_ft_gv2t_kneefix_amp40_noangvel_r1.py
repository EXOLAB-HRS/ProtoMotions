# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 NOANGVEL r1 (2026-12-24). Candidate, no version name. = mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 with exactly
ONE change: the discriminator does not see the pelvis angular velocity (include_root_ang_vel False, agent and expert side; input 79 -> 73).
Why: the exploration noise of training shakes the pelvis (frame-to-frame change of its angular velocity 0.37 -> 1.27 rad/s, K3 e850, 1.0 m/s), and
that shake tells policy from human whatever the gait looks like: the trained discriminator detects 74 % of the policy samples with the evaluation's
noise and 98 % with the training noise. For discriminators trained afresh on the training-noise rollout, 8 deg more flexion of both knees raises the AMP
reward by +0.052 with this input and by +0.066 without it (+0.083 at the evaluation's noise); one seed each, human-plant-v2 output/261223/e04_amp_disc_cue_test.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 as _a40
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_r1 import *  # noqa: F401,F403

DISC_KEY = "disc_local_obs"
DISC_ROOT_ANG_VEL = False


def env_config(robot_cfg, args):
    cfg = _a40.env_config(robot_cfg, args)
    cfg.observation_components[DISC_KEY].static_params["include_root_ang_vel"] = DISC_ROOT_ANG_VEL
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    cfg = _a40.agent_config(robot_cfg, env_cfg, args)
    cfg.reference_obs_components[DISC_KEY].static_params["include_root_ang_vel"] = DISC_ROOT_ANG_VEL
    return cfg
