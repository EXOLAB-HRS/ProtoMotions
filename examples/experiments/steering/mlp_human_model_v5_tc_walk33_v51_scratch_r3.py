# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Walking teacher on human_model_v5.1, scratch r3 (2026-12-16): scratch r2 + ONE change, the weights of three human target terms.
Run name vic4-tc-walk33-v51fit-cadA-posture08-w3-scratch-r3-s<seed>; launcher and record: human-controller
output/261216/e05_teacher_v51_consistency.

Why (user 12-16: the reward has to put joint angles and joint torques into the human range; W2 above exact W1 speed since 11-09):
  s3202 (scratch r1) ended with human_angles 0.41, human_moments 0.35, ground_force 0.67 while speed 0.80 and cadence 0.76.
  The policy advantage is 0.6 x GAE(task reward) + 0.4 x GAE(AMP reward), both in raw reward units, normalised once as a sum
  (review 12-16); inside the task reward the terms count by these weights. In r2 the three terms hold 1.4 of 6.1 (23 %); one posture signal is worth 0.2, the whole angle term 0.5. Knee shape from rms 4 SD to 2 SD
  raises human_angles by 0.022 (e02_reward_consistency_audit, s3202 values): 0.011 of reward at weight 0.5, against 0.067 for
  one posture signal going from 1.5 to 0.5 SD, the size of change that moved within two hours in job 10038.
Weights: human_angles 0.5 -> 1.5, human_moments 0.5 -> 1.0, ground_force 0.4 -> 0.8 (sum 6.1 -> 8.0, the three terms 41 %).
  Engineering choice (no data-derived value exists for a reward weight); the form of every term is unchanged.
  A per-signal form with a linear share was tried on paper first and rejected: for the s3202 error pattern it gives the same
  gain as the present form (0.0225 against 0.0217 for the knee example) and less for one signal far off.
  human_angles is a stage-1 term (1.5 from the first epoch); the stage-2 ramp takes human_moments and ground_force to the new
  values (reward_curriculum reads the weights of the reward components). Raising task weights also lowers the share of AMP in
  the summed advantage; the two streams are logged from this commit on (adv_norm/task_stream_std, adv_norm/amp_stream_std).
Everything else is scratch r2. The data inputs (task table v51fit, AMASS pack without soft-flagged clips) are set by the
launcher and are the same for the r2 control run of this pair.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v51_scratch_r2 as _r2
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v51_scratch_r2 import *  # noqa: F401,F403

TARGET_WEIGHTS = {"human_angles": 1.5, "human_moments": 1.0, "ground_force": 0.8}


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _r2.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = _r2.env_config(robot_cfg, args)
    for name, w in TARGET_WEIGHTS.items():
        cfg.reward_components[name].static_params["weight"] = w
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    return _r2.agent_config(robot_cfg, env_cfg, args)
