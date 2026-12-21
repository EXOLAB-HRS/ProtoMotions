# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T ALL LSGAN LOCAL NO-DOF-VEL r1 (2026-12-21, review follow-up). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_lsganlocal_r1 with ONE change: the compact discriminator observation leaves out the
59 joint velocities of each frame (disc_local_include_dof_vel False): per frame 1 + 6 + 3 + 3 + 59 + 15 = 87, two frames 174, + cadence
condition 1 = 175 discriminator inputs (lsganlocal: 293). Why: simulated joint velocities (PhysX, implicit PD, 240 Hz) and the mocap
pack's velocities (finite differences of retargeted, filtered poses) can differ in noise / bandwidth, a cue the policy cannot remove;
joint motion is still seen through the joint positions of the two frames (current and previous control step) and the root velocities.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_lsganlocal_r1 as _loc
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_lsganlocal_r1 import *  # noqa: F401,F403

DISC_LOCAL_INCLUDE_DOF_VEL = False


def env_config(robot_cfg, args):
    return _loc.local_env_config(robot_cfg, args, DISC_LOCAL_INCLUDE_DOF_VEL)


def agent_config(robot_cfg, env_cfg, args):
    return _loc.local_agent_config(robot_cfg, env_cfg, args, DISC_LOCAL_INCLUDE_DOF_VEL)
