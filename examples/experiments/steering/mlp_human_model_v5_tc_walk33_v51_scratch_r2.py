# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Walking teacher on human_model_v5.1, scratch r2 (2026-12-16): scratch r1 + ONE change, the posture term.
Run name vic4-tc-walk33-v51wbds-cadA-posture08-scratch-r2-s<seed>; launcher and record: human-controller
output/261216/e01_teacher_v51_posture.

Why (user instruction 12-16: bring pelvis tilt, hip angle and trunk lean back into the data range by a reward change):
  v5.1 scratch r1 s3202 (job 9968) walks with the thorax 9.3 deg forward of vertical (Van Criekinge 3.4 deg, SD 3.9: 1.5 SD off);
  v5.0 run 9749 walked with pelvis tilt 0.2 deg (WBDS 8.8, SD 5.7: 1.5 SD off). The stride means are scored only as 1/3 of
  human_angles (0.5) and trunk_posture (0.3) with z^2 averaged over four signals: 1.5 SD on one signal costs about 0.02 of 5.3.
Term posture_means (steering field ht_posture), weight 0.8, stage 1:
  mean over [hip flexion, pelvis tilt, trunk lean against the pelvis, thorax lean against vertical] stride means of
  0.5 K(z) + 0.5 clamp(1 - |z| / 4, 0, 1), z = (stride mean - human mean) / human between-person SD, K = 1 / (1 + z^2 / 2)
  Targets and SDs are the task table's own offsets (hip, pelvis: WBDS, speed dependent; trunk: Van Criekinge). Same gate as
  human_angles (valid stride, start-up window 1, x speed match, 1 for a standing command).
  Weight 0.8 = 0.2 per signal: at 1.5 SD the slope is 0.015 per degree of thorax lean, about that of the elbow term (0.012 per
  degree at 12 deg from its band), which moved the elbow in s3202.
Everything else is scratch r1 (mlp_human_model_v5_tc_walk33_v51_scratch_r1). The existing offset parts are kept (not removed), so
r1 terms are unchanged and this run differs from r1 by the added term only.
"""
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v51_scratch_r1 as _r1
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v51_scratch_r1 import *  # noqa: F401,F403

POSTURE_WEIGHT, POSTURE_LINEAR_MIX, POSTURE_SPAN = 0.8, 0.5, 4.0


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _r1.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = _r1.env_config(robot_cfg, args)
    st = cfg.control_components["steering"]
    st.posture_linear_mix, st.posture_span = POSTURE_LINEAR_MIX, POSTURE_SPAN
    cfg.reward_components["posture_means"] = MdpComponent(
        compute_func=value_reward, dynamic_vars={"value": _r1._v50.steering_path("ht_posture")}, static_params={"weight": POSTURE_WEIGHT})
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    return _r1.agent_config(robot_cfg, env_cfg, args)
