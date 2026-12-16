# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Walking teacher on human_model_v5.1 (2026-12-14, body name approved by the user 12-14): fixed PD, from scratch, no VIC.
Run name vic4-tc-walk33-v51wbds-cadA-scratch-r1-s<seed>; launcher and record: human-controller output/261214/e03_teacher_v51_scratch.

Everything is the v5.0 scratch r1 recipe (mlp_human_model_v5_tc_walk33_v50_scratch_r1) except the decisions taken since:
  body        human_model_v5_1 (v5.0 + joint-level fixes J1-J6; same DOF order, bodies, PD table, kinematics, so the v5.0 AMASS
              pack and the v5.0 task-target tables are used unchanged)
  cadence A   user decision 12-11: stage A = cadence ratio rho* fixed at 1 (cadence_ratio_fixed), target f* = 0.824 v + 0.894
              steps/s (WBDS law; the v5.0 recipe used 0.810 v + 0.791). The AMP cadence labels are rebuilt on this law
              (launcher pins the file; check_cadence_labels refuses a law mismatch). Stage B (rho* range) is a later fine-tune.
              Reward form with a slope everywhere (the Gaussian alone was flat where every v5.0 policy sat, z = 2-6):
              score = 0.5 exp(-z^2) + 0.5 clamp(1 - |f - f*| / f*, 0, 1), weight 0.8 (as the cad08 fine-tune recipe).
  elbow       elbow_flexion term, r2 form (mlp_human_model_v5_tc_walk33_v50_ft_elbow_r2): free band 22-41 deg, SD 6 deg,
              0.5 kernel + 0.5 linear over 22 deg, weight 0.3. In stage 1 (arm terms are on in both stages).
Task targets: whatever HC_V50_TARGETS pins; this run uses the WBDS r3 table (legs WBDS, upper body Van Criekinge).
The policy and critic still receive the cadence ratio input (constant 1 here) so a stage-B fine-tune loads the checkpoint as is.
"""
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v50_scratch_r1 import *  # noqa: F401,F403

ROBOT = "human_model_v5_1"
CADENCE_LAW = (0.824, 0.894)                          # steps/s = a v + b, WBDS (decision 12-11)
CADENCE_RATIO_FIXED, CADENCE_WEIGHT, CADENCE_LINEAR_MIX = 1.0, 0.8, 0.5
ELBOW_FREE, ELBOW_SD, ELBOW_WEIGHT, ELBOW_LINEAR_MIX, ELBOW_SPAN = (22.0, 41.0), 6.0, 0.3, 0.5, 22.0

# The parent module reads these as module globals at call time.
_v50.ROBOT = ROBOT
_v50.CADENCE_LAW = CADENCE_LAW
_v50.COMMANDS = dict(_v50.COMMANDS, cadence_f0_slope=CADENCE_LAW[0], cadence_f0_intercept=CADENCE_LAW[1])
COMMANDS = _v50.COMMANDS


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _v50.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    cfg = _v50.env_config(robot_cfg, args)
    st = cfg.control_components["steering"]
    st.cadence_ratio_fixed = CADENCE_RATIO_FIXED
    st.cadence_linear_mix = CADENCE_LINEAR_MIX
    st.elbow_free, st.elbow_sd, st.elbow_linear_mix, st.elbow_span = ELBOW_FREE, ELBOW_SD, ELBOW_LINEAR_MIX, ELBOW_SPAN
    if (st.cadence_f0_slope, st.cadence_f0_intercept) != CADENCE_LAW:
        raise RuntimeError("v51 recipe: cadence law was not applied")
    cfg.reward_components["cadence_tracking"].static_params["weight"] = CADENCE_WEIGHT
    cfg.reward_components["elbow_flexion"] = MdpComponent(
        compute_func=value_reward, dynamic_vars={"value": _v50.steering_path("ht_elbow")}, static_params={"weight": ELBOW_WEIGHT})
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    return _v50.agent_config(robot_cfg, env_cfg, args)
