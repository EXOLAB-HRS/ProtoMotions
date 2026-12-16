"""human_model_v5.3 body version of mlp_human_model_v5_tc_walk33_v52_scratch_r2 (2026-12-16): robot human_model_v5_3 only (v5.2 + K7
referent-command lag; human-plant-v2 output/261216/e06_val_strengthen_hm53). The v5.2 recipe text follows: body change only: every reward, weight, table, command, AMP and curriculum setting is the v5.1
recipe's (imported, not copied). Record: human-controller output/261216/e06_teacher_v52_consistency.
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v51_scratch_r1 as _r1
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v51_scratch_r2 as _base
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v51_scratch_r2 import *  # noqa: F401,F403

ROBOT = "human_model_v5_3"
_v50.ROBOT = ROBOT                     # the parent recipes read ROBOT as a module global at call time
_r1.ROBOT = ROBOT


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _base.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    return _base.env_config(robot_cfg, args)


def agent_config(robot_cfg, env_cfg, args):
    return _base.agent_config(robot_cfg, env_cfg, args)
