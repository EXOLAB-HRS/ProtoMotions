"""Smoke recipe for the human_model_v5.2 candidate (2026-12-16): the v5.1 scratch teacher recipe
(mlp_human_model_v5_tc_walk33_v51_scratch_r1) with only the robot changed to human_model_v5_2. Same commands, rewards, AMP,
curriculum. For plant smoke tests (IsaacLab/PhysX start-up, NaN, episode length, PhysX joint parameter readback), not a
training decision. Record: human-controller output/261216/e03_hm52_plant_update (scripts/isaac_smoke).
"""
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v50_scratch_r1 as _v50
from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v51_scratch_r1 as _v51
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v51_scratch_r1 import *  # noqa: F401,F403

ROBOT = "human_model_v5_2"
_v50.ROBOT = ROBOT                     # the parent recipes read ROBOT as a module global at call time
_v51.ROBOT = ROBOT


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    return _v51.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def env_config(robot_cfg, args):
    return _v51.env_config(robot_cfg, args)


def agent_config(robot_cfg, env_cfg, args):
    return _v51.agent_config(robot_cfg, env_cfg, args)
