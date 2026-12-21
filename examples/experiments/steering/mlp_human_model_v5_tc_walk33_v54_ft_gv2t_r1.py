# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T r1 (2026-12-21, human-plant-v2 output/261221/e02_teacher_v54_gv2_targets). Candidate, no version name.
Copy of mlp_human_model_v5_tc_walk33_v54_ft_ws344_r1 (WS344 r1: the workshop policy's weights on human_model_v5.4 with its own
I/O conventions; ws344 adapter, actor 2048-1024, VIC A+B continuation alpha 1 / beta 0) for the fine-tune from its run
ft-ws344armsym1-to-v54-r1-s3202 epoch 1071. Goal: move into the HUMAN bands of gait_val_v2. Changes (nothing else):
  - ws_arms 3.0 -> 0, ws_trunk 2.0 -> 0, ws_hipfoot 1.0 -> 0: the workshop-motion imitation (it copies that policy's flaws: head
    pitch range 29-36 deg vs human 5, thorax tilt range 10-13 vs 3, arm lag 17 % vs 1). The terms stay in the config with weight 0
    (scores and the [v50_wsgroup] log are still computed, raw_r logged; combine_rewards skips weight 0); they leave
    protected_terms (the curriculum refuses a protected term with weight 0).
  - human per-stride targets, all protected (on in every stage), total 6.0 = the ws weight they replace (6.0 of 14.33):
      upper_targets    2.6  (human_target_upper.py, e09 VC design targets: thorax lean / tilt / obliquity / thorax-pelvis and
                             pelvis rotation ranges, head pitch / roll ranges, shoulder flexion / abduction means, elbow range,
                             arm-leg lag, shoulder shape; 12 scored items)
      frontal_targets  1.2  (human_target_vicgap.py, e10 design targets: pelvis obliquity / rotation ranges, hip adduction range /
                             mean, hip rotation mean, first vertical GRF peak; 6 items)
      sagittal_targets 2.2  (human_target_sagittal.py, NEW, e02 targets from the gait_val_v2 reference, exposed people only: knee
                             loading peak, knee / ankle at landing, swing knee peak time, stance %, push-off time, propulsion peak,
                             A2, K4, H1; 10 items)
    Weights = 6.0 x items / 28: the same weight per scored item (0.21; design choice, no literature value).
  - steering class HumanTargetWsGroupUpperFrontalSagittalVicSteering (= the ws344 HumanTargetWsPoseGroupSymVicSteering + Upper +
    Frontal + Sagittal; every method calls super()).
Unchanged: AMP (task 0.6 / disc 0.4, whole-body discriminator, motion pack = the launcher's V50_MOTION: ws_pack_v54_r1b here),
human_angles 1.5, human_moments 0.5, ground_force 0.4, arm / head terms, commands, critic inputs, adapter, actor layers.
Environment: + HC_UPPER_TARGETS(_SHA), HC_FRONTAL_TARGETS(_SHA), HC_SAGITTAL_TARGETS(_SHA) (launcher pins the files).
"""

import dataclasses
from pathlib import Path

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r2 as _r2
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r2 import *  # noqa: F401,F403
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_vicab_common import frontal_fields, need, steering_fields
from protomotions.agents.common.config import MLPLayerConfig
from protomotions.envs import ws344_adapter
from protomotions.envs.control.cadence_gait_prior import steering_path
from protomotions.envs.control.human_target_sagittal import HumanTargetWsGroupUpperFrontalSagittalVicSteeringConfig
from protomotions.envs.control.human_target_steering import value_reward
from protomotions.envs.mdp_component import MdpComponent

MAP_FILE = str(Path(__file__).resolve().parent / "data" / "ws344_v36_to_v54_map.json")
ACTOR_LAYERS = (2048, 1024)
ADAPT = True
WS_GROUP_WEIGHTS_GV2T = {"ws_arms": 0.0, "ws_trunk": 0.0, "ws_hipfoot": 0.0}
HUMAN_WEIGHTS = {"upper_targets": 2.6, "frontal_targets": 1.2, "sagittal_targets": 2.2}
HUMAN_SCORE = {"upper_targets": "ht_upper", "frontal_targets": "ht_frontal", "sagittal_targets": "ht_sagittal"}
SPAN, MIX = 16.0, 0.5
MOTION_TAG = "ws_pack_v54"                                       # the launcher checks V50_MOTION against it


def adapt_env(cfg):
    assert Path(MAP_FILE).is_file(), MAP_FILE
    for key, fn in ws344_adapter.OBS_FUNCS.items():
        comp = cfg.observation_components[key]
        cfg.observation_components[key] = MdpComponent(compute_func=fn, dynamic_vars=dict(comp.dynamic_vars),
                                                       static_params={**(comp.static_params or {}), "map_file": MAP_FILE})
    cfg.action_config = {**cfg.action_config, "fn": ws344_adapter.v36_workshop_pd_action, "map_file": MAP_FILE}
    return cfg


def human_fields():
    return dict(upper_targets_file=need("HC_UPPER_TARGETS"), upper_targets_sha256=need("HC_UPPER_TARGETS_SHA"), upper_linear_mix=MIX,
                upper_span=SPAN, upper_shape=True, **frontal_fields(),
                sagittal_targets_file=need("HC_SAGITTAL_TARGETS"), sagittal_targets_sha256=need("HC_SAGITTAL_TARGETS_SHA"),
                sagittal_linear_mix=MIX, sagittal_span=SPAN, sagittal_lowpass_hz=10.0)


def add_human_targets(cfg):
    """ws group weights -> 0 (kept), steering -> the gv2t class with every field kept, three protected human terms."""
    kept = steering_fields(cfg)
    kept.update(human_fields())
    cfg.control_components["steering"] = HumanTargetWsGroupUpperFrontalSagittalVicSteeringConfig(**kept)
    for k, w in WS_GROUP_WEIGHTS_GV2T.items():
        comp = cfg.reward_components[k]
        cfg.reward_components[k] = MdpComponent(compute_func=comp.compute_func, dynamic_vars=dict(comp.dynamic_vars),
                                                static_params={**comp.static_params, "weight": w})
    for k, w in HUMAN_WEIGHTS.items():
        assert k not in cfg.reward_components, k
        cfg.reward_components[k] = MdpComponent(compute_func=value_reward, dynamic_vars={"value": steering_path(HUMAN_SCORE[k])},
                                                static_params={"weight": w})
    # weight-0 terms cannot be protected (RewardCurriculum refuses a protected term with weight <= 0): the ws terms leave the list
    protected = tuple(t for t in cfg.reward_curriculum.protected_terms if t not in WS_GROUP_WEIGHTS_GV2T)
    cfg.reward_curriculum = dataclasses.replace(cfg.reward_curriculum, protected_terms=protected + tuple(HUMAN_WEIGHTS))
    return cfg


def env_config(robot_cfg, args):
    cfg = add_human_targets(_r2.env_config(robot_cfg, args))
    return adapt_env(cfg) if ADAPT else cfg


def agent_config(robot_cfg, env_cfg, args):
    cfg = _r2.agent_config(robot_cfg, env_cfg, args)
    cfg.model.actor.mu_model.layers = [MLPLayerConfig(units=u, activation="relu", use_layer_norm=False) for u in ACTOR_LAYERS]
    return cfg
