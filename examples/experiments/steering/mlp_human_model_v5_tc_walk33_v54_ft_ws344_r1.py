# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""WS344 r1 (2026-12-21, human-plant-v2 output/261221/e01_workshop_policy_v54_ft). Candidate, no version name.
User 12-21: continue the WORKSHOP policy's weights on the current body human_model_v5.4 with as little breakage as possible.

= the e13 WS r2 recipe (mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r2: VIC A+B continuation alpha 1 / beta 0, workshop-motion
AMP pack with the whole-body discriminator, ws pose groups 3 / 2 / 1, kinetics halved; rewards, terminations, commands unchanged)
with the workshop policy's own I/O conventions (protomotions/envs/ws344_adapter.py, map data/ws344_v36_to_v54_map.json):
  - action: v36_workshop_pd_action (policy PD outputs in the OLD v3.6 DOF order / normalisation + the workshop arm shift, mapped
    per joint to v5.4 PD targets: R_v5 = C_parent^T R_old C_body); the 20 VIC outputs unchanged (same vic_joints, same law);
  - observations max_coords_obs / historical_max_coords_obs / se_gravity / steering: body rotations re-expressed in the old body
    frames before the unchanged functions (actor AND critic / disc critic see them; disc_coords_obs stays native v5 = the pack);
  - actor MLP 2048-1024 (exact single-network form of armsym1 = 0.7 x 344 + 0.3 x residual net: block-diagonal union of the two
    1024-512 nets, output rows mixed; built by the e01 init script, not here).
Variant NOADAPT (mlp_..._ws344_noadapt_r1): same network, native v5.4 action / observations: the zero-shot control only.
"""

from pathlib import Path

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r2 as _r2
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r2 import *  # noqa: F401,F403
from protomotions.agents.common.config import MLPLayerConfig
from protomotions.envs import ws344_adapter
from protomotions.envs.mdp_component import MdpComponent

MAP_FILE = str(Path(__file__).resolve().parent / "data" / "ws344_v36_to_v54_map.json")
ACTOR_LAYERS = (2048, 1024)
ADAPT = True


def adapt_env(cfg):
    assert Path(MAP_FILE).is_file(), MAP_FILE
    for key, fn in ws344_adapter.OBS_FUNCS.items():
        comp = cfg.observation_components[key]
        cfg.observation_components[key] = MdpComponent(compute_func=fn, dynamic_vars=dict(comp.dynamic_vars),
                                                       static_params={**(comp.static_params or {}), "map_file": MAP_FILE})
    cfg.action_config = {**cfg.action_config, "fn": ws344_adapter.v36_workshop_pd_action, "map_file": MAP_FILE}
    return cfg


def env_config(robot_cfg, args):
    cfg = _r2.env_config(robot_cfg, args)
    return adapt_env(cfg) if ADAPT else cfg


def agent_config(robot_cfg, env_cfg, args):
    cfg = _r2.agent_config(robot_cfg, env_cfg, args)
    cfg.model.actor.mu_model.layers = [MLPLayerConfig(units=u, activation="relu", use_layer_norm=False) for u in ACTOR_LAYERS]
    return cfg



