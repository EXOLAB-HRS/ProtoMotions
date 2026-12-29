# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""GV2T KNEEFIX AMP40 M2 KC4 FX4 MOM30 UP30 TH18 TSW SX20 TR KC8 EF8 FX16 HA FS PK UA r1 (2026-12-29). Candidate, no version name.
= mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_r1 with two changes. No reward term and no weight changes.
1 a second judge that sees only neck, head and arms (protomotions/agents/amp/upper_style.py): its reward is STYLE_SHARE of the head and arm signal, the hand-written arm terms the rest. The main
  judge (pelvis, legs, trunk; 40 % of the signal) is unchanged and still does not see the arms, so the legs cannot lose their style reward because of the arms.
2 an episode starts with the command in the direction the body faces (reset_heading_from_spawn). Before, the command always pointed to world +x while 82 % of the start frames (by sampling weight)
  face more than 90 deg away from it, so most episodes started with a turn on the spot. The start frames themselves stay people's walking and the 20 % quiet standing (that faces +x as before).
Made for a residual run from a parent whose mean neck and arm pose was moved to people's (human-plant-v2 output/261229/e04_upper_body_amp, shift_pose.py), RESID=hipkneeankle_upper_rot_hand or
upper_rot_hand (legs frozen).
"""
import dataclasses

from examples.experiments.steering import mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_r1 as _p
from examples.experiments.steering.mlp_human_model_v5_tc_walk33_v54_ft_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_r1 import *  # noqa: F401,F403
from protomotions.agents.amp.upper_style import UpperStyleAMPAgentConfig, UpperStyleConfig
from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.obs.upper_style import compute_upper_style_obs_from_state, upper_style_ids

STYLE_KEY = "upper_style_obs"
STYLE_SHARE = 0.7


def style_static(robot_cfg):
    return upper_style_ids(robot_cfg.kinematic_info.body_names, robot_cfg.kinematic_info.dof_names)


def env_config(robot_cfg, args):
    cfg = _p.env_config(robot_cfg, args)
    cur, hist = EnvContext.current, EnvContext.historical
    cfg.observation_components[STYLE_KEY] = MdpComponent(
        compute_func=compute_upper_style_obs_from_state,
        dynamic_vars={"rigid_body_rot": cur.rigid_body_rot, "dof_pos": cur.dof_pos, "historical_rigid_body_rot": hist.rigid_body_rot, "historical_dof_pos": hist.dof_pos},
        static_params=style_static(robot_cfg))
    cfg.control_components["steering"].reset_heading_from_spawn = True
    return cfg


def agent_config(robot_cfg, env_cfg, args):
    ag = _p.agent_config(robot_cfg, env_cfg, args)
    ag.model.in_keys = list(ag.model.in_keys) + [STYLE_KEY]                     # stored with the rollout; no network of the model reads it
    return UpperStyleAMPAgentConfig(**{f.name: getattr(ag, f.name) for f in dataclasses.fields(ag) if f.name != "_target_"}, upper_style=UpperStyleConfig(obs_key=STYLE_KEY, static=style_static(robot_cfg), share=STYLE_SHARE))
