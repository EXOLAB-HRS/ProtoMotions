# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Apply a profile at simulation creation, including unpickled old checkpoints."""

from copy import deepcopy
import logging
import hashlib
import os
from pathlib import Path

from ..human_model_v1.assets.builder import derive_mjcf, derive_serial_usda, validate_usda_rom
from .dynamics import HumanJointModel
from .profile import load_profile
from .paths import ASSET_ROOT
from ..registry import get_model

log = logging.getLogger(__name__)


# Per-model USD layer stack (2026-12-08, human_model_v4.2). Replaces the name-pinned selection (name == 'human_model_v3',
# get_model('human_model_v3.1') / get_model('human_model_v3.5')): profile -> base layer (validated against the profile and
# the joint map), and the overlay layer for each collision revision / segment-inertia revision the profile allows.
# Entries are (registry model id, asset kind); the v2 / v3 rows give exactly the old files. v4.2 resolves every layer inside
# human_model_v4_2/ (base -> collision -> mass overlay), so no v2 / v3.x layer with the old limits is loaded.
USD_STACKS = {
    "human_model_v2": dict(base=("human_model_v2", "usd"), joint_map=None, collision={}, inertia={}),
    "human_model_v3": dict(base=("human_model_v3", "usd"), joint_map=None,
                           collision={"human_model_v3.1": ("human_model_v3.1", "usd")},
                           inertia={"human_model_v3.5": ("human_model_v3.5", "usd")}),
    "human_model_v4_2": dict(base=("human_model_v4_2", "base_usd"), joint_map=("human_model_v4_2", "joint_map"),
                             collision={"human_model_v3.1": ("human_model_v4_2", "collision_usd")},
                             inertia={"human_model_v3.5": ("human_model_v4_2", "usd")}),
}


# Profiles of the v3 plant family: v3 strength tables (human_model_v3/profiles) and v3 PD gains; human_model_v4_2 differs
# only in ROM (its own profile JSON) and body assets. Recipes that require "the v3 plant" accept these.
V3_PLANT_PROFILES = ("human_model_v3", "human_model_v4_2")


def _stack_path(entry):
    model_id, kind = entry
    return get_model(model_id).asset_path(kind)


def selected_profile(robot_config):
    if type(robot_config).__name__ != "SmplRobotConfig":
        return None
    name = os.environ.get("PROTOMOTIONS_HUMAN_MODEL", getattr(robot_config, "human_model_profile", "healthy_adult_v1"))
    return None if name in (None, "legacy") else name


def selected_model_parameters(robot_config):
    """Explicit serialized plant parameters; old checkpoints default to empty.

    The existing FEATURES environment override takes precedence when present.
    No experiment file is discovered or silently promoted into runtime defaults.
    """
    parameters = deepcopy(getattr(robot_config,'human_model_parameters',{}))
    allowed = {'features','strength_cohort','strength_reference_size','active_strength_scale','fatigue_regions','fatigue_rest_multiplier','passive_joint_parameters','pose_strength_model','passive_exponentials','limit_damping','segment_inertia','series_elastic'}
    if not isinstance(parameters,dict) or set(parameters)-allowed:
        raise ValueError('human_model_parameters contains unsupported parameters')
    if 'PROTOMOTIONS_HUMAN_MODEL_FEATURES' in os.environ:
        parameters['features'] = tuple(filter(None,(s.strip() for s in os.environ['PROTOMOTIONS_HUMAN_MODEL_FEATURES'].split(','))))
    if isinstance(parameters.get('features',()),str):
        raise ValueError('human_model_parameters.features must be a sequence of feature names')
    parameters.pop('segment_inertia', None)        # asset choice (human_model_v3.5), read by the asset selection below
    parameters.pop('series_elastic', None)        # ankle SEE (human_model_v4.0), built by prepare_simulator below
    return parameters


def apply_metadata(robot_config):
    """New configs expose physiological limits to rewards and action processors."""
    name = selected_profile(robot_config)
    if name is None:
        return None
    info = robot_config.kinematic_info
    if not hasattr(robot_config, "_human_model_original_limits"):
        robot_config._human_model_original_limits = (
            info.dof_limits_lower.clone(), info.dof_limits_upper.clone(),
            {n: c.effort_limit for n, c in robot_config.control.control_info.items()},
        )
    model = HumanJointModel(load_profile(name), info.dof_names, info.dof_limits_lower.device,
                            **selected_model_parameters(robot_config))
    info.dof_limits_lower = model.lower
    info.dof_limits_upper = model.upper
    for i, dof in enumerate(info.dof_names):
        robot_config.control.control_info[dof].effort_limit = max(float(model.negative[i]), float(model.positive[i]))
    return model


def prepare_simulator(robot_config, simulator_config, device):
    """Return (backend config, force model), leaving command type and PD gains intact.

    Update shared kinematic metadata (old checkpoints skip __post_init__), then
    copy only for backend force ceilings and model asset paths. Policy
    parameters, action ordering, controller gains and source assets are preserved.
    """
    name = selected_profile(robot_config)
    if name is None:
        if hasattr(robot_config, "_human_model_original_limits"):
            lower, upper, effort = robot_config._human_model_original_limits
            robot_config.kinematic_info.dof_limits_lower = lower.clone()
            robot_config.kinematic_info.dof_limits_upper = upper.clone()
            for n, limit in effort.items():
                robot_config.control.control_info[n].effort_limit = limit
        return robot_config, None
    target = simulator_config._target_
    # Fail visibly instead of silently dropping physiological forces on an
    # unreviewed engine. Additional engines can be enabled with adapter tests.
    if not any(f".{engine}." in target for engine in ("mujoco", "isaaclab", "isaacgym")):
        raise ValueError(f"Human model adapter not validated for {target}; use a supported engine or PROTOMOTIONS_HUMAN_MODEL=legacy")
    profile = load_profile(name)
    apply_metadata(robot_config)
    backend = deepcopy(robot_config)
    model = HumanJointModel(profile, backend.kinematic_info.dof_names, device,
                            **selected_model_parameters(robot_config))
    if "activation" in model.features:
        import torch
        # Allocate before the first snapshot/reset; no hidden lazy state appears
        # after capture of a fresh environment.
        model._activation = torch.zeros((simulator_config.num_envs, len(model.names), 2),
                                        device=device, dtype=model.lower.dtype)
    if 'fatigue' in model.features:
        import torch
        model._fatigue = torch.zeros((simulator_config.num_envs,len(model.names),2,3),
                                     device=device,dtype=model.lower.dtype)
        model._fatigue[...,0] = 1
    see = (getattr(robot_config, 'human_model_parameters', None) or {}).get('series_elastic')
    if see:
        # human_model_v4.0 (candidate, 2026-11-14): ankle series elastic element (common/series_elastic.py).
        from .series_elastic import build as build_see, check_explicit_stability
        if os.environ.get("HC_HUMAN_IMPLICIT_PD", "0") != "1" or ".isaaclab." not in target:
            raise ValueError("series_elastic (human_model_v4.0) runs on the IsaacLab implicit-PD path only "
                             "(HC_HUMAN_IMPLICIT_PD=1)")
        model.see = build_see(see, model.names, simulator_config.num_envs, device, model.lower.dtype)
        check_explicit_stability(model.see, robot_config.control.control_info, simulator_config.sim.fps)
    limits = {n: float(model.backend_limit[i]) for i, n in enumerate(model.names)}
    for n, limit in limits.items():
        backend.control.control_info[n].effort_limit = limit
        backend.control.control_info[n].friction = 0.0
    asset = backend.asset
    packaged_assets = ASSET_ROOT
    if ".isaaclab." in target:
        # Load the committed, editable USDA directly. RoM is authored in the
        # file; actuator force settings are supplied by the IsaacLab scene.
        stack = USD_STACKS.get(name)
        usd = _stack_path(stack["base"]) if stack else get_model(name).asset_path("usd")
        if stack:
            from ..human_model_v2.assets.builder import validate_assets
            validate_assets(profile, usd=usd, joint_map=_stack_path(stack["joint_map"]) if stack["joint_map"] else None)
        else:validate_usda_rom(usd.read_text(), profile)
        joint_mode=getattr(robot_config,'human_model_usd_joint_mode','serial')
        backend.human_model_usd_joint_mode=joint_mode
        if joint_mode=='serial':
            usd=derive_serial_usda(usd,frame_mass=getattr(robot_config,'human_model_joint_frame_mass',1e-6))
        elif joint_mode not in ('d6','anatomical'):
            raise ValueError(f'Unsupported human model USD joint mode: {joint_mode}')
        collision_profile = getattr(robot_config, 'human_model_collision_profile', None)
        if collision_profile is not None:
            if (collision_profile != 'human_model_v3.1' or not stack or collision_profile not in stack['collision']
                    or joint_mode != 'anatomical'):
                raise ValueError('human_model_v3.1 collision revision requires the anatomical v3 plant')
            from ..human_model_v3_1.collision import validate_collision_asset
            corrected = _stack_path(stack['collision'][collision_profile])
            validate_collision_asset(usd, corrected)
            usd = corrected
        inertia = (getattr(robot_config, 'human_model_parameters', None) or {}).get('segment_inertia')
        if inertia is not None:
            # human_model_v3.5 (2026-11-07, user-approved): human segment mass properties over the v3.1 collision asset.
            if inertia != 'human_model_v3.5' or collision_profile != 'human_model_v3.1' or inertia not in stack['inertia']:
                raise ValueError(f'segment_inertia {inertia!r} needs the human_model_v3.1 collision asset')
            from ..human_model_v3_5.validate import validate_inertia_asset
            corrected = _stack_path(stack['inertia'][inertia])
            validate_inertia_asset(usd, corrected)
            usd = corrected
        asset.asset_root = str(usd.parent)
        asset.usd_asset_file_name = usd.name
        # v42 candidate (2026-12-08): HC_ASSET_SHA_MODE / human_model_asset_sha_mode "stack" hashes the composed layer
        # stack (v3.5 -> v3.1 -> v2); default "root" keeps the old root-file hash (common/asset_provenance.py).
        from .asset_provenance import record_asset_provenance
        record_asset_provenance(backend, robot_config, usd)
    else:
        xml = Path(asset.asset_root) / asset.asset_file_name
        if not xml.is_file():
            # Checkpoint may contain an absolute path on its training machine.
            xml = packaged_assets / "mjcf/smpl_humanoid.xml"
        if name in USD_STACKS:
            raise NotImplementedError("v2 runtime currently verified on IsaacLab only")
        asset.asset_root = str(derive_mjcf(xml, profile, limits))
        asset.asset_file_name = "smpl_humanoid.xml"
    backend._human_model_enabled = True
    if ".mujoco." in target:
        simulator_config.use_implicit_pd = False
    log.info("Human model %s: physiological ROM, direction-specific active caps, separate passive forces; assets %s", name, asset.asset_root)
    return backend, model
