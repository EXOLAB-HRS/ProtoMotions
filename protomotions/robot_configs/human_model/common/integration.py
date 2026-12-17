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
    # v5.0: one self-contained layer (its own masses and collision filters), so no overlay revisions.
    "human_model_v5_0": dict(base=("human_model_v5_0", "usd"), joint_map=("human_model_v5_0", "joint_map"), collision={}, inertia={}),
    "human_model_v5_1": dict(base=("human_model_v5_1", "usd"), joint_map=("human_model_v5_1", "joint_map"), collision={}, inertia={}),
    "human_model_v5_2": dict(base=("human_model_v5_2", "usd"), joint_map=("human_model_v5_2", "joint_map"), collision={}, inertia={}),
    "human_model_v5_3": dict(base=("human_model_v5_3", "usd"), joint_map=("human_model_v5_3", "joint_map"), collision={}, inertia={}),
    # v5.4: the v5.3 body files (registry asset paths of human_model_v5_4 point at them)
    "human_model_v5_4": dict(base=("human_model_v5_4", "usd"), joint_map=("human_model_v5_4", "joint_map"), collision={}, inertia={}),
}


# Profiles of the v3 plant family: v3 strength tables (human_model_v3/profiles) and v3 PD gains; human_model_v4_2 differs
# only in ROM (its own profile JSON) and body assets. Recipes that require "the v3 plant" accept these.
# human_model_v5_0 is accepted too: configure_pd() then sets its own gain table (human_model_v5_0/profiles/pd_v5_0.json).
V3_PLANT_PROFILES = ("human_model_v3", "human_model_v4_2", "human_model_v5_0", "human_model_v5_1", "human_model_v5_2", "human_model_v5_3", "human_model_v5_4")


# Motion pack <-> robot (2026-12-08, v4.2 review): kinematic model of the motion packs each v2-family profile accepts.
# Every recipe goes through utils/component_builder.build_all_components, which calls check_motion_pack().
PACK_KINEMATIC_MODEL = {"human_model_v2": "human_model_v2", "human_model_v3": "human_model_v2",
                        "human_model_v4_2": "human_model_v4_2", "human_model_v5_0": "human_model_v5_0",
                        # v5.1 candidate: same bodies / joints / order as v5.0 (only limits, armature, forces differ): v5.0 packs
                        "human_model_v5_1": "human_model_v5_0",
                        # v5.2 candidate: same bodies / joints / order as v5.0 (limits, damping, forces differ): v5.0 packs
                        "human_model_v5_2": "human_model_v5_0",
                        # v5.3: v5.2 + referent-command lag (K7); same bodies / joints / order: v5.0 packs
                        "human_model_v5_3": "human_model_v5_0",
                        # v5.4: v5.3 + knee short-range damper (K10); same body files: v5.0 packs
                        "human_model_v5_4": "human_model_v5_0"}
PACK_BYPASS_ENV, SMOKE_MARKER_ENV, SMOKE_MAX_TRANSITIONS = "HC_V42_ALLOW_V2_PACK", "HC_SMOKE_RUN", 2_000_000


def check_motion_pack(robot_config, motion_file):
    """Fail unless the pack's human_model_metadata (model_id + kinematic MJCF SHA) matches the robot profile's kinematic
    model (PACK_KINEMATIC_MODEL). One explicit exception: a human_model_v2 pack on the human_model_v4_2 robot (before the
    v4.2 re-retarget) when BOTH HC_V42_ALLOW_V2_PACK=1 and HC_SMOKE_RUN=1 are set; train_agent also caps such a run at
    SMOKE_MAX_TRANSITIONS. Returns None (match / not a v2-family robot / no .pt pack) or the bypass record that the caller
    stores in motion_lib_config.pack_model_bypass (saved in resolved_configs). A v2-family robot with a pack that has no
    metadata is accepted only for human_model_v2 (old behaviour); human_model_v4_2 requires metadata."""
    want = PACK_KINEMATIC_MODEL.get(selected_profile(robot_config))
    if want is None or not motion_file or not str(motion_file).endswith(".pt") or not Path(motion_file).is_file():
        return None
    import torch
    from ..human_model_v2.kinematic_models import KINEMATIC_MJCF, kinematic_mjcf
    try:
        pack = torch.load(motion_file, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:                            # old (non-zip) serialisation: no mmap
        pack = torch.load(motion_file, map_location="cpu", weights_only=False)
    meta = pack.get("human_model_metadata", {}) if isinstance(pack, dict) else {}
    del pack
    got = meta.get("model_id")
    if got is None and want == "human_model_v2":
        return None
    sha_ok = got in KINEMATIC_MJCF and meta.get("asset_sha256") == hashlib.sha256(kinematic_mjcf(got).read_bytes()).hexdigest()
    if got == want and sha_ok:
        return None
    if (got == "human_model_v2" and sha_ok and want == "human_model_v4_2"
            and os.environ.get(PACK_BYPASS_ENV) == "1" and os.environ.get(SMOKE_MARKER_ENV) == "1"):
        record = (f"SMOKE ONLY: human_model_v2 pack {Path(motion_file).name} on the human_model_v4_2 robot "
                  f"({PACK_BYPASS_ENV}=1, {SMOKE_MARKER_ENV}=1)")
        for _ in range(3):
            log.warning("[human_model] %s", record)
        return record
    raise ValueError(f"motion pack {motion_file}: model {got!r} (asset sha ok={sha_ok}) does not match robot profile "
                     f"{selected_profile(robot_config)!r} (needs a {want} pack). A v2 pack on human_model_v4_2 is allowed "
                     f"only for a smoke: {PACK_BYPASS_ENV}=1 and {SMOKE_MARKER_ENV}=1, <= {SMOKE_MAX_TRANSITIONS} transitions")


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
    allowed = {'features','strength_cohort','strength_reference_size','active_strength_scale','fatigue_regions','fatigue_rest_multiplier','passive_joint_parameters','pose_strength_model','passive_exponentials','limit_damping','segment_inertia','series_elastic','knee_plantarflexion_coupling','command_lag_s'}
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
    if name == "human_model_v5_0":
        from ..human_model_v5_0.model_config import runtime_checks
        runtime_checks()
    elif name == "human_model_v5_1":
        from ..human_model_v5_1.model_config import runtime_checks
        runtime_checks()
    elif name == "human_model_v5_2":
        from ..human_model_v5_2.model_config import runtime_checks
        runtime_checks()
    elif name == "human_model_v5_3":
        from ..human_model_v5_3.model_config import runtime_checks
        runtime_checks()
    elif name == "human_model_v5_4":
        from ..human_model_v5_4.model_config import runtime_checks
        runtime_checks()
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
