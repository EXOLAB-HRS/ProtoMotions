# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
# Modified to let the human joint model apply active and passive forces once.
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
from typing import Optional
from protomotions.components.terrains.terrain import Terrain
from protomotions.robot_configs.base import RobotConfig
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg, IdealPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains.terrain_importer_cfg import TerrainImporterCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from protomotions.simulator.isaaclab.utils.usd_utils import TrimeshTerrainImporter
from protomotions.simulator.isaaclab.config import IsaacLabSimulatorConfig
from protomotions.simulator.base_simulator.config import ProjectileConfig
from protomotions.robot_configs.base import ControlType


def human_implicit_pd_enabled():
    """Experimental: PhysX implicit PD drives for the human model (HC_HUMAN_IMPLICIT_PD=1).

    Changes the plant (the PD torque is solved inside the physics step instead of held
    for the whole substep); only for low physics-rate tests. Off by default.
    """
    import os
    return os.environ.get("HC_HUMAN_IMPLICIT_PD", "0") == "1"


def grouped_human_actuator(robot_config):
    """All human-model joints as one IdealPD group (zero gains, per-joint limits).

    The explicit human model computes its own torques and only needs PhysX-side
    clipping. One actuator per joint made Isaac Lab loop over 59 groups every
    physics substep (about half of the step time at 480 Hz); one group runs the
    same per-joint math once. Isaac Lab fills joints missing from a per-joint dict
    with 0, not the USD default, so a parameter is grouped only when it is set for
    every joint or for none; otherwise return None and keep per-joint groups.
    """
    import re
    items = list(robot_config.control.control_info.items())
    values = {
        "armature": [c.armature for _, c in items],
        "effort_limit_sim": [c.effort_limit for _, c in items],
        # IdealPD must not clip passive torque to an active-only ceiling.
        "effort_limit": [c.effort_limit for _, c in items],
        "velocity_limit_sim": [c.velocity_limit for _, c in items],
        "friction": [c.friction for _, c in items],
    }
    implicit = human_implicit_pd_enabled()
    if implicit:
        # PhysX drives carry the policy PD gains; the human model writes the drive force
        # limit (strength cap) and the passive torque as a feed-forward effort each substep.
        values.pop("effort_limit")
        values["stiffness"] = [c.stiffness for _, c in items]
        values["damping"] = [c.damping for _, c in items]
        kwargs = {}
    else:
        kwargs = {"stiffness": 0.0, "damping": 0.0}
    for key, column in values.items():
        present = [v is not None for v in column]
        if all(present):
            kwargs[key] = {re.escape(name): float(v) for (name, _), v in zip(items, column)}
        elif any(present):
            return None
    actuator = ImplicitActuatorCfg if implicit else IdealPDActuatorCfg
    return actuator(joint_names_expr=[re.escape(name) for name, _ in items], **kwargs)


@configclass
class TrimeshTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = TrimeshTerrainImporter

    terrain_type: str = "trimesh"
    terrain_vertices: list = None
    terrain_faces: list = None


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    def __init__(
        self,
        config: IsaacLabSimulatorConfig,
        robot_config: RobotConfig,
        terrain: Optional[Terrain] = None,
        scene_cfgs=None,
        projectile_config: Optional[ProjectileConfig] = None,
        pretty=False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        activate_contact_sensors = robot_config.contact_bodies is not None

        # lights
        if True:  # pretty:
            # This is way prettier, but also slower to render
            self.light = AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim_utils.DomeLightCfg(
                    intensity=750.0,
                    texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
                ),
            )
        else:
            self.light = AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim_utils.DomeLightCfg(
                    intensity=3000.0, color=(0.75, 0.75, 0.75)
                ),
            )

        num_objects_per_scene = 0
        if scene_cfgs is not None:
            num_objects_per_scene = len(scene_cfgs)
            for obj_idx, obj_configs in enumerate(scene_cfgs):
                spawn_cfg = sim_utils.MultiAssetSpawnerCfg(
                    activate_contact_sensors=activate_contact_sensors,
                    assets_cfg=obj_configs,
                    random_choice=False,
                )
                # Rigid Object
                object = RigidObjectCfg(
                    prim_path=f"/World/envs/env_.*/Object_{obj_idx}",
                    spawn=spawn_cfg,
                    init_state=RigidObjectCfg.InitialStateCfg(),
                )
                setattr(self, f"object_{obj_idx}", object)

                # Object contact sensors are used to detect collisions between objects.
                object_contact_paths = ["/World/ground/terrain/mesh"]
                for i in range(num_objects_per_scene):
                    if i != obj_idx:
                        object_contact_paths.append(f"/World/envs/env_.*/Object_{i}")
                if activate_contact_sensors:
                    object_sensor_cfg = ContactSensorCfg(
                        prim_path=f"/World/envs/env_.*/Object_{obj_idx}",
                        # debug_vis=True,
                        filter_prim_paths_expr=object_contact_paths,
                        history_length=config.sim.decimation,
                    )
                    setattr(self, f"object_{obj_idx}_contact_sensor", object_sensor_cfg)

        # Projectile rigid objects (always created, independent of scene objects)
        if projectile_config is not None:
            proj_sizes = projectile_config.get_sizes()
            for proj_idx in range(projectile_config.num_projectiles):
                s = proj_sizes[proj_idx]
                proj_cfg = RigidObjectCfg(
                    prim_path=f"/World/envs/env_.*/Projectile_{proj_idx}",
                    spawn=sim_utils.CuboidCfg(
                        size=(s * 2, s * 2, s * 2),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(
                            kinematic_enabled=False,
                            enable_gyroscopic_forces=True,
                        ),
                        mass_props=sim_utils.MassPropertiesCfg(
                            density=projectile_config.density
                        ),
                        collision_props=sim_utils.CollisionPropertiesCfg(
                            contact_offset=0.02,
                            rest_offset=0.0,
                        ),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.8, 0.1, 0.1)
                        ),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=(0.0, 0.0, projectile_config.hide_z)
                    ),
                )
                setattr(self, f"projectile_{proj_idx}", proj_cfg)

        actuators = {}
        explicit_human = getattr(robot_config, "_human_model_enabled", False)
        ActuatorConfig = (
            ImplicitActuatorCfg
            if robot_config.control.control_type == ControlType.BUILT_IN_PD and not explicit_human
            else IdealPDActuatorCfg
        )
        human_group = grouped_human_actuator(robot_config) if explicit_human else None
        if explicit_human and human_group is None and human_implicit_pd_enabled():
            raise ValueError("HC_HUMAN_IMPLICIT_PD needs the grouped human actuator (all-or-none joint parameters)")
        if human_group is not None:
            actuators["human_model"] = human_group
        for dof_name, control_info in ({} if human_group is not None else robot_config.control.control_info).items():
            stiffness = control_info.stiffness
            damping = control_info.damping
            if robot_config.control.control_type != ControlType.BUILT_IN_PD or explicit_human:
                stiffness = 0.0
                damping = 0.0
            actuators[dof_name] = ActuatorConfig(
                joint_names_expr=[dof_name],
                # Only include non-None values in the kwargs
                **{
                    key: value
                    for key, value in {
                        "stiffness": stiffness,
                        "damping": damping,
                        "armature": control_info.armature,
                        "effort_limit_sim": control_info.effort_limit,
                        # IdealPD must not clip passive torque to an active-only
                        # ceiling before forwarding it to PhysX.
                        "effort_limit": control_info.effort_limit if explicit_human else None,
                        "velocity_limit_sim": control_info.velocity_limit,
                        "friction": control_info.friction,
                    }.items()
                    if value is not None
                },
            )

        # articulation
        self.robot = ArticulationCfg(
            prim_path="/World/envs/env_.*/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=f"{robot_config.asset.asset_root}/{robot_config.asset.usd_asset_file_name}",
                activate_contact_sensors=activate_contact_sensors,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=robot_config.asset.disable_gravity,
                    retain_accelerations=False,
                    linear_damping=robot_config.asset.linear_damping,
                    angular_damping=robot_config.asset.angular_damping,
                    max_linear_velocity=robot_config.asset.max_linear_velocity,
                    max_angular_velocity=robot_config.asset.max_angular_velocity,
                    max_depenetration_velocity=config.sim.physx.max_depenetration_velocity,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    fix_root_link=robot_config.asset.fix_base_link,
                    enabled_self_collisions=robot_config.asset.self_collisions,
                    solver_position_iteration_count=config.sim.physx.num_position_iterations,
                    solver_velocity_iteration_count=config.sim.physx.num_velocity_iterations,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=config.sim.physx.contact_offset,
                    rest_offset=config.sim.physx.rest_offset,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.9, 0.9, 0.9), metallic=0.5
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, robot_config.default_root_height),
                joint_pos={".*": 0.0},
                joint_vel={".*": 0.0},
            ),
            actuators=actuators,
        )

        # Apply disable_gravity setting for all robot types if specified
        if (
            hasattr(robot_config.asset, "disable_gravity")
            and robot_config.asset.disable_gravity
        ):
            # Only modify disable_gravity field, keeping all other settings
            new_rigid_props = self.robot.spawn.rigid_props.replace(disable_gravity=True)
            self.robot.spawn = self.robot.spawn.replace(rigid_props=new_rigid_props)

        if activate_contact_sensors:
            # Contact points buffered per sensor prim. 4 (default) fits one box per foot body; the sphere-foot
            # candidate (output/261208/e02_sphere_foot_candidate) puts 4 spheres on a flat Ankle body, plus its box
            # and the contact_offset pairs, so v42 recipes ask for >= 16 (robot_config.contact_data_capacity, 2026-12-08;
            # None keeps the old value). Truncation silently drops friction / contact-point data.
            contact_capacity = getattr(robot_config, "validation_contact_capacity", 4)
            extra_capacity = getattr(robot_config, "contact_data_capacity", None)
            if extra_capacity is not None:
                contact_capacity = max(int(contact_capacity), int(extra_capacity))
            sensing_filter = ["/World/ground/terrain/mesh"]
            for obj_idx in range(num_objects_per_scene):
                sensing_filter.append(f"/World/envs/env_.*/Object_{obj_idx}")
            for body_name in robot_config.contact_bodies:
                contact_sensor_cfg = ContactSensorCfg(
                    prim_path=f"{robot_config.asset.usd_bodies_root_prim_path}{body_name}",
                    filter_prim_paths_expr=sensing_filter,
                    history_length=config.sim.decimation,
                    max_contact_data_count_per_prim=contact_capacity,
                )
                setattr(self, f"contact_sensor_{body_name}", contact_sensor_cfg)

        if terrain is not None:
            terrain_physics_material = sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode=terrain.sim_config.combine_mode.value,
                restitution_combine_mode=terrain.sim_config.combine_mode.value,
                static_friction=terrain.sim_config.static_friction,
                dynamic_friction=terrain.sim_config.dynamic_friction,
                restitution=terrain.sim_config.restitution,
            )
            terrain_visual_material = sim_utils.MdlFileCfg(
                mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
                project_uvw=True,
            )

            vertices = terrain.vertices
            height_offset = terrain.sim_config.height_offset
            vertices[..., 2] += height_offset

            self.terrain = TrimeshTerrainImporterCfg(
                prim_path="/World/ground",
                # Pass the mesh data instead of the mesh object
                terrain_vertices=vertices.tolist(),
                terrain_faces=terrain.triangles,
                collision_group=-1,
                visual_material=terrain_visual_material,
                physics_material=terrain_physics_material,
            )
        else:
            self.terrain = None

# Native integration already applies human joint forces. Prevent the earlier
# parent-repository bootstrap from installing another layer of model adapters.
_hc_human_model_adapter = True
