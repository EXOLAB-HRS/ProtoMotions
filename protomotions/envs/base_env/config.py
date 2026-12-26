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
"""Configuration classes for the base environment.

This module defines the configuration dataclasses for environment settings,
rewards, terminations, and observation components.
"""

from typing import Optional, Dict, Any, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field

from protomotions.envs.obs.scene_obs import SceneObsConfig
from protomotions.envs.motion_manager.config import MotionManagerConfig
from protomotions.envs.control.base import ControlComponentConfig
from protomotions.envs.obs.sensory_delay import SensoryDelayConfig
from protomotions.robot_configs.human_model.common.joint_reflex import JointReflexConfig
from protomotions.envs.reward_curriculum import RewardCurriculumConfig

if TYPE_CHECKING:
    from protomotions.envs.mdp_component import MdpComponent


@dataclass
class EnvConfig:
    """Main environment configuration."""

    max_episode_length: int = field(
        default=300,
        metadata={"help": "Maximum steps per episode before automatic reset.", "min": 1}
    )
    reset_grace_period: int = field(
        default=5,
        metadata={"help": "Steps after reset where grace period applies (for zeroing unreliable rewards).", "min": 0}
    )
    num_state_history_steps: int = field(
        default=0,
        metadata={"help": "Number of historical state steps to store. 0 = no history.", "min": 0}
    )

    _target_: str = "protomotions.envs.base_env.env.BaseEnv"

    scene_obs: SceneObsConfig = field(
        default_factory=SceneObsConfig,
        metadata={"help": "Scene observation configuration."}
    )

    motion_manager: MotionManagerConfig = field(
        default_factory=MotionManagerConfig,
        metadata={"help": "Motion manager for reference motion handling."}
    )

    ref_respawn_offset: float = field(
        default=0.05,
        metadata={"help": "Height offset for respawning relative to reference.", "min": 0.0}
    )
    ref_object_respawn_offset: float = field(
        default=0.0,
        metadata={"help": "Height offset for object respawning."}
    )
    ref_contact_smooth_window: int = field(
        default=0,
        metadata={"help": "Window length for smoothing contact labels. 0 = no smoothing.", "min": 0}
    )
    skip_correct_terrain_height_on_flat: bool = field(
        default=True,
        metadata={"help": "Skip terrain height correction when terrain is flat (optimization)."}
    )

    show_terrain_markers: bool = field(
        default=False,
        metadata={"help": "Show terrain markers during evaluation. Uses significant memory in IsaacGym."}
    )
    save_dir: str = field(
        default="",
        metadata={"help": "Directory for saving evaluation outputs."}
    )

    reward_components: Dict[str, "MdpComponent"] = field(
        default_factory=dict,
        metadata={"help": "Dictionary of named reward components. Each is a MdpComponent."}
    )
    
    control_components: Dict[str, ControlComponentConfig] = field(
        default_factory=dict,
        metadata={"help": "Dictionary of stateful task/control managers."}
    )
    
    termination_components: Dict[str, "MdpComponent"] = field(
        default_factory=dict,
        metadata={"help": "Dictionary of termination functions. Each is a MdpComponent."}
    )
    
    observation_components: Dict[str, "MdpComponent"] = field(
        default_factory=dict,
        metadata={"help": "Dictionary of observation functions. Each is a MdpComponent."}
    )

    action_config: Optional[Dict[str, Any]] = field(
        default=None,
        metadata={"help": "Single action processing config dict with 'fn' key. Use make_pd_action_config() helper."}
    )

    sensory_delay: Optional[SensoryDelayConfig] = field(
        default=None,
        metadata={"help": "Afferent delay of the actor's body-state observations (envs/obs/sensory_delay.py). "
                          "None or enabled=False = no delay."}
    )

    joint_reflex: Optional[JointReflexConfig] = field(
        default=None,
        metadata={"help": "Joint-level spinal stretch reflex on the plant side, added every physics substep "
                          "(robot_configs/human_model/common/joint_reflex.py). None or enabled=False = off."}
    )

    reset_progress_before_controls: Optional[bool] = field(
        default=None,
        metadata={"help": "Zero progress_buf before the control components reset (2026-12-09). The old order resets them "
                          "first, so after a timeout (or an evaluation) the steering timers start from the old step count "
                          "and commands almost never change in the episode. None = on for human_model_v5_0 only."}
    )

    # 2026-12-25 gv2t round 5 (default 0 = off, no random number drawn): share of the resets that start in quiet standing at rest (the pose
    # the gait validation starts from) with the command "stand" for stand_start_hold_s, instead of a frame of the motion pack.
    stand_start_prob: float = field(
        default=0.0, metadata={"help": "Share of the training resets that start in the quiet-standing pose with a stand command.", "min": 0.0, "max": 1.0})
    stand_start_pose_file: Optional[str] = field(
        default=None, metadata={"help": "JSON with dof_pos {name: rad}, root_pitch (rad), root_height (m); a relative path starts at the protomotions package."})
    stand_start_hold_s: Tuple[float, float] = field(
        default=(1.0, 4.0), metadata={"help": "The stand command lasts uniformly between these times (s)."})
    stand_start_face_x: bool = field(
        default=False, metadata={"help": "2026-12-26 gv2t round 7: standing starts face world +x (the command direction at reset and the start heading of the gait validation) "
                                         "instead of the heading of the drawn motion frame; the other starts are untouched."})
    stand_start_push: float = field(
        default=0.1, metadata={"help": "Horizontal start velocity of the whole body, uniform in +- this value per axis (m/s).", "min": 0.0})

    reward_curriculum: Optional[RewardCurriculumConfig] = field(
        default=None,
        metadata={"help": "v42 candidate (2026-12-08): two-stage reward-weight curriculum in one run "
                          "(envs/reward_curriculum.py). None = off (all weights as configured)."}
    )
