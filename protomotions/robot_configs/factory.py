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
from protomotions.robot_configs.base import RobotConfig


def robot_config(robot_name: str, **updates) -> RobotConfig:
    """Factory function to create robot configuration based on robot type.

    Args:
        robot_name: Name of the robot type (smpl, smplx, amp, g1, h1_2, soma23,
            rigv1, human_model_v2)
        **updates: Optional field updates to apply to the robot config

    Returns:
        RobotConfig: Robot configuration object

    Raises:
        ValueError: If robot_name is not recognized
    """
    if robot_name == "smpl":
        from protomotions.robot_configs.smpl import SmplRobotConfig

        config = SmplRobotConfig()
    elif robot_name == "smplx":
        from protomotions.robot_configs.smplx import SMPLXRobotConfig

        config = SMPLXRobotConfig()
    elif robot_name == "amp":
        from protomotions.robot_configs.amp import AMPRobotConfig

        config = AMPRobotConfig()
    elif robot_name == "g1":
        from protomotions.robot_configs.g1 import G1RobotConfig

        config = G1RobotConfig()
    elif robot_name == "h1_2":
        from protomotions.robot_configs.h1_2 import H1_2RobotConfig

        config = H1_2RobotConfig()
    elif robot_name == "rigv1":
        from protomotions.robot_configs.rigv1 import Rigv1RobotConfig

        config = Rigv1RobotConfig()
    elif robot_name == "human_model_v2":
        from protomotions.robot_configs.human_model.human_model_v2.model_config import (
            robot_config as human_model_v2_config,
        )

        config = human_model_v2_config()
    elif robot_name == "human_model_v3":
        from protomotions.robot_configs.human_model.human_model_v3.model_config import robot_config as v3_config
        config = v3_config()
    elif robot_name in ("human_model_v3.1", "human_model_v3_1"):
        from protomotions.robot_configs.human_model.human_model_v3_1.model_config import robot_config as v31_config
        config = v31_config()
    elif robot_name in ("human_model_v3.3", "human_model_v3_3"):
        from protomotions.robot_configs.human_model.human_model_v3_3.model_config import robot_config as v33_config
        config = v33_config()
    elif robot_name in ("human_model_v3.4", "human_model_v3_4"):
        from protomotions.robot_configs.human_model.human_model_v3_4.model_config import robot_config as v34_config
        config = v34_config()
    elif robot_name in ("human_model_v3.5", "human_model_v3_5"):
        from protomotions.robot_configs.human_model.human_model_v3_5.model_config import robot_config as v35_config
        config = v35_config()
    elif robot_name in ("human_model_v3.6", "human_model_v3_6"):
        from protomotions.robot_configs.human_model.human_model_v3_6.model_config import robot_config as v36_config
        config = v36_config()
    elif robot_name in ("human_model_v4.0", "human_model_v4_0"):
        from protomotions.robot_configs.human_model.human_model_v4_0.model_config import robot_config as v40_config
        config = v40_config()
    elif robot_name in ("human_model_v4.2", "human_model_v4_2"):
        from protomotions.robot_configs.human_model.human_model_v4_2.model_config import robot_config as v42_config
        config = v42_config()
    elif robot_name in ("human_model_v5.0", "human_model_v5_0"):
        from protomotions.robot_configs.human_model.human_model_v5_0.model_config import robot_config as v50_config
        config = v50_config()
    elif robot_name in ("human_model_v5.1", "human_model_v5_1"):
        from protomotions.robot_configs.human_model.human_model_v5_1.model_config import robot_config as v51_config
        config = v51_config()
    elif robot_name in ("human_model_v5.2", "human_model_v5_2"):
        from protomotions.robot_configs.human_model.human_model_v5_2.model_config import robot_config as v52_config
        config = v52_config()
    elif robot_name in ("human_model_v5.3", "human_model_v5_3"):
        from protomotions.robot_configs.human_model.human_model_v5_3.model_config import robot_config as v53_config
        config = v53_config()
    elif robot_name in ("human_model_v5.4", "human_model_v5_4"):
        from protomotions.robot_configs.human_model.human_model_v5_4.model_config import robot_config as v54_config
        config = v54_config()
    elif robot_name == "soma23":
        from protomotions.robot_configs.soma23 import Soma23RobotConfig

        config = Soma23RobotConfig()
    else:
        raise ValueError(f"Invalid robot name: {robot_name}")

    # Apply any updates
    if updates:
        config.update_fields(**updates)

    return config
