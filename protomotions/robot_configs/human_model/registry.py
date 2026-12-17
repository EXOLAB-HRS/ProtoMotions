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
"""Select model resources without silently running v1 under a v2 label."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from .human_model_v1.model_config import MODEL as V1
from .human_model_v2.model_config import MODEL as V2
from .human_model_v3.model_config import MODEL as V3
from .human_model_v3_1.model_config import MODEL as V31
from .human_model_v3_3.model_config import MODEL as V33
from .human_model_v3_4.model_config import MODEL as V34
from .human_model_v3_5.model_config import MODEL as V35
from .human_model_v3_6.model_config import MODEL as V36
from .human_model_v4_0.model_config import MODEL as V40
from .human_model_v4_2.model_config import MODEL as V42
from .human_model_v5_0.model_config import MODEL as V50
from .human_model_v5_1.model_config import MODEL as V51
from .human_model_v5_2.model_config import MODEL as V52
from .human_model_v5_3.model_config import MODEL as V53
from .human_model_v5_4.model_config import MODEL as V54

_DEFINITIONS = {d['model_id']: d for d in (V1,V2,V3,V31,V33,V34,V35,V36,V40,V42,V50,V51,V52,V53,V54)}

_PACKAGE = Path(__file__).resolve().parent

@dataclass(frozen=True)
class ModelDefinition:
    model_id: str
    profile_id: str | None
    status: str
    runnable: bool

    @property
    def root(self):
        return _PACKAGE / _DEFINITIONS[self.model_id].get('resource_directory', self.model_id)

    def asset_path(self, kind):
        if not self.runnable:
            raise NotImplementedError(f"{self.model_id} is design-only; no executable assets")
        return self.root / _DEFINITIONS[self.model_id]["assets"][kind]


def get_model(name="human_model_v1", *, require_runnable=True):
    if name in ("human_model_v1", "healthy_adult_v1"):
        data = V1
    elif name == "human_model_v2":
        data = V2
    elif name == "human_model_v3":
        data = V3
    elif name in ("human_model_v3.1", "human_model_v3_1"):
        data = V31
    elif name in ("human_model_v3.3", "human_model_v3_3"):
        data = V33
    elif name in ("human_model_v3.4", "human_model_v3_4"):
        data = V34
    elif name in ("human_model_v3.5", "human_model_v3_5"):
        data = V35
    elif name in ("human_model_v3.6", "human_model_v3_6"):
        data = V36
    elif name in ("human_model_v4.0", "human_model_v4_0"):
        data = V40   # 2026-11-14: v3.6 + ankle series elastic element (not the dropped 11-11 passive candidates)
    elif name in ("human_model_v4.2", "human_model_v4_2"):
        data = V42   # 2026-12-08 candidate: v4.0 plant on the sphere-contact foot + human-range ROM + knee soft stop
    elif name in ("human_model_v5.0", "human_model_v5_0"):
        data = V50   # 2026-12-09: new body, anatomical zero pose, e05 strength / passive set
    elif name in ("human_model_v5.1", "human_model_v5_1"):
        data = V51   # 2026-12-12 CANDIDATE (name pending approval): v5.0 + joint-level fixes J1-J6 (261212 e01)
    elif name in ("human_model_v5.2", "human_model_v5_2"):
        data = V52   # 2026-12-16 CANDIDATE (name requested by the user): v5.1 + plant changes K1-K6 (261216 e03)
    elif name in ("human_model_v5.3", "human_model_v5_3"):
        data = V53   # 2026-12-16 (name approved by the user): v5.2 + K7 referent-command lag (human-plant-v2 261216 e06)
    elif name in ("human_model_v5.4", "human_model_v5_4"):
        data = V54   # 2026-12-17 (version approved by the user): v5.3 + K10 knee short-range damper (human-plant-v2 261217 e02)
    else:
        raise ValueError(f"Unknown human model: {name!r}")
    model = ModelDefinition(data["model_id"], data["profile_id"], data["status"], data["runnable"])
    if require_runnable and not model.runnable:
        raise NotImplementedError(f"{model.model_id} is design-only: {data['reason']}")
    return model


def profile_path(name="healthy_adult_v1"):
    model = get_model(name)
    return model.root / _DEFINITIONS[model.model_id]["profile"]
