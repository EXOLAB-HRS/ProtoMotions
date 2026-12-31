# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""2026-12-31: with a random step-rate ratio, the time stood still is not a step interval, and the log counts only intervals after the last command change."""
from types import SimpleNamespace

import pytest
import torch

from protomotions.envs.control.human_target_steering import HumanTargetSteering as H


def make(monkeypatch, fixed, started, resampled):
    parent = H.__mro__[1]
    s = object.__new__(H)
    s.config = SimpleNamespace(cadence_ratio_fixed=fixed)
    s.env = SimpleNamespace(progress_buf=torch.tensor([100, 100]), dt=1 / 30)
    s._was_walking = torch.tensor([not started, True])
    s._walk_start = torch.zeros(2); s._flat_ok = torch.ones(2, 2, dtype=torch.bool)
    s._cmd_history = torch.zeros(2, 4); s._history_index = 1; s._tar_speed = torch.ones(2)
    s._tar_dir_theta = torch.zeros(2); s._prev_theta = torch.zeros(2); s._yaw_rate = torch.zeros(2)
    s._last_side = torch.tensor([1, 1]); s._strikes = torch.tensor([9, 9]); s._since_command = torch.tensor([9, 9])
    s._intervals = torch.full((2, 4), 15.0); s._intervals[0, -1] = 200.0      # env 0 stood still for 200 steps
    s._window_start = torch.tensor([100.0 if resampled else 20.0, 20.0])

    def step(self):
        self._was_walking[:] = True
    monkeypatch.setattr(parent, "step", step)
    monkeypatch.setattr(H, "_accumulate_log", lambda self: None)
    s.step()
    return s


def test_restart_begins_a_new_count(monkeypatch):
    s = make(monkeypatch, None, True, True)
    assert s._last_side.tolist() == [-1, 1] and s._strikes.tolist() == [0, 9]
    assert s._intervals[0].tolist() == [1.0] * 4 and s._intervals[1].tolist() == [15.0] * 4
    assert s._since_command.tolist() == [0, 9]


def test_new_command_while_walking_keeps_the_measurement(monkeypatch):
    s = make(monkeypatch, None, False, True)
    assert s._strikes.tolist() == [9, 9] and s._intervals[0, -1] == 200.0 and s._since_command.tolist() == [0, 9]


@pytest.mark.parametrize("started", [True, False])
def test_fixed_ratio_recipes_are_unchanged(monkeypatch, started):
    s = make(monkeypatch, 1.0, started, True)
    assert s._last_side.tolist() == [1, 1] and s._strikes.tolist() == [9, 9] and s._intervals[0, -1] == 200.0
