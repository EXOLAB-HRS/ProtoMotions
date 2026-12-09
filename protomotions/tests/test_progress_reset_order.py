"""EnvConfig.reset_progress_before_controls: real BaseEnv.reset() and real steering controls on a stub simulator."""
from types import SimpleNamespace as NS

import pytest
import torch

from protomotions.envs.base_env.env import BaseEnv
from protomotions.envs.control.cadence_gait_prior import CadenceGaitPercentSteering
from protomotions.envs.control.cadence_steering import CadenceSteering, CadenceSteeringConfig
from protomotions.envs.control.continuous_steering import ContinuousSteering, ContinuousSteeringConfig
from protomotions.envs.control.vic_steering import VicSteering

N, EPISODE = 64, 300
BODIES = ["Pelvis", "L_Ankle", "L_Toe", "R_Ankle", "R_Toe"]


class StubEnv(BaseEnv):
    """Only what BaseEnv.reset() touches."""
    context = None

    def __init__(self, switch, profile=None):
        self.num_envs, self.device, self.dt, self.max_episode_length = N, "cpu", 1 / 30, EPISODE
        self.config = NS(reset_progress_before_controls=switch)
        self.robot_config = NS(reset_noise=None, human_model_profile=profile, kinematic_info=NS(body_names=BODIES))
        root, pos = torch.zeros(N, 3), torch.full((N, len(BODIES), 3), 0.2)
        self.simulator = NS(get_root_state=lambda *_: NS(root_pos=root, root_vel=torch.zeros(N, 3)),
                            get_robot_state=lambda: NS(rigid_body_pos=pos), reset_envs=lambda *_: None)
        self.state_history = self.sensory_delay = self._current_noisy_obs = None
        self.progress_buf = torch.zeros(N, dtype=torch.long)
        self.reset_buf, self.terminate_buf = torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool)
        self.prev_contact_force_magnitudes = torch.zeros(N, 1)
        self._current_raw_action = self._current_processed_action = torch.zeros(N, 1)

    def compute_default_reset_state(self, *_):
        return None, None

    def _get_ref_reset_envs(self, ids, *_):
        return ids[:0], None, None

    def compute_observations(self, *_, **__):
        pass

    def get_obs(self):
        return {}


def changes_per_episode(switch, profile=None, episodes=4, jump=None):
    """Command resamples per env in each episode after the first (commands every 90-179 steps, all envs time out)."""
    torch.manual_seed(0)
    env = StubEnv(switch, profile)
    c = ContinuousSteering(ContinuousSteeringConfig(tar_speed_min=.5, tar_speed_max=1.5, heading_change_steps_min=90,
                                                    heading_change_steps_max=180), env)
    env.control_manager = c
    out = []
    for _ in range(episodes):
        env.reset()
        assert (env.progress_buf == 0).all()
        count = 0
        for _ in range(EPISODE - 1):
            env.progress_buf += 1
            before = c._heading_change_steps.clone()
            c.step()
            count += int((c._heading_change_steps != before).sum())
        out.append(count / N)
        if jump is not None:
            env.progress_buf[:] = jump        # as BaseEnv does after an evaluation
    return out[1:]


def test_command_changes_per_episode():
    fixed, old = changes_per_episode(True), changes_per_episode(False)
    assert all(1.3 < x < 2.9 for x in fixed), fixed          # 299 steps / mean 134.5
    assert max(old) == 0.0, old                              # the bug: timer = old step count (299) + 90..179
    after_eval = changes_per_episode(True, jump=100000000000)
    assert all(1.3 < x < 2.9 for x in after_eval), after_eval
    print("changes per episode: fixed", fixed, "old order", old)


def test_default_is_on_for_v50_only():
    assert min(changes_per_episode(None, "human_model_v5_0", 2)) > 1.3
    for profile in ("human_model_v4_2", "human_model_v3", None):
        assert not StubEnv(None, profile)._zero_progress_before_controls()
    assert not StubEnv(False, "human_model_v5_0")._zero_progress_before_controls()
    env = StubEnv(None, "human_model_v4_2")
    env.config = NS()                                        # old pickled config without the field
    assert not env._zero_progress_before_controls()


@pytest.mark.parametrize("switch", [True, False])
def test_fixed_speed_group_and_cadence_timers(switch):
    torch.manual_seed(1)
    env = StubEnv(switch)
    c = env.control_manager = CadenceSteering(CadenceSteeringConfig(
        tar_speed_min=.5, tar_speed_max=1.5, fixed_fraction=0.99999, turn_fraction=0.0, heading_change_steps_min=90,
        heading_change_steps_max=180, cadence_missing_grace_s=1.5), env)
    env.reset()
    first = c._goal_speed.clone()
    env.progress_buf[:] = 299
    env.reset()
    changed = float((c._goal_speed != first).float().mean())
    assert (c._window_start == 0).all()
    if switch:      # a new episode draws a new fixed speed (2 of 3 differ) and the strike clock starts at 0
        assert 0.4 < changed < 0.9 and (c._last_strike == 0).all()
    else:
        assert changed == 0 and (c._last_strike == 299).all()


@pytest.mark.parametrize("switch", [True, False])
def test_vic_fall_count_and_gait_percent(switch, monkeypatch):
    """VicSteering.reset needs the old step count (falls after step 2); CadenceGaitPercentSteering.reset the new one."""
    env = StubEnv(switch)
    seen = {}

    class Probe:
        _fresh = torch.zeros(N, dtype=torch.bool)
        _leg_onset, _leg_stride = torch.zeros(N, 2), torch.zeros(N, 2)
        _leg_strides, _prev_stance = torch.zeros(N, 2, dtype=torch.long), torch.zeros(N, 2, dtype=torch.bool)

    vic = object.__new__(VicSteering)
    vic.__dict__.update(env=env, _fresh=Probe._fresh)
    monkeypatch.setattr(VicSteering.__mro__[1], "reset", lambda self, ids: seen.setdefault("super", True))
    env.control_manager = vic
    env.progress_buf[:] = 40
    env.progress_buf[:5] = 1
    env.terminate_buf[:10] = True
    env.reset()
    assert vic._fall_acc == 5 and seen["super"] and getattr(env, "_ended_progress", None) is None
    monkeypatch.undo()
    pct = object.__new__(CadenceGaitPercentSteering)
    pct.__dict__.update(env=env, **{k: getattr(Probe, k).clone() for k in ("_leg_onset", "_leg_stride", "_leg_strides", "_prev_stance")})
    monkeypatch.setattr(CadenceGaitPercentSteering.__mro__[1], "reset", lambda self, ids: None)
    env.control_manager = pct
    env.progress_buf[:] = 40
    env.reset()
    assert (pct._leg_onset == (0 if switch else 40)).all()
