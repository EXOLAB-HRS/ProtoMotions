"""2026-12-26 gv2t round 5: ContinuousSteeringConfig.reset_heading_from_spawn and EnvConfig.stand_start_* (real BaseEnv.reset, stub simulator)."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

import protomotions
from protomotions.envs.base_env.config import EnvConfig
from protomotions.envs.base_env.env import BaseEnv
from protomotions.envs.control.continuous_steering import ContinuousSteering, ContinuousSteeringConfig
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion

N, DT = 400, 1 / 30
POSE = "robot_configs/human_model/human_model_v5_4/stand_pose.json"
REF = json.loads((Path(protomotions.__file__).parent / POSE).read_text())
NAMES = list(REF["dof_pos"])[::-1]                     # another order than the file's: values must be matched by name


class StubEnv(BaseEnv):
    context = None

    def __init__(self, prob=0.0, heading=False, hold=(1.0, 4.0), push=0.1, face_x=False):
        self.num_envs, self.device, self.dt, self.max_episode_length = N, "cpu", DT, 300
        self.config = NS(reset_progress_before_controls=True, stand_start_prob=prob, stand_start_pose_file=POSE, stand_start_hold_s=hold, stand_start_push=push, stand_start_face_x=face_x)
        self.robot_config = NS(reset_noise=None, human_model_profile=None, kinematic_info=NS(dof_names=NAMES))
        self.yaw = torch.linspace(-math.pi + .01, math.pi - .01, N)
        self.applied, self.masks = None, None
        self.simulator = NS(get_root_state=lambda *_: NS(root_pos=self.applied.root_pos, root_rot=self.applied.root_rot, root_vel=self.applied.root_vel), reset_envs=self._apply)
        self.terrain = NS(get_ground_heights=lambda xy: xy[:, :1] * 0 + 0.25)
        self.state_history = NS()
        self.sensory_delay = self._current_noisy_obs = None
        self.progress_buf = torch.full((N,), 7)
        self.reset_buf, self.terminate_buf = torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool)
        self.prev_contact_force_magnitudes = torch.zeros(N, 1)
        self._current_raw_action = self._current_processed_action = torch.zeros(N, 1)
        self.control_manager = ContinuousSteering(ContinuousSteeringConfig(tar_speed_min=.5, tar_speed_max=1.5, stop_probability=.3, fixed_fraction=.3, turn_fraction=.1,
            turn_angle_max=math.pi / 2, heading_change_steps_min=90, heading_change_steps_max=181, reset_speed_from_spawn=True, reset_heading_from_spawn=heading), self)

    def _apply(self, states, objects, env_ids):
        self.applied = states

    def _frames(self):
        q = torch.tensor((Rotation.from_euler("z", self.yaw.numpy()) * Rotation.from_euler("y", 0.2)).as_quat(), dtype=torch.float)
        return ResetState(root_pos=torch.tensor([[3., -2., 1.4]]).repeat(N, 1), root_rot=q, root_vel=torch.ones(N, 3), root_ang_vel=torch.ones(N, 3),
                          dof_pos=torch.full((N, len(NAMES)), .7), dof_vel=torch.ones(N, len(NAMES)), state_conversion=StateConversion.COMMON)

    def compute_default_reset_state(self, *_):
        return self._frames(), torch.zeros(N)

    def compute_ref_reset_state(self, ids, *_, **__):
        return self._frames()[ids], torch.zeros(len(ids))

    def _get_ref_reset_envs(self, ids, *_):
        return ids, torch.zeros(len(ids), dtype=torch.long), torch.arange(len(ids)).float()

    def _reset_state_history(self, env_ids, default_mask, ref_env_ids, motion_ids, motion_times, *_, **__):
        self.masks = (default_mask.clone(), ref_env_ids.clone(), motion_times.clone())

    def compute_observations(self, *_, **__):
        pass

    def get_obs(self):
        return {}


def wrapped(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def run(env, steps):
    c, speed, theta = env.control_manager, [], []
    for _ in range(steps):
        env.progress_buf += 1
        c.step()
        speed.append(c._tar_speed.clone()); theta.append(c._tar_dir_theta.clone())
    return torch.stack(speed), torch.stack(theta)


def test_defaults_are_off():
    c = EnvConfig.__dataclass_fields__
    assert c["stand_start_prob"].default == 0.0 and c["stand_start_pose_file"].default is None and c["stand_start_face_x"].default is False
    assert ContinuousSteeringConfig().reset_heading_from_spawn is False


def test_off_keeps_world_x_and_draws_nothing():
    torch.manual_seed(0); env = StubEnv(); env.reset(); c = env.control_manager
    assert (c._tar_dir_theta == 0).all() and torch.equal(c._tar_dir, torch.tensor([[1., 0.]]).repeat(N, 1)) and (c._goal_heading[c._mode != 2] == 0).all()
    state = torch.get_rng_state(); assert env._draw_stand_starts(torch.arange(N)) is None; assert torch.equal(state, torch.get_rng_state())
    assert (env.applied.dof_pos == .7).all() and not env.masks[0].any() and len(env.masks[1]) == N


def test_heading_from_spawn():
    torch.manual_seed(0); env = StubEnv(heading=True); env.reset(); c = env.control_manager
    assert wrapped(c._tar_dir_theta - env.yaw).abs().max() < 1e-4
    assert torch.allclose(c._tar_dir, torch.stack((env.yaw.cos(), env.yaw.sin()), -1), atol=1e-4) and torch.equal(c._tar_face_dir, c._tar_dir)
    turn = c._mode == 2; assert 0 < turn.sum() < N
    assert wrapped(c._goal_heading - env.yaw)[~turn].abs().max() < 1e-4 and wrapped(c._goal_heading - env.yaw)[turn].abs().max() <= math.pi / 2 + 1e-4
    mode = c._mode.clone(); _, theta = run(env, 299)                                              # also after resampling: straight groups never turn
    assert wrapped(theta - env.yaw)[:, mode != 2].abs().max() < 1e-4 and wrapped(theta - env.yaw)[:, mode == 2].abs().max() > .5
    assert (theta[1:] - theta[:-1]).abs().max() <= c.config.yaw_rate * DT + 1e-5


@pytest.mark.parametrize("prob", [0.2, 1.0])
def test_stand_start(prob):
    torch.manual_seed(1); env = StubEnv(prob=prob, heading=True); env.reset(); c, s = env.control_manager, env.applied
    st = env._stand_start_steps > 0
    assert abs(float(st.float().mean()) - prob) < .06 and env._stand_start_steps[st].min() >= 30 and env._stand_start_steps[st].max() <= 120
    want = (Rotation.from_euler("z", env.yaw.numpy()) * Rotation.from_euler("y", REF["root_pitch"])).as_matrix()
    assert np.abs(Rotation.from_quat(s.root_rot.numpy()).as_matrix() - want)[st.numpy()].max() < 1e-5
    assert torch.allclose(s.root_pos[st], torch.tensor([3., -2., .25 + REF["root_height"]])) and (s.root_pos[~st] == torch.tensor([3., -2., 1.4])).all()
    assert torch.allclose(s.dof_pos[st], torch.tensor([REF["dof_pos"][n] for n in NAMES])) and (s.dof_pos[~st] == .7).all()
    assert (s.dof_vel[st] == 0).all() and (s.root_ang_vel[st] == 0).all() and (s.root_vel[st, 2] == 0).all() and s.root_vel[st, :2].abs().max() <= .1
    assert (s.root_vel[~st] == 1).all() and (s.dof_vel[~st] == 1).all()
    mask, ref, times = env.masks                                                                 # history: standing envs repeat their start state
    assert torch.equal(mask, st) and torch.equal(ref, (~st).nonzero(as_tuple=True)[0]) and torch.equal(times, ref.float())
    assert (c._mode[st] >= 1).all() and (c._goal_speed[st] == 0).all()
    speed, theta = run(env, 299); held = torch.arange(1, 300)[:, None] < env._stand_start_steps[None]
    assert (speed[:, st][held[:, st]] == 0).all() and wrapped(theta - env.yaw)[:, st][held[:, st]].abs().max() < 1e-4
    assert (speed[-1, st] > 0).float().mean() > .4                                               # they walk afterwards (stop probability 0.3)


def test_stand_start_faces_the_command():
    """stand_start_face_x: only the standing starts turn to +x = the command direction at reset; the drawn frames and every random number stay"""
    out = []
    for face in (False, True):
        torch.manual_seed(5); env = StubEnv(prob=0.2, face_x=face); env.reset(); out.append((env, env.applied, env.control_manager._tar_speed.clone(), torch.get_rng_state()))
    (e0, a0, v0, r0), (e1, a1, v1, r1) = out
    st = e1._stand_start_steps > 0
    assert 40 < int(st.sum()) < 120 and torch.equal(e0._stand_start_steps, e1._stand_start_steps) and torch.equal(r0, r1) and torch.equal(v0, v1)
    want = Rotation.from_euler("y", REF["root_pitch"]).as_matrix()
    assert np.abs(Rotation.from_quat(a1.root_rot[st].numpy()).as_matrix() - want).max() < 1e-5
    assert torch.equal(a0.root_rot[~st], a1.root_rot[~st]) and torch.equal(a0.root_pos, a1.root_pos) and torch.equal(a0.dof_pos, a1.dof_pos) and torch.equal(a0.root_vel, a1.root_vel)
    c = e1.control_manager
    assert torch.equal(c._tar_dir, torch.tensor([[1., 0.]]).repeat(N, 1)) and (c._tar_speed[st] == 0).all()
    _, theta = run(e1, 299); held = torch.arange(1, 300)[:, None] < e1._stand_start_steps[None]
    assert (theta[:, st][held[:, st]] == 0).all()


def test_second_reset_clears_the_standing_flag():
    torch.manual_seed(2); env = StubEnv(prob=1.0, heading=True); env.reset(); env.config.stand_start_prob = 1e-9; env.reset()
    assert (env._stand_start_steps == 0).all() and (env.applied.dof_pos == .7).all()


def test_pose_with_other_joints_is_refused():
    env = StubEnv(prob=1.0); env.robot_config.kinematic_info.dof_names = NAMES[:-1]
    with pytest.raises(ValueError):
        env._load_stand_pose()
