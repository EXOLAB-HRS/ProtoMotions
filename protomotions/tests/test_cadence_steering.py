"""Behavior tests for the c-a7-cadence candidate (command, measurement, reward, labels)."""
from types import SimpleNamespace
import torch
from protomotions.envs.control.cadence_steering import CadenceSteering, CadenceSteeringConfig
from protomotions.envs.obs.cadence import compute_cadence_cond_from_motion_lib
from protomotions.envs.rewards.locomotion_quality import cadence_tracking, cadence_phase_contact

BODIES = ["Pelvis", "L_Ankle", "L_Toe", "R_Ankle", "R_Toe"]


def make(n, step_period):
    root = torch.zeros(n, 3)
    pos = torch.full((n, len(BODIES), 3), .2)
    env = SimpleNamespace(num_envs=n, device="cpu", dt=1/30,
        progress_buf=torch.zeros(n, dtype=torch.long),
        robot_config=SimpleNamespace(kinematic_info=SimpleNamespace(body_names=BODIES)),
        simulator=SimpleNamespace(get_root_state=lambda: SimpleNamespace(root_pos=root),
                                  get_robot_state=lambda: SimpleNamespace(rigid_body_pos=pos)))
    c = CadenceSteering(CadenceSteeringConfig(tar_speed_min=.5, tar_speed_max=1.5,
        heading_change_steps_min=90, heading_change_steps_max=181), env)
    c.reset(torch.arange(n))

    def walk(steps):
        for _ in range(steps):
            t = int(env.progress_buf[0]) + 1
            env.progress_buf += 1
            left = (t // step_period) % 2 == 0
            pos[..., 2] = .2
            pos[:, 1 if left else 3, 2] = .03
            c.step()
    return c, env, walk


def test_measured_cadence_matches_alternating_contacts():
    c, env, walk = make(4, step_period=18)
    walk(120)
    torch.testing.assert_close(c._measured, torch.full((4,), 30 / 18))
    assert (c._strikes >= 2).all()


def test_measured_cadence_decays_without_steps():
    c, env, walk = make(2, step_period=18)
    walk(60)
    before = c._measured.clone()
    for _ in range(60):
        env.progress_buf += 1
        c.step()
    assert (c._measured < before / 2).all()


def test_ratio_command_range_and_natural_share():
    torch.manual_seed(2944)
    c, env, walk = make(4000, step_period=18)
    c._resample_task(torch.arange(4000))
    walking = c._goal_speed > 0
    ratio = c._ratio[walking]
    assert ((ratio >= .9) & (ratio <= 1.1)).all()
    assert .25 < (ratio == 1).float().mean() < .35
    assert (c._ratio[~walking] == 1).all()


def test_cadence_reward_is_neutral_when_invalid():
    measured = torch.tensor([1.8, 1.8, 1.62])
    target = torch.tensor([1.8, 1.62, 1.8])
    valid = torch.tensor([True, True, False])
    r = cadence_tracking(measured, target, valid, relative_scale=.05)
    assert r[0] == 1 and r[2] == 1
    assert r[1] < .1


def test_expert_labels_follow_frame_index(tmp_path):
    labels = torch.tensor([1., .9, 1.1, 1., 1.05])
    path = tmp_path / "labels.pt"
    torch.save(dict(labels=labels, pack_frames=5), path)
    lib = SimpleNamespace(length_starts=torch.tensor([0, 3]), motion_num_frames=torch.tensor([3, 2]),
                          motion_dt=torch.tensor([.1, .1]))
    out = compute_cadence_cond_from_motion_lib(lib, torch.tensor([0, 0, 1, 1]),
                                               torch.tensor([.1, .5, 0., .1]), 1/30, str(path))
    torch.testing.assert_close(out[:, 0], torch.tensor([.9, 1.1, 1., 1.05]))


def make_phase(n, step_period):
    from protomotions.envs.control.cadence_steering import CadencePhaseSteering, CadencePhaseSteeringConfig
    root = torch.zeros(n, 3)
    pos = torch.full((n, len(BODIES), 3), .2)
    env = SimpleNamespace(num_envs=n, device="cpu", dt=1/30,
        progress_buf=torch.zeros(n, dtype=torch.long),
        robot_config=SimpleNamespace(kinematic_info=SimpleNamespace(body_names=BODIES)),
        simulator=SimpleNamespace(get_root_state=lambda: SimpleNamespace(root_pos=root),
                                  get_robot_state=lambda: SimpleNamespace(rigid_body_pos=pos)))
    c = CadencePhaseSteering(CadencePhaseSteeringConfig(tar_speed_min=.5, tar_speed_max=1.5,
        heading_change_steps_min=900, heading_change_steps_max=901), env)
    c.reset(torch.arange(n))
    c._tar_speed[:] = 1.0
    c._ratio[:] = 1.0

    def walk(steps):
        for _ in range(steps):
            t = int(env.progress_buf[0]) + 1
            env.progress_buf += 1
            left = (t // step_period) % 2 == 0
            pos[..., 2] = .2
            pos[:, 1 if left else 3, 2] = .03
            c.step()
    return c, walk


def test_clock_syncs_on_first_onset_and_runs_at_target_rate():
    c, walk = make_phase(2, step_period=18)
    assert not c._synced.any()
    walk(30)
    assert c._synced.all()
    before = c._phase.clone()
    walk(1)
    # The base class ramps _tar_speed inside step(); the clock uses the ramped value.
    f = c.target_ratio() * (c.config.cadence_f0_slope * c._tar_speed + c.config.cadence_f0_intercept)
    torch.testing.assert_close(torch.remainder(c._phase - before, 2 * torch.pi), torch.pi * f / 30)


def test_phase_reward_prefers_matching_stance_foot():
    contact = torch.tensor([[True, False], [False, True], [True, True], [False, True]])
    stance_left = torch.tensor([True, True, True, True])
    single = torch.tensor([True, True, True, False])
    r = cadence_phase_contact(contact, stance_left, single)
    torch.testing.assert_close(r, torch.tensor([1., 0., 1., 1.]))


def test_clock_keeps_phase_through_command_resample():
    c, walk = make_phase(2, step_period=18)
    walk(30)
    phase = c._phase.clone()
    c._resample_task(torch.arange(2))
    assert c._synced.all()
    torch.testing.assert_close(c._phase, phase)


# ---- v42 candidate (2026-12-08): cadence_missing closes the "no steps = cadence 1" hole -----------------------------

def make_grace(n, grace, speed=1.0, step_period=None):
    """CadenceSteering with a fixed walking command (no resample in the test window); feet stay up unless step_period."""
    from types import SimpleNamespace as NS
    root = torch.zeros(n, 3)
    pos = torch.full((n, len(BODIES), 3), .2)
    env = NS(num_envs=n, device="cpu", dt=1/30, progress_buf=torch.zeros(n, dtype=torch.long),
             robot_config=NS(kinematic_info=NS(body_names=BODIES)),
             simulator=NS(get_root_state=lambda: NS(root_pos=root), get_robot_state=lambda: NS(rigid_body_pos=pos)))
    c = CadenceSteering(CadenceSteeringConfig(tar_speed_min=.5, tar_speed_max=1.5, heading_change_steps_min=900,
                                              heading_change_steps_max=901, cadence_min_speed=.3, cadence_intervals=4,
                                              cadence_missing_grace_s=grace), env)
    c.reset(torch.arange(n))
    env.progress_buf[:] = 0          # the env zeroes progress_buf after the control reset
    c._goal_speed[:] = speed
    c._tar_speed[:] = speed

    def run(steps):
        out = []
        for _ in range(steps):
            env.progress_buf += 1
            t = int(env.progress_buf[0])
            pos[..., 2] = .2
            if step_period:
                pos[:, 1 if (t // step_period) % 2 == 0 else 3, 2] = .03
            c.step()
            ctx = NS()
            c.populate_context(ctx)
            out.append((ctx.steering.cadence_valid.clone(), ctx.steering.cadence_missing.clone(),
                        cadence_tracking(ctx.steering.measured_cadence, ctx.steering.tar_cadence,
                                         ctx.steering.cadence_valid, .15, ctx.steering.cadence_missing)))
        return out
    return c, env, pos, run


def test_cadence_missing_off_by_default_keeps_old_reward():
    from types import SimpleNamespace as NS
    c, env, walk = make(3, step_period=18)
    c._goal_speed[:] = 1.
    c._tar_speed[:] = 1.
    for _ in range(90):
        env.progress_buf += 1
        c.step()
    ctx = NS()
    c.populate_context(ctx)
    assert not ctx.steering.cadence_missing.any()
    r_old = cadence_tracking(ctx.steering.measured_cadence, ctx.steering.tar_cadence, ctx.steering.cadence_valid, .15)
    r_new = cadence_tracking(ctx.steering.measured_cadence, ctx.steering.tar_cadence, ctx.steering.cadence_valid, .15,
                             ctx.steering.cadence_missing)
    torch.testing.assert_close(r_old, r_new)
    assert (r_old == 1).all()       # standing still: the old hole (reward 1 without strikes)


def test_standing_on_walking_command_reads_zero_after_grace():
    c, env, pos, run = make_grace(2, grace=1.0)
    out = run(60)
    missing = torch.stack([m for _, m, _ in out])[:, 0]
    reward = torch.stack([r for _, _, r in out])[:, 0]
    assert not missing[:29].any() and missing[30:].all()          # 30 steps = 1.0 s
    assert (reward[:29] == 1).all() and (reward[30:] == 0).all()


def test_walker_is_never_missing_and_gets_tracking_reward():
    c, env, pos, run = make_grace(2, grace=1.0, step_period=18)   # 0.6 s per step
    out = run(150)
    assert not torch.stack([m for _, m, _ in out]).any()
    valid = torch.stack([v for v, _, _ in out])[:, 0]
    assert valid[-30:].all()
    torch.testing.assert_close(c._measured, torch.full((2,), 30 / 18))


def test_stop_command_is_not_missing():
    c, env, pos, run = make_grace(2, grace=1.0, speed=0.0)
    out = run(60)
    assert not torch.stack([m for _, m, _ in out]).any()
    assert (torch.stack([r for _, _, r in out]) == 1).all()


def test_missing_window_restarts_on_resample_and_stop_to_walk():
    c, env, pos, run = make_grace(1, grace=1.0, speed=0.0)
    run(60)                                     # 2 s stop command: never missing
    c._goal_speed[:] = 1.0
    c._tar_speed[:] = 1.0                       # command becomes walking at t = 2 s
    out = run(45)
    missing = torch.stack([m for _, m, _ in out])[:, 0]
    assert not missing[:29].any() and missing[30:].all()
    c._resample_task(torch.arange(1))           # resample restarts the window
    c._goal_speed[:] = 1.0
    c._tar_speed[:] = 1.0
    out = run(10)
    assert not torch.stack([m for _, m, _ in out]).any()


def test_stopping_after_a_few_steps_is_missing_again():
    c, env, pos, run = make_grace(1, grace=1.0, step_period=18)
    run(40)                                     # a few alternating strikes, fewer than cadence_intervals + 1
    assert 0 < int(c._strikes[0]) < 4
    pos[..., 2] = .2
    out = []
    from types import SimpleNamespace as NS
    for _ in range(60):                         # feet stay up from here
        env.progress_buf += 1
        c.step()
        ctx = NS()
        c.populate_context(ctx)
        out.append(ctx.steering.cadence_missing[0].item())
    assert out[-1] and not out[0]


def test_grace_must_be_positive():
    import pytest
    with pytest.raises(ValueError):
        make_grace(1, grace=0.0)


def test_walk_stats_count_steady_walking_after_warmup():
    c, env, pos, run = make_grace(2, grace=1.0, step_period=18)
    c.walk_stats_enabled = True                  # BaseEnv sets this only when a reward curriculum is configured
    c._curr_root_pos[:] = 0
    run(150)                                     # 5 s; root does not move in this harness -> speed ratio 0
    n, v, vc, valid, stepping = c.pop_walk_stats().tolist()
    assert n == 2 * (150 - 90 + 1)              # steps with progress * dt >= 3 s
    assert v == 0 and abs(vc - n * 1.0) < 1e-3 and valid == n and stepping == n
    assert (c.pop_walk_stats() == 0).all()


def test_walk_stats_off_without_curriculum():
    c, env, pos, run = make_grace(1, grace=1.0, step_period=18)
    run(150)
    assert (c.pop_walk_stats() == 0).all()


def test_missing_stats_count_walking_and_missing_steps():
    """Review 12-08: per-epoch cadence_missing fraction (env.on_epoch_end logs it): 60 walking steps, missing from 1.0 s."""
    c, env, pos, run = make_grace(2, grace=1.0)
    out = run(60)
    missing = int(torch.stack([m for _, m, _ in out]).sum())
    n, k = c.pop_missing_stats().tolist()
    assert n == 120 and k == missing and 0 < k < n
    assert c.pop_missing_stats().tolist() == [0.0, 0.0]
    c0, _, _ = make(1, step_period=18)
    assert c0.pop_missing_stats() is None                        # grace off: nothing to log
