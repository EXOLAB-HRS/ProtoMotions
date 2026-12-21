"""Candidate reward kernels owned by a9/a10 (a7 follow-up experiments)."""
import torch
from torch import Tensor


def head_upright(body_rot: Tensor, body_index: int, tilt_scale: float = 0.174533) -> Tensor:
    """World head-up tilt; xyzw, yaw-invariant, rejects upside-down heads too."""
    q = body_rot[:, body_index]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    up_z = (1 - 2 * (q[:, 0].square() + q[:, 1].square())).clamp(-1, 1)
    # Squared chord distance is well-conditioned at zero tilt, unlike acos.
    return torch.exp(-2 * (1 - up_z) / (tilt_scale * tilt_scale))


def head_angular_stability(body_ang_vel: Tensor, body_index: int,
                           speed_scale: float = 0.8, linear_mix: float = 0.0, span: float = 8.0) -> Tensor:
    """Suppress world pitch/roll angular velocity; leave yaw free for steering.
    linear_mix > 0 (2026-12-21 e02 F5; 0 = the original expression): (1 - m) exp(-z^2) + m clamp(1 - z / span, 0, 1),
    z = |omega_xy| / speed_scale, so the reward keeps a slope where exp(-z^2) is flat."""
    if linear_mix <= 0:
        return torch.exp(-body_ang_vel[:, body_index, :2].square().sum(-1) / speed_scale**2)
    z2 = body_ang_vel[:, body_index, :2].square().sum(-1) / speed_scale**2
    return (1 - linear_mix) * torch.exp(-z2) + linear_mix * (1 - z2.sqrt() / span).clamp(0, 1)


def reference_bounded_head_motion(
    body_rot: Tensor,
    body_ang_vel: Tensor,
    head_index: int,
    chest_index: int,
    tilt_limit_rad: float,
    relative_speed_limit_rad_s: float,
) -> Tensor:
    """Reward head motion inside a measured reference envelope.

    Shared world rotation of the head and chest cancels in the relative angular
    velocity term.  Values inside both limits receive full credit; only excess
    is penalized.  Limits are experiment data, not anatomical constants.
    """
    q = body_rot[:, head_index]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    up_z = (1 - 2 * (q[:, 0].square() + q[:, 1].square())).clamp(-1, 1)
    tilt = torch.acos(up_z)
    relative_speed = (
        body_ang_vel[:, head_index] - body_ang_vel[:, chest_index]
    ).norm(dim=-1)
    tilt_excess = torch.relu(tilt / tilt_limit_rad - 1)
    speed_excess = torch.relu(relative_speed / relative_speed_limit_rad_s - 1)
    return torch.exp(-(tilt_excess.square() + speed_excess.square()))


def target_second_difference(current: Tensor, history: Tensor,
                             scale: float = 0.05) -> Tensor:
    """Bounded PD-target second-difference reward, radians per 30-Hz step².

    history excludes current: history[:,0] is t-1, history[:,1] is t-2.
    This is a command smoothness proxy, not measured physical jerk.
    The component uses the environment's reset grace period.
    """
    delta2 = current - 2 * history[:, 0] + history[:, 1]
    return torch.exp(-delta2.square().mean(-1) / scale**2)


def head_roll_stability(
    body_rot: Tensor,
    body_ang_vel: Tensor,
    head_index: int,
    root_index: int,
    roll_scale_rad: float,
    roll_rate_scale_rad_s: float,
) -> Tensor:
    """Penalize head roll angle and roll rate, read in the root heading frame.

    Owner: b2-a7-headroll / a7-headroll. On a7 the head's excess over the
    reference is lateral: roll rate ~3x and a speed-dependent standing tilt
    (+4.5 deg at 0.8 m/s, -10.2 deg at 1.2 m/s), while pitch matches the
    reference.  Terms that also weigh pitch, or that give full credit inside a
    p95 envelope, leave most of that motion unpenalized, so this reads only the
    roll axis and pulls continuously toward zero.

    The heading frame comes from the root's forward axis projected on the
    ground, so steering yaw is not penalized.  xyzw quaternions.
    """
    qr = body_rot[:, root_index]
    qr = qr / qr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = qr.unbind(-1)
    fwd = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z)), dim=-1)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    left = torch.stack((-fwd[:, 1], fwd[:, 0]), dim=-1)

    qh = body_rot[:, head_index]
    qh = qh / qh.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = qh.unbind(-1)
    up = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1)
    roll = torch.atan2((up[:, :2] * left).sum(-1), up[:, 2])
    roll_rate = (body_ang_vel[:, head_index, :2] * fwd).sum(-1)
    return torch.exp(-((roll / roll_scale_rad).square() + (roll_rate / roll_rate_scale_rad_s).square()))


def pelvis_yaw_stability(root_rot: Tensor, tar_face_dir: Tensor, yaw_scale_rad: float) -> Tensor:
    """Penalize pelvis yaw away from the commanded facing direction.

    Owner: method 1 Stage B (b2 ... -pyaw).  Every a7-lineage policy fails the
    Stage B 1.4 m/s hold on pelvis yaw (8.4 deg mean |error| against the 7.6 deg
    reference maximum), almost all of it stride-to-stride sway rather than a
    heading offset.  The heading reward's facing term is clamp(cos(error)),
    which charges 0.3% of the heading reward for that sway, so nothing opposes
    it.  xyzw quaternions; the yaw is read from the root forward axis projected
    on the ground, the same angle the gate scores.
    """
    q = root_rot / root_rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = q.unbind(-1)
    fwd_x, fwd_y = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    err = torch.atan2(fwd_y * tar_face_dir[:, 0] - fwd_x * tar_face_dir[:, 1],
                      fwd_x * tar_face_dir[:, 0] + fwd_y * tar_face_dir[:, 1])
    return torch.exp(-(err / yaw_scale_rad).square())


def speed_transition_tracking(root_pos, prev_root_pos, tar_dir, tar_speed, speed_transition, dt,
                              vel_err_scale, overspeed_err_scale=None,
                              overspeed_tail_scale=None, overspeed_tail_weight=0.0,
                              underspeed_tail_scale=None, underspeed_tail_weight=0.0, score_in="transition"):
    """Speed tracking scored only while the speed command changes and just after.

    Outside a transition the reward is 1, so the term adds no gradient and no bias
    there; inside it is exp(-vel_err_scale * err^2) with err the commanded speed
    minus the root speed along the commanded direction, as in the heading reward.
    score_in="steady" (teacher_se_v1_s3) inverts the mask: the same error is scored only
    outside transitions, for a steady-state speed term separate from heading_rew.
    """
    speed = ((root_pos - prev_root_pos)[..., :2] / dt * tar_dir).sum(-1)
    scale = vel_err_scale if overspeed_err_scale is None else torch.where(
        speed > tar_speed, overspeed_err_scale, vel_err_scale)
    error_sq = (tar_speed - speed).square()
    tracked = torch.exp(-scale * error_sq)
    if overspeed_tail_scale is not None and overspeed_tail_weight > 0:
        tail = torch.exp(-overspeed_tail_scale * error_sq)
        tracked = torch.where(speed > tar_speed,
                              (1 - overspeed_tail_weight) * tracked + overspeed_tail_weight * tail,
                              tracked)
    if underspeed_tail_scale is not None and underspeed_tail_weight > 0:
        tail = torch.exp(-underspeed_tail_scale * error_sq)
        tracked = torch.where(speed < tar_speed,
                              (1 - underspeed_tail_weight) * tracked + underspeed_tail_weight * tail,
                              tracked)
    active = speed_transition if score_in == "transition" else ~speed_transition
    return torch.where(active, tracked, torch.ones_like(tracked))


def head_yaw_stability(body_ang_vel: Tensor, head_index: int, chest_index: int,
                       yaw_rate_scale_rad_s: float) -> Tensor:
    """Penalize neck-driven head yaw rate: head minus chest world yaw rate.

    Owner: f2 stage of the first steering teacher (p2f2, p1f2). reference_bounded_head_motion leaves
    head yaw sway unpenalized: shared head/chest turning cancels, and its
    77 deg/s p95 envelope gives full credit to most stride-to-stride sway.
    Measured on the v4 train pack (clip-mean, 10% edges dropped),
    |w_head,z - w_chest,z| has median 22.5 deg/s and max 42.9 deg/s, while P2
    reached 46.5 deg/s. Steering turns rotate chest and head together and are
    not charged; head-pelvis yaw is left alone because humans counter-rotate
    the head against the pelvis (reference median 41 deg/s).
    """
    rate = body_ang_vel[:, head_index, 2] - body_ang_vel[:, chest_index, 2]
    return torch.exp(-(rate / yaw_rate_scale_rad_s).square())


def knee_gait_shape(dof_pos: Tensor, rigid_body_vel: Tensor, knee_dof_ids: Tensor,
                    ankle_body_ids: Tensor, stance_knee_max_rad: float, stance_scale_rad: float,
                    swing_knee_min_rad: float, swing_scale_rad: float) -> Tensor:
    """Pull stance-knee extension and swing-knee flexion toward the human reference.

    Owner: p2f3a (first steering teacher, naturalness). P2F1 walks with a bent,
    short-stepping knee: stance knee median 8.0 vs 5.1 deg and swing median 35.8
    vs 43.2 deg against the v4 train pack (forward clips 0.8-1.25 m/s). Stance and
    swing are read per leg from the ankle's horizontal speed (stance below 0.2-0.3
    m/s, swing above 1.2-1.5 m/s, soft masks), the split used to measure the
    reference. Only bending past the stance bound, or flexing less than the swing
    bound, is charged.
    """
    q = dof_pos[:, knee_dof_ids]
    speed = rigid_body_vel[:, ankle_body_ids, :2].norm(dim=-1)
    stance = ((0.3 - speed) / 0.1).clamp(0, 1)
    swing = ((speed - 1.2) / 0.3).clamp(0, 1)
    bent = torch.relu(q - stance_knee_max_rad) / stance_scale_rad
    straight = torch.relu(swing_knee_min_rad - q) / swing_scale_rad
    return torch.exp(-(stance * bent.square() + swing * straight.square()).sum(-1))


def cadence_tracking(measured_cadence: Tensor, tar_cadence: Tensor, cadence_valid: Tensor,
                     relative_scale: float, cadence_missing: Tensor | None = None) -> Tensor:
    """Cadence tracking for the c-a7-cadence candidate (CadenceSteering).

    exp(-((f - f*) / (relative_scale * f*))^2) with f the measured and f* the commanded
    cadence in steps/s. Outside walking commands, or before two alternating steps
    after a reset, the reward is 1 so the term adds no gradient there.

    cadence_missing (optional, v42 candidate 2026-12-08; bound to ctx.steering.cadence_missing
    only by recipes that set CadenceSteeringConfig.cadence_missing_grace_s): where True (walking
    command, no valid strikes, grace elapsed) the reward is 0 instead of 1, so never stepping
    no longer earns the maximum. Unbound (None) keeps the old behaviour.
    """
    error = (measured_cadence - tar_cadence) / (relative_scale * tar_cadence.clamp_min(1e-3))
    reward = torch.where(cadence_valid, torch.exp(-error.square()), torch.ones_like(error))
    if cadence_missing is not None:
        reward = torch.where(cadence_missing, torch.zeros_like(reward), reward)
    return reward


def cadence_phase_contact(foot_contact: Tensor, phase_stance_left: Tensor,
                          phase_single_support: Tensor) -> Tensor:
    """Gait-clock stance reward for teacher_cadence_v1 (CadencePhaseSteering).

    1 when the clock's stance foot is down during the single-support window of its half
    cycle, else 0. The other foot is not judged: penalising its contact pushed the first
    teacher_cadence_v1 run to long steps and a 5% lower cadence. Outside the window
    (double support) or while the clock is inactive the reward is 1.
    """
    stance = torch.where(phase_stance_left, foot_contact[:, 0], foot_contact[:, 1]).float()
    return torch.where(phase_single_support, stance, torch.ones_like(stance))


def cadence_phase_contact_signed(foot_contact: Tensor, phase_stance_left: Tensor,
                                 phase_single_support: Tensor) -> Tensor:
    """Signed gait-clock contact reward for teacher_cadence_v1 r3 (CadencePhaseSteering).

    In the single-support window of each half cycle: +1 when the clock's stance foot is
    down and the other foot is up, -1 for the mirrored pattern (stepping against the
    clock), 0 for double support or flight. 0 outside the window or while the clock is
    inactive. The r2 0/1 reward started at 0.82 for the parent's natural gait and gave
    little signal to follow rho*; here following the clock and opposing it differ by 2.
    """
    left, right = foot_contact[:, 0], foot_contact[:, 1]
    stance = torch.where(phase_stance_left, left, right)
    swing = torch.where(phase_stance_left, right, left)
    signed = (stance & ~swing).float() - (swing & ~stance).float()
    return torch.where(phase_single_support, signed, torch.zeros_like(signed))


def quiet_stance(dof_vel, root_pos, prev_root_pos, tar_speed, speed_transition, dt,
                 dof_vel_scale, root_vel_err_scale):
    """Quiet standing once a stop command has settled (teacher_se_v1_s3stop, 2026-10-25).

    Active only when the commanded speed is 0 and no speed transition is running; elsewhere the
    reward is 1, so walking gets no gradient from it. heading_rew alone also rewards stepping in
    place and slow sway at a stop (root speed ~0), so this scores joint stillness,
    exp(-mean(qdot^2) / dof_vel_scale^2), times root stillness, exp(-root_vel_err_scale * v^2).
    With dof_vel_scale 0.5 rad/s, six leg joints swinging at 3 rad/s keep ~2 % of the term.
    """
    v = ((root_pos - prev_root_pos)[..., :2] / dt).norm(dim=-1)
    still = torch.exp(-dof_vel.square().mean(-1) / dof_vel_scale ** 2) * torch.exp(-root_vel_err_scale * v.square())
    standing = (tar_speed <= 0) & ~speed_transition
    return torch.where(standing, still, torch.ones_like(still))
