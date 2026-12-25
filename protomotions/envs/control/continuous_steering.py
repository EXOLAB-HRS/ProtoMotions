"""Candidate continuous-command control owned by b1-a7.

Uses the existing steering context and observations, so a7 weights stay compatible.
"""
from dataclasses import dataclass
import math
import torch
from protomotions.envs.control.steering_control import SteeringControl, SteeringControlConfig
from protomotions.utils import rotations


@dataclass
class ContinuousSteeringConfig(SteeringControlConfig):
    _target_: str = "protomotions.envs.control.continuous_steering.ContinuousSteering"
    fixed_fraction: float = 0.3
    turn_fraction: float = 0.2
    acceleration_min: float = 0.2
    acceleration_max: float = 0.8
    speed_anchor_targets: tuple[float, ...] | None = None
    speed_anchor_probability: float = 0.0
    acceleration_anchor_targets: tuple[float, ...] | None = None
    acceleration_anchor_probability: float = 0.0
    transition_pair_targets: tuple[tuple[float, float], ...] | None = None
    transition_pair_probability: float = 0.0
    transition_pair_source_band: float = 0.05
    yaw_rate: float = 0.35
    turn_angle_max: float = math.pi / 4
    full_heading_for_turn: bool = False
    independent_facing_fraction: float = 0.0
    # Opt-in Stage D candidate: bounded relative facing with synchronized ramps.
    # None preserves the original absolute, instantaneous facing behavior.
    facing_offset_max: float | None = None
    facing_yaw_rate: float = 0.5
    # Only continuous groups sample stops; other targets use tar_speed_min/max.
    stop_probability: float = 0.1
    # Seconds after a speed ramp ends that still count as a speed transition
    # (EnvContext.steering.speed_transition). Read only by transition rewards.
    transition_hold_seconds: float = 1.0
    # > 0: after the hold, the transition also lasts until the trailing 1 s mean of
    # the speed along tar_dir is within this band of tar_speed. 0 keeps time only.
    transition_settle_band: float = 0.0
    # 2026-12-08 v42 candidate (None = old behaviour): longest time (s) the settle band may extend a transition after
    # the hold. Without a cap a policy that never reaches the commanded speed stays "unsettled" forever, so
    # steady_speed_tracking (score_in="steady") returns its neutral 1 instead of scoring it. CPU check with a standing
    # policy and the rb1 command schedule (output/261208/e06_v42_training_prep): the steady term scores 38 % of
    # walking-command env-steps (mostly the fixed group, which never enters a transition), 47 % with a 2 s cap.
    transition_settle_max_seconds: float | None = None
    # Optional command lookahead exposed only to observations by a recipe.
    preview_seconds: float = 0.0
    # If set, accelerating speed commands use this horizon; deceleration and
    # coupled turns keep preview_seconds.
    acceleration_preview_seconds: float | None = None
    # Keep long braking preview for a full stop while shortening walking-speed deceleration.
    nonstop_deceleration_preview_seconds: float | None = None
    # Observation-only lead below the next walking target during a deceleration ramp.
    nonstop_deceleration_preview_undershoot_mps: float = 0.0
    nonstop_deceleration_preview_undershoot_min_goal_mps: float = 0.0
    # teacher_se_v1 stage 2: on reset, start the ramping command (modes 1 and 2) at the spawn frame's horizontal root
    # speed instead of 1 m/s, so a moving AMASS spawn with a stop goal decelerates from its own speed (r25: ~10 % of
    # starts fell within 3 s of a reset). The fixed group (mode 0) keeps its constant command.
    reset_speed_from_spawn: bool = False
    # 2026-12-25 gv2t round 5 (default off = unchanged): on reset, the commanded travel and facing direction start at the heading of the
    # spawned body instead of the world x axis. The AMASS walking pack faces -x in 74 % of the sampled start frames, so with the fixed +x
    # command most episodes began with a turn of about 180 deg. Groups 0 and 1 then keep that direction, group 2 turns relative to it.
    reset_heading_from_spawn: bool = False


class ContinuousSteering(SteeringControl):
    def __init__(self, config, env):
        super().__init__(config, env)
        if not (0 <= config.fixed_fraction < 1 and 0 <= config.turn_fraction <= 1-config.fixed_fraction):
            raise ValueError("Invalid fixed/turn group fractions")
        if not (0 < config.acceleration_min <= config.acceleration_max and config.yaw_rate > 0):
            raise ValueError("Command rate limits must be positive")
        if not math.isfinite(config.preview_seconds) or config.preview_seconds < 0:
            raise ValueError("preview_seconds must be finite and nonnegative")
        if config.acceleration_preview_seconds is not None and (
            not math.isfinite(config.acceleration_preview_seconds)
            or config.acceleration_preview_seconds < 0
        ):
            raise ValueError("acceleration_preview_seconds must be finite and nonnegative")
        if config.nonstop_deceleration_preview_seconds is not None and (
            not math.isfinite(config.nonstop_deceleration_preview_seconds)
            or config.nonstop_deceleration_preview_seconds < 0
        ):
            raise ValueError("nonstop_deceleration_preview_seconds must be finite and nonnegative")
        undershoot = getattr(config, "nonstop_deceleration_preview_undershoot_mps", 0.0)
        if not math.isfinite(undershoot) or undershoot < 0:
            raise ValueError("nonstop_deceleration_preview_undershoot_mps must be finite and nonnegative")
        min_goal = getattr(config, "nonstop_deceleration_preview_undershoot_min_goal_mps", 0.0)
        if not math.isfinite(min_goal) or min_goal < 0:
            raise ValueError("nonstop_deceleration_preview_undershoot_min_goal_mps must be finite and nonnegative")
        if not 0 <= config.speed_anchor_probability <= 1:
            raise ValueError("speed_anchor_probability must be in [0, 1]")
        if config.speed_anchor_probability > 0 and (
            not config.speed_anchor_targets or any(
                not math.isfinite(speed) or not config.tar_speed_min <= speed <= config.tar_speed_max
                for speed in config.speed_anchor_targets
            )
        ):
            raise ValueError("speed_anchor_targets must be finite speeds inside the command range")
        if not 0 <= config.acceleration_anchor_probability <= 1:
            raise ValueError("acceleration_anchor_probability must be in [0, 1]")
        if config.acceleration_anchor_probability > 0 and (
            not config.acceleration_anchor_targets or any(
                not math.isfinite(rate) or not config.acceleration_min <= rate <= config.acceleration_max
                for rate in config.acceleration_anchor_targets
            )
        ):
            raise ValueError("acceleration_anchor_targets must be finite rates inside the command range")
        if not 0 <= config.transition_pair_probability <= 1:
            raise ValueError("transition_pair_probability must be in [0, 1]")
        if not math.isfinite(config.transition_pair_source_band) or config.transition_pair_source_band <= 0:
            raise ValueError("transition_pair_source_band must be finite and positive")
        if config.transition_pair_probability > 0 and (
            not config.transition_pair_targets or any(
                len(pair) != 2 or any(
                    not math.isfinite(speed) or not config.tar_speed_min <= speed <= config.tar_speed_max
                    for speed in pair
                ) or pair[0] == pair[1]
                for pair in config.transition_pair_targets
            )
        ):
            raise ValueError("transition_pair_targets must contain distinct speeds inside the command range")
        if not 0 <= config.independent_facing_fraction <= 1:
            raise ValueError("independent_facing_fraction must be in [0, 1]")
        if config.facing_offset_max is not None:
            if not (0 <= config.facing_offset_max < math.pi / 2
                    and math.isfinite(config.facing_yaw_rate) and config.facing_yaw_rate > 0
                    and 0 <= config.turn_angle_max < math.pi / 2
                    and not config.full_heading_for_turn):
                raise ValueError("Relative facing requires finite positive rate and local turn/offset bounds < pi/2")
        self._goal_facing = torch.zeros_like(self._tar_dir_theta)
        self._speed_anchors = (
            torch.tensor(config.speed_anchor_targets, device=self._tar_speed.device)
            if config.speed_anchor_probability > 0 else None
        )
        self._acceleration_anchors = (
            torch.tensor(config.acceleration_anchor_targets, device=self._tar_speed.device)
            if config.acceleration_anchor_probability > 0 else None
        )
        self._transition_pairs = (
            torch.tensor(config.transition_pair_targets, device=self._tar_speed.device)
            if config.transition_pair_probability > 0 else None
        )
        self._goal_speed = torch.ones_like(self._tar_speed)
        self._goal_heading = torch.zeros_like(self._tar_dir_theta)
        self._home_heading = torch.zeros_like(self._tar_dir_theta)   # direction of the groups that do not turn (0 = world x axis)
        self._acceleration = torch.ones_like(self._tar_speed) * config.acceleration_min
        self._mode = torch.zeros_like(self._heading_change_steps)
        self._independent_facing = torch.zeros_like(self._heading_change_steps, dtype=torch.bool)
        self._transition_steps_left = torch.zeros_like(self._heading_change_steps)
        self._speed_transition = torch.zeros_like(self._tar_speed, dtype=torch.bool)
        self._settling = torch.zeros_like(self._speed_transition)
        self._settle_steps = torch.zeros_like(self._heading_change_steps)
        window = max(1, round(1.0 / env.dt))
        self._speed_history = torch.ones(len(self._tar_speed), window, device=self._tar_speed.device)
        self._history_index = 0

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return
        root = self.env.simulator.get_root_state().root_pos[env_ids]
        self._prev_root_pos[env_ids] = root
        self._curr_root_pos[env_ids] = root
        r = torch.rand(len(env_ids), device=env_ids.device)
        self._mode[env_ids] = torch.where(r < self.config.fixed_fraction, 0,
            torch.where(r >= 1-self.config.turn_fraction, 2, 1))
        self._tar_speed[env_ids] = 1.
        self._tar_dir_theta[env_ids] = 0.
        self._tar_dir[env_ids] = torch.tensor([1., 0.], device=env_ids.device)
        if getattr(self.config, "reset_heading_from_spawn", False):   # absent in old pickled configs
            yaw = rotations.calc_heading(self.env.simulator.get_root_state().root_rot[env_ids], w_last=True)
            self._home_heading[env_ids] = yaw
            self._tar_dir_theta[env_ids] = yaw
            self._tar_dir[env_ids] = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
            n = self._n_heading_prints = getattr(self, "_n_heading_prints", 0) + 1
            if n <= 3:
                print(f"[start_heading] reset of {len(env_ids)} envs: command = body heading; {float((yaw.abs() > math.pi / 2).float().mean()):.2f} of them face away from world +x")
        self._tar_face_dir[env_ids] = self._tar_dir[env_ids]
        self._transition_steps_left[env_ids] = 0
        self._speed_transition[env_ids] = False
        self._settling[env_ids] = False
        self._settle_steps[env_ids] = 0
        self._resample_task(env_ids)
        fixed = env_ids[self._mode[env_ids] == 0]
        self._tar_speed[fixed] = self._goal_speed[fixed]
        if self.config.reset_speed_from_spawn:
            moving = env_ids[self._mode[env_ids] != 0]
            spawn = self.env.simulator.get_root_state().root_vel[moving, :2].norm(dim=-1)
            self._tar_speed[moving] = spawn.clamp(0., self.config.tar_speed_max)
        hold = getattr(self.env, "_stand_start_steps", None)      # EnvConfig.stand_start_prob: envs that start in quiet standing
        if hold is not None:
            ids = env_ids[hold[env_ids] > 0]
            self._mode[ids] = self._mode[ids].clamp(min=1)        # the fixed-speed group cannot start at rest: ramped command instead
            self._goal_speed[ids] = 0.
            self._tar_speed[ids] = 0.
            self._goal_heading[ids] = self._tar_dir_theta[ids]
            self._heading_change_steps[ids] = self.env.progress_buf[ids] + hold[ids]   # "stand" until then, afterwards the usual resampling
        self._speed_history[env_ids] = self._tar_speed[env_ids, None]

    def _resample_task(self, env_ids):
        if len(env_ids) == 0:
            return
        c = self.config
        n, device = len(env_ids), env_ids.device
        speed = torch.rand(n, device=device) * (c.tar_speed_max-c.tar_speed_min) + c.tar_speed_min
        if self._speed_anchors is not None:
            anchored = self._speed_anchors[torch.randint(len(self._speed_anchors), (n,), device=device)]
            speed = torch.where(torch.rand(n, device=device) < c.speed_anchor_probability, anchored, speed)
        speed = torch.where(torch.rand(n, device=device) < c.stop_probability, 0., speed)
        if self._transition_pairs is not None:
            pair = self._transition_pairs[
                torch.randint(len(self._transition_pairs), (n,), device=device)]
            paired = (self._tar_speed[env_ids] - pair[:, 0]).abs() <= c.transition_pair_source_band
            paired &= (speed > 0) & (torch.rand(n, device=device) < c.transition_pair_probability)
            speed = torch.where(paired, pair[:, 1], speed)
        fixed = self._mode[env_ids] == 0
        # The fixed group retains its original command for the whole episode.
        initial = self.env.progress_buf[env_ids] == 0
        fixed_speed = torch.tensor([.8, 1., 1.2], device=device)[torch.randint(3, (n,), device=device)]
        speed = torch.where(fixed, torch.where(initial, fixed_speed, self._goal_speed[env_ids]), speed)
        if c.full_heading_for_turn:
            heading = (2 * torch.rand(n, device=device) - 1) * math.pi
        else:
            heading = self._tar_dir_theta[env_ids] + (2*torch.rand(n, device=device)-1)*c.turn_angle_max
        self._goal_heading[env_ids] = torch.where(self._mode[env_ids] == 2, heading, self._home_heading[env_ids])
        self._goal_speed[env_ids] = speed
        self._acceleration[env_ids] = c.acceleration_min + torch.rand(n, device=device)*(c.acceleration_max-c.acceleration_min)
        if self._acceleration_anchors is not None:
            anchored = self._acceleration_anchors[
                torch.randint(len(self._acceleration_anchors), (n,), device=device)]
            self._acceleration[env_ids] = torch.where(
                torch.rand(n, device=device) < c.acceleration_anchor_probability,
                anchored, self._acceleration[env_ids])
        self._heading_change_steps[env_ids] = self.env.progress_buf[env_ids] + torch.randint(
            c.heading_change_steps_min, c.heading_change_steps_max, (n,), device=device)
        independent = (self._mode[env_ids] == 2) & (
            torch.rand(n, device=device) < c.independent_facing_fraction
        )
        self._independent_facing[env_ids] = independent
        face_angle = (2 * torch.rand(n, device=device) - 1) * math.pi
        if c.facing_offset_max is not None:
            offset = face_angle / math.pi * c.facing_offset_max
            self._goal_facing[env_ids] = self._goal_heading[env_ids] + torch.where(
                independent, offset, torch.zeros_like(offset))
            # Resampling changes goals only, never the emitted facing command.
            return
        facing = torch.stack((face_angle.cos(), face_angle.sin()), dim=-1)
        self._tar_face_dir[env_ids] = torch.where(
            independent[:, None], facing, self._tar_dir[env_ids]
        )

    def step(self):
        # Preserve position history even on command changes.
        self._prev_root_pos[:] = self._curr_root_pos
        self._curr_root_pos[:] = self.env.simulator.get_root_state().root_pos
        ids = (self.env.progress_buf >= self._heading_change_steps).nonzero(as_tuple=False).flatten()
        self._resample_task(ids)
        dv = self._acceleration * self.env.dt
        ramping = (self._goal_speed-self._tar_speed).abs() > 1e-6
        self._tar_speed += (self._goal_speed-self._tar_speed).clamp(-dv, dv)
        hold = round(self.config.transition_hold_seconds / self.env.dt)
        holding = self._transition_steps_left > 0
        self._speed_transition[:] = ramping | holding
        self._transition_steps_left[:] = torch.where(
            ramping, hold, (self._transition_steps_left-1).clamp(min=0))
        if self.config.transition_settle_band > 0:
            speed = ((self._curr_root_pos-self._prev_root_pos)[:, :2] / self.env.dt * self._tar_dir).sum(-1)
            fresh = self.env.progress_buf <= 1   # prev_root_pos was just reset: no speed yet
            self._speed_history[:, self._history_index] = torch.where(fresh, self._tar_speed, speed)
            self._history_index = (self._history_index + 1) % self._speed_history.shape[1]
            unsettled = (self._speed_history.mean(1) - self._tar_speed).abs() > self.config.transition_settle_band
            self._settling[:] = ramping | holding | (self._settling & unsettled)
            settle_max = getattr(self.config, "transition_settle_max_seconds", None)
            if settle_max is not None:
                # Steps spent settling after the hold; ramp / hold restart the count.
                self._settle_steps[:] = torch.where(ramping | holding, 0, self._settle_steps + self._settling.long())
                self._settling &= self._settle_steps <= round(settle_max / self.env.dt)
            self._speed_transition |= self._settling
        angle_error = (self._goal_heading-self._tar_dir_theta+math.pi) % (2*math.pi)-math.pi
        max_turn = self.config.yaw_rate * self.env.dt
        if self.config.facing_offset_max is not None:
            face_angle = torch.atan2(self._tar_face_dir[:, 1], self._tar_face_dir[:, 0])
            # Use the same angular branch as travel. A common interpolation
            # fraction preserves the relative-angle bound even while turning.
            current_offset = (face_angle-self._tar_dir_theta+math.pi) % (2*math.pi)-math.pi
            goal_offset = self._goal_facing-self._goal_heading
            face_error = angle_error + goal_offset - current_offset
            fraction = torch.minimum(
                (max_turn / angle_error.abs().clamp_min(1e-8)).clamp(max=1),
                (self.config.facing_yaw_rate*self.env.dt / face_error.abs().clamp_min(1e-8)).clamp(max=1))
            self._tar_dir_theta += fraction * angle_error
            face_angle += fraction * face_error
            self._tar_face_dir[:, 0] = face_angle.cos()
            self._tar_face_dir[:, 1] = face_angle.sin()
        else:
            self._tar_dir_theta += angle_error.clamp(-max_turn, max_turn)
        self._tar_dir[:, 0] = self._tar_dir_theta.cos()
        self._tar_dir[:, 1] = self._tar_dir_theta.sin()
        coupled = ~self._independent_facing
        if self.config.facing_offset_max is None:
            self._tar_face_dir[coupled] = self._tar_dir[coupled]

    def populate_context(self, ctx):
        super().populate_context(ctx)
        ctx.steering.speed_transition = self._speed_transition
        horizon = self.config.preview_seconds
        if horizon == 0:
            ctx.steering.tar_speed_preview = self._tar_speed
            ctx.steering.tar_dir_preview = self._tar_dir
            ctx.steering.tar_face_dir_preview = self._tar_face_dir
            return
        speed_horizon = torch.full_like(self._tar_speed, horizon)
        if self.config.acceleration_preview_seconds is not None:
            speed_horizon = torch.where(
                self._goal_speed > self._tar_speed,
                self.config.acceleration_preview_seconds, speed_horizon)
        if self.config.nonstop_deceleration_preview_seconds is not None:
            speed_horizon = torch.where(
                (self._goal_speed > 0) & (self._goal_speed < self._tar_speed),
                self.config.nonstop_deceleration_preview_seconds, speed_horizon)
        max_delta = self._acceleration * speed_horizon
        speed_preview = self._tar_speed + (
            self._goal_speed - self._tar_speed).clamp(-max_delta, max_delta)
        undershoot = getattr(self.config, "nonstop_deceleration_preview_undershoot_mps", 0.0)
        if undershoot:
            min_goal = getattr(self.config, "nonstop_deceleration_preview_undershoot_min_goal_mps", 0.0)
            walking_brake = ((self._goal_speed > 0) & (self._goal_speed >= min_goal)
                             & (self._goal_speed < self._tar_speed))
            speed_preview = torch.where(walking_brake, (speed_preview - undershoot).clamp_min(0), speed_preview)
        ctx.steering.tar_speed_preview = speed_preview
        error = (self._goal_heading - self._tar_dir_theta + math.pi) % (2 * math.pi) - math.pi
        theta = self._tar_dir_theta + error.clamp(-self.config.yaw_rate * horizon,
                                                 self.config.yaw_rate * horizon)
        direction = torch.stack((theta.cos(), theta.sin()), dim=-1)
        ctx.steering.tar_dir_preview = direction
        ctx.steering.tar_face_dir_preview = torch.where(
            self._independent_facing[:, None], self._tar_face_dir, direction)
