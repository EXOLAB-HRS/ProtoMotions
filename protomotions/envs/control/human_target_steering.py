"""Human target rewards for a fixed-PD walking teacher on human_model_v5.0 (candidate, 2026-12-09, no version name).

Targets: human-controller output/261209/e10_human_targets_v50/data/human_targets_v50_r2.npz (keys_json holds units and signs).
Gait percent starts at the landing of that foot: vertical ground force over 40 N (same rule as the targets), released under
20 N, and only after 0.1 s without load. Body heights are not used.

Gate of every gait-dependent score (gate()), walking command (tar_speed >= cadence_min_speed):
  phase of the leg valid               its kernel score
  not valid, start-up window           1 (window = 1.5 commanded strides + 0.5 s after a reset or a stop -> walk command;
                                       a new command while walking does not reopen it)
  not valid later                      0
  no alternating landing for 1.5 s     0
  everything above                     x speed match m = 1 - |v - v*| / v*  (1-s means, clamped to 0..1; standing 0)
  command below cadence_min_speed      1 (trunk: upright posture instead)
Earlier human priors returned 1 for an invalid phase, so standing under a walking command kept the full score.

Kernel: K = 1 / (1 + z^2 / 2), z = error / tolerance; 1 SD 0.67, 2 SD 0.33, 6 SD 0.05, so far errors keep a gradient.
Angles, moments and trunk: 2/3 K(shape) + 1/3 K(offset), with z^2 averaged over the joints first, so one joint far off is not
hidden by the others. offset = mean of the last whole stride, shape = value - that mean, each with its own tolerance.
Tolerances are multiplied by the e10 validity factor of the commanded speed and by 1 + 2 |rho* - 1| for an unnatural commanded
cadence (engineering choice: the targets hold for natural cadence). Below LOW_SPEED_FLOOR (0.4-0.5 m/s, where e10 switches the
targets off) the 0.6 m/s targets are used with LOW_SPEED_TOL x tolerance (engineering choice, review_r1 item 2; the target file
is unchanged).
"""
from dataclasses import dataclass
import csv
import logging
import math

import numpy as np
import torch
from torch import Tensor

from protomotions.envs.control.cadence_gait_prior import CadenceGaitPercentSteering, CadenceGaitPercentSteeringConfig

log = logging.getLogger(__name__)
SIDES = ("L", "R")
RING = 96                                                       # control steps kept for the arm timing (3.2 s)
SPEED_BINS = (0.3, 0.5, 0.8, 1.0, 1.2, 1.4, 1.61)
RHO_BINS = (0.9, 0.97, 1.03, 1.1, 1.2, 1.3)          # log only: commanded step-rate ratio
AMP_V, AMP_RHO, AMP_YAW = (0., .4, .65, .9, 1.1, 1.3, 1.5), (.875, 1., 1.125, 1.275), (.125, .5)
N_ANG, N_MOM, N_TRK = 7, 4, 4
LOW_SPEED_FLOOR, LOW_SPEED_TOL = 0.6, 1.5
# offsets scored in the angle term: hip, knee, ankle, pelvis tilt. Not adduction (step width decides it: the model's hips are
# narrower than people's) and not pelvis obliquity / rotation (0 by symmetry).
ANGLE_OFFSETS = (0, 1, 2, 4)
# stride means scored by the posture term (indices into the signal vector): hip flexion, pelvis tilt, trunk lean against the
# pelvis, thorax lean against vertical
POSTURE_ANGLES, POSTURE_TRUNK = (0, 4), (0, 3)


def kernel(z: Tensor) -> Tensor:
    return 1.0 / (1.0 + 0.5 * z ** 2)


def split_score(z_shape: Tensor, z_offset: Tensor, mix: float = 0.0, span: float = 8.0) -> Tensor:
    """2/3 shape + 1/3 offset; z^2 averaged over the last dimension before the kernel.
    mix > 0 (2026-12-21 e02 F5, option split_score_linear_mix; 0 = the original expression): each part becomes
    (1 - mix) K + mix clamp(1 - r / span, 0, 1) with r = sqrt(mean z^2), so the score keeps a slope far from the target."""
    k = lambda z: 1.0 / (1.0 + 0.5 * (z ** 2).mean(-1))
    if mix <= 0:
        return (2 * k(z_shape) + k(z_offset)) / 3
    kl = lambda z: (1 - mix) * k(z) + mix * (1 - (z ** 2).mean(-1).sqrt() / span).clamp(0, 1)
    return (2 * kl(z_shape) + kl(z_offset)) / 3


def elbow_score(mean_deg: Tensor, free, sd: float, mix: float = 0.0, span: float = 22.0) -> Tensor:
    """1 inside the free band of the stride-mean elbow flexion, K(distance / sd) outside; all 1 when the band is empty (off).
    mix > 0 adds a linear part (1 - distance / span, clamped) that keeps a slope far from the band."""
    if not free:
        return torch.ones_like(mean_deg)
    lo, hi = free
    d = torch.relu(lo - mean_deg) + torch.relu(mean_deg - hi)
    k = kernel(d / sd)
    return k if mix <= 0 else (1 - mix) * k + mix * (1 - d / span).clamp(0, 1)


def posture_score(z: Tensor, mix: float = 0.5, span: float = 4.0) -> Tensor:
    """Per-signal score of a stride mean, z = (mean - human mean) / human between-person SD:
    (1 - mix) K(z) + mix clamp(1 - |z| / span, 0, 1). Not averaged over signals here."""
    return (1 - mix) * kernel(z) + mix * (1 - z.abs() / span).clamp(0, 1)


def value_reward(value: Tensor) -> Tensor:
    return value


def column_obs(value: Tensor) -> Tensor:
    return value


def euler_zyx_deg(q: Tensor) -> Tensor:
    """xyzw quaternion -> (tilt forward +, list left side up +, yaw left +) in deg; rotation order yaw, tilt, list."""
    x, y, z, w = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    tilt = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return torch.rad2deg(torch.stack([tilt, roll, yaw], -1))


def wrap_deg(a: Tensor) -> Tensor:
    return torch.remainder(a + 180.0, 360.0) - 180.0


def amp_weight_table(path: str):
    """(straight [7, 4], turn [7]) weights; e11 scripts/amp_weight_lookup.py is the reference."""
    rows = list(csv.DictReader(open(path)))
    s = torch.tensor([float(r["amp_w"]) for r in rows if r["yaw"] == "straight"]).view(6, 4)
    t = torch.tensor([float(r["amp_w"]) for r in rows if r["yaw"] != "straight"])
    return torch.cat([torch.ones(1, 4), s]), torch.cat([torch.ones(1), t])


def amp_weight(v: Tensor, rho: Tensor, yaw_rate: Tensor, straight: Tensor, turn: Tensor) -> Tensor:
    V, R = torch.tensor(AMP_V, device=v.device), torch.tensor(AMP_RHO, device=v.device)
    v, rho = v.clamp(V[0], V[-1]), rho.clamp(R[0], R[-1])
    i = (torch.bucketize(v, V, right=True) - 1).clamp(0, len(V) - 2)
    j = (torch.bucketize(rho, R, right=True) - 1).clamp(0, len(R) - 2)
    a, b = (v - V[i]) / (V[i + 1] - V[i]), (rho - R[j]) / (R[j + 1] - R[j])
    s = (1 - a) * ((1 - b) * straight[i, j] + b * straight[i, j + 1]) + a * ((1 - b) * straight[i + 1, j] + b * straight[i + 1, j + 1])
    c = ((yaw_rate.abs() - AMP_YAW[0]) / (AMP_YAW[1] - AMP_YAW[0])).clamp(0, 1)
    return (1 - c) * s + c * ((1 - a) * turn[i] + a * turn[i + 1])


@dataclass
class HumanTargetSteeringConfig(CadenceGaitPercentSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_steering.HumanTargetSteering"
    targets_file: str = ""
    targets_sha256: str = ""
    amp_weight_file: str = ""
    # Joint moment of the moment term; "solver" = simulator.human_solver_torques (the only source this class supports).
    v4_moment_source: str = "solver"
    body_mass: float = 63.314
    landing_force_n: float = 40.0
    release_force_n: float = 20.0
    min_unloaded_s: float = 0.1
    no_step_grace_s: float = 1.5            # above the slowest commanded step period 1 / (0.8 f0(0.3 m/s)) = 1.21 s
    startup_strides: float = 1.5
    startup_extra_s: float = 0.5
    max_stride_s: float = 3.0               # slowest commanded stride is 2.4 s
    max_pct: float = 1.3
    ratio_tolerance_gain: float = 2.0
    human_f0: tuple = (0.838, 0.838)        # people's cadence steps/s = a v + b (e10 r2, SD 0.089): logged only
    # Fine-tune option (v50 ft, 2026-12-10; default = the v5.0 scratch r1 reward):
    # cadence_linear_mix m > 0: cadence score = (1 - m) exp(-z^2) + m clamp(1 - |f - f*| / f*, 0, 1), z = (f - f*) / (0.15 f*).
    #   Why: s3101 steps at 2.1 /s at every speed; at <= 1.0 m/s z = 2-6, exp(-z^2) < 0.02 with no gradient, so a larger weight alone
    #   cannot pull it back. Same form as speed_tracking (0.5 linear + 0.5 Gaussian).
    cadence_linear_mix: float = 0.0
    # Elbow option (v50 elbow, 2026-12-11; default () = term off, score 1): elbow_free = (lo, hi) deg of elbow flexion
    # (-Elbow_y), no penalty inside; outside, score = K(distance / elbow_sd). Scored on the mean over the last stride of each arm
    # (the arm opposite to the landing leg, as the amplitude). Why: the arm term reads only the shoulder (amplitude, timing);
    # scratch r1 s3101 walks with straight elbows (cycle mean 0-2 deg, at the extension limit), people 32 +- 6 deg.
    elbow_free: tuple = ()
    elbow_sd: float = 6.0
    # elbow_linear_mix m > 0 (r2, 2026-12-11): score = (1 - m) K(d / sd) + m clamp(1 - d / elbow_span, 0, 1). Why: in elbow r1
    #   (job 9745) the elbow stayed at 2-4 deg for 550 epochs; 20 deg from the band K changes by 0.014 per degree (x weight 0.15),
    #   too flat to climb. Same remedy and form as speed_tracking and cadence_linear_mix. elbow_span = lower band edge (22 deg):
    #   a straight elbow gets 0 from the linear part.
    elbow_linear_mix: float = 0.0
    elbow_span: float = 22.0
    # Posture option (v51 posture, 2026-12-16; the score ht_posture is always computed, a recipe turns it on by adding a reward
    # component): mean over four stride means (hip flexion, pelvis tilt, trunk lean against the pelvis, thorax lean against
    # vertical) of posture_score(z), z = (stride mean - target offset) / offset tolerance (the angle ones with the speed
    # validity factor, as in human_angles). Why: the offsets are 1/3 of human_angles (0.5) and trunk_posture (0.3) with z^2
    # averaged over 4 signals, so one signal 1.5 SD off costs 0.02 of 5.3. v5.0 run 9749 walked with pelvis tilt 0.2 deg
    # (target 8.8), v5.1 s3202 with the thorax 9.3 deg forward (target 3.4, SD 3.9). Each signal is scored on its own here.
    posture_linear_mix: float = 0.5
    posture_span: float = 4.0
    # F5 (2026-12-21 e02 gv2t_all): linear part for the kernel-only split scores human_angles / human_moments / trunk_posture
    # (split_score mix / span). 0 = unchanged. Why: in the gv2t runs human_angles sits flat at ~0.41 (kernel saturated, no slope).
    split_score_linear_mix: float = 0.0
    split_score_span: float = 8.0


class HumanTargetSteering(CadenceGaitPercentSteering):
    def __init__(self, config, env):
        super().__init__(config, env)
        if config.v4_moment_source != "solver":
            raise ValueError("HumanTargetSteering needs v4_moment_source='solver'")
        n, dev = len(self._tar_speed), self._tar_speed.device
        raw = open(config.targets_file, "rb").read()
        import hashlib
        if hashlib.sha256(raw).hexdigest() != config.targets_sha256:
            raise RuntimeError(f"human targets {config.targets_file}: SHA differs from the recipe's")
        d = np.load(config.targets_file)
        T = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev)
        self._T = {k: T(k) for k in ("speed", "angle_offset", "angle_shape", "angle_tol_offset", "angle_tol_shape", "moment_offset",
                                     "moment_shape", "moment_tol_offset", "moment_tol_shape", "grf_mean", "grf_tol", "grf_weight",
                                     "cop_mean", "cop_tol", "cop_weight", "factor_angle", "factor_kinetic", "knee_landing_free",
                                     "knee_landing_sd", "scalar_mean", "scalar_tol", "arm_amplitude", "arm_amplitude_free", "arm_lag",
                                     "trunk_shape", "trunk_tol_shape", "trunk_offset", "trunk_tol_offset")}
        names, bodies = list(env.robot_config.kinematic_info.dof_names), list(env.robot_config.kinematic_info.body_names)
        self._leg_dof = torch.tensor([[names.index(str(x)) for x in d[f"angle_hinge_{s}"][:4]] for s in SIDES], device=dev)
        self._ang_sign = torch.stack([T(f"angle_sign_{s}") for s in SIDES])                                   # [2, 7]
        tr = torch.stack([T(f"trunk_sign_{s}") for s in SIDES])
        self._trk_sign = torch.cat([tr, torch.ones(2, 1, device=dev)], 1)                                     # + lean_world
        self._trk_dof = torch.tensor([[names.index(f"{b}_{a}") for b in d["trunk_hinges"]] for a in "yxz"], device=dev)
        self._sh_dof = torch.tensor([names.index(f"{s}_Shoulder_y") for s in SIDES], device=dev)
        self._el_dof = torch.tensor([names.index(f"{s}_Elbow_y") for s in SIDES], device=dev)
        self._talus = torch.tensor([bodies.index(f"{s}_Talus") for s in SIDES], device=dev)
        if config.amp_weight_file:
            self._amp_tab = tuple(t.to(dev) for t in amp_weight_table(config.amp_weight_file))
        else:
            self._amp_tab = None
        z = lambda *s, v=0.0: torch.full((n, *s), v, device=dev)
        S = N_ANG + N_MOM + N_TRK
        self._cmd_history = torch.ones_like(self._speed_history)
        self._walk_start, self._unloaded = z(), z(2)
        self._cyc_sum, self._cyc_n, self._cyc_mean, self._sig = z(2, S), z(2), z(2, S), z(2, S)
        self._stance_n, self._stance_pct = z(2), z(2)
        self._frc = z(2, 5)                                        # GRF fwd, medial, up (BW); CoP fwd, medial (m)
        self._knee_land, self._arm_amp, self._arm_lag = z(2), z(2), z(2)
        self._elbow_mean = z(2)                                    # deg flexion, last stride, [landing leg] = opposite arm
        self._flat_xy, self._flat_ok, self._flat_done = z(2, 2), torch.zeros(n, 2, dtype=torch.bool, device=dev), torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._width = z()
        self._ring, self._ring_i = z(RING, 6), 0
        self._prev_theta, self._yaw_rate = z(), z()
        self._scores = {}
        self._log_n = len(SPEED_BINS) - 1
        self._since_command = torch.zeros_like(self._strikes)      # counted step intervals since the last command change
        self._rho_bins = None                                      # 2026-12-31: count, commanded ratio, measured ratio (cadence_ratio_fixed None only)
        self._bins = torch.zeros(self._log_n, 5, device=dev)       # count, v, v*, cadence, no-step
        self._acc = torch.zeros(19, device=dev, dtype=torch.float64)
        self._log_cache = {}
        self._sim_ready = False

    # ---- simulator signals ------------------------------------------------------------------------------------------------
    def _setup_sim(self):
        """Ask the simulator for the solver torque and foot force logs (isaaclab simulator._physics_step)."""
        sim = self.env.simulator
        if not getattr(sim, "_contact_sensor_map", None):
            raise RuntimeError("HumanTargetSteering needs the foot contact sensors (robot_config.contact_bodies)")
        sim.log_solver_torque = True
        sim.log_foot_force = True
        self._sim_ready = True

    def _signals(self):
        """dof_pos, root_rot, body_pos, solver torque, foot force (world N), foot normal-force CoP - ankle centre (world xy m).
        The last three are None before the first logged physics step."""
        if not self._sim_ready:
            self._setup_sim()
        sim = self.env.simulator
        st = sim.get_robot_state()
        return (st.dof_pos, st.rigid_body_rot[:, 0], st.rigid_body_pos, getattr(sim, "human_solver_torques", None),
                getattr(sim, "foot_force_w", None), getattr(sim, "foot_cop_rel_w", None))

    # ---- per control step ---------------------------------------------------------------------------------------------------
    def reset(self, env_ids):
        super().reset(env_ids)
        if len(env_ids) == 0:
            return
        self._cmd_history[env_ids] = self._tar_speed[env_ids, None]
        for b in (self._walk_start, self._unloaded, self._cyc_sum, self._cyc_n, self._cyc_mean, self._stance_n, self._stance_pct,
                  self._knee_land, self._arm_amp, self._arm_lag, self._elbow_mean, self._width, self._ring, self._yaw_rate, self._frc, self._sig):
            b[env_ids] = 0.0
        self._flat_ok[env_ids] = False
        self._flat_done[env_ids] = False
        self._since_command[env_ids] = 0
        self._prev_theta[env_ids] = self._tar_dir_theta[env_ids]

    def step(self):
        was = self._was_walking.clone()
        super().step()                                             # command ramp, then update_gait()
        now = self.env.progress_buf.float()
        started = self._was_walking & ~was
        self._walk_start[:] = torch.where(started, now, self._walk_start)
        self._flat_ok &= ~started[:, None]
        if self.config.cadence_ratio_fixed is None:                # 2026-12-31 review: the time stood still is no step interval; count from the first step after a stop, and hold the cadence score back until then
            self._last_side[started], self._strikes[started], self._intervals[started] = -1, 0, 1.0
            self._since_command[:] = torch.where(self._window_start == now, torch.zeros_like(self._since_command), self._since_command)
        self._cmd_history[:, (self._history_index - 1) % self._cmd_history.shape[1]] = self._tar_speed
        d = torch.remainder(self._tar_dir_theta - self._prev_theta + math.pi, 2 * math.pi) - math.pi
        self._yaw_rate[:] = d / self.env.dt
        self._prev_theta[:] = self._tar_dir_theta
        self._accumulate_log()

    def update_gait(self):
        c, dt = self.config, self.env.dt
        now = self.env.progress_buf.float()
        q, root, body, tau, force, cop = self._signals()
        n = len(now)
        fz = force[..., 2] if force is not None else torch.zeros(n, 2, device=now.device)
        down = torch.where(self._stance, fz > c.release_force_n, fz > c.landing_force_n)
        landed = down & ~self._stance & (self._unloaded * dt >= c.min_unloaded_s - 1e-6)
        self._unloaded[:] = torch.where(down, torch.zeros_like(self._unloaded), self._unloaded + 1)
        self._stance[:] = down
        self._contact[:] = down

        # alternating landings -> cadence (CadenceSteering.update_gait with the force rule)
        for side in (0, 1):
            strike = landed[:, side] & (self._last_side != side)
            counted = strike & (self._last_side >= 0)
            shifted = torch.cat((self._intervals[:, 1:], (now - self._last_strike)[:, None]), -1)
            self._intervals[:] = torch.where(counted[:, None], shifted, self._intervals)
            self._strikes += counted.long()
            self._since_command += counted.long()
            self._last_strike[:] = torch.where(strike, now, self._last_strike)
            self._last_side[:] = torch.where(strike, side, self._last_side)
        period = torch.maximum(self._intervals.mean(-1), now - self._last_strike).clamp_min(1.0)
        self._measured[:] = 1.0 / (period * dt)

        # gait clock (CadencePhaseSteering.update_gait)
        active = self.clock_active()
        self._synced &= active
        start = ~self._synced & active & landed.any(-1)
        rate = torch.pi * self.target_ratio() * (c.cadence_f0_slope * self._tar_speed + c.cadence_f0_intercept)
        run = torch.remainder(self._phase + rate * dt, 2 * torch.pi)
        self._phase[:] = torch.where(start, torch.where(landed[:, 0], 0.0, torch.pi), torch.where(self._synced & active, run, self._phase))
        self._synced |= start

        # signals of this step, per leg
        deg = torch.rad2deg(q)
        head = torch.rad2deg(torch.atan2(self._tar_dir[:, 1], self._tar_dir[:, 0]))
        pel = euler_zyx_deg(root)
        pel = torch.stack([pel[:, 0], pel[:, 1], wrap_deg(pel[:, 2] - head)], -1)
        trunk = deg[:, self._trk_dof].sum(-1)                                                                 # lean, bend, turn
        trunk = torch.cat([trunk, (pel[:, 0] + trunk[:, 0])[:, None]], -1)
        ang = torch.cat([deg[:, self._leg_dof], pel[:, None].expand(-1, 2, -1)], -1) * self._ang_sign
        mom = tau[:, self._leg_dof] * self._ang_sign[:, :4] / c.body_mass if tau is not None else torch.zeros(n, 2, 4, device=now.device)
        self._sig[:] = torch.cat([ang, mom, trunk[:, None] * self._trk_sign], -1)
        fwd, left = self._tar_dir, torch.stack([-self._tar_dir[:, 1], self._tar_dir[:, 0]], -1)
        med = torch.tensor([-1.0, 1.0], device=now.device)                                                    # toward the other foot
        if force is not None:
            w = c.body_mass * 9.81
            self._frc[..., 0] = (force[..., :2] * fwd[:, None]).sum(-1) / w
            self._frc[..., 1] = (force[..., :2] * left[:, None]).sum(-1) * med / w
            self._frc[..., 2] = force[..., 2] / w
            self._frc[..., 3] = (cop * fwd[:, None]).sum(-1)
            self._frc[..., 4] = (cop * left[:, None]).sum(-1) * med

        # stride events at a landing: cycle means, stance %, landing knee, arm amplitude and timing
        stride = now[:, None] - self._leg_onset
        whole = landed & (self._leg_strides >= 1)
        self._cyc_mean[:] = torch.where(whole[..., None], self._cyc_sum / self._cyc_n.clamp_min(1)[..., None], self._cyc_mean)
        self._stance_pct[:] = torch.where(whole, 100 * self._stance_n / stride.clamp_min(1), self._stance_pct)
        self._knee_land[:] = torch.where(landed, ang[..., 1], self._knee_land)
        self._ring[:, self._ring_i] = torch.cat([-deg[:, self._sh_dof], ang[..., 0], -deg[:, self._el_dof]], -1)   # shoulder, hip, elbow flexion
        self._arm_events(whole & (stride <= RING), stride)
        self._ring_i = (self._ring_i + 1) % RING
        keep = (~landed).float()
        self._cyc_sum[:] = self._cyc_sum * keep[..., None] + self._sig
        self._cyc_n[:] = self._cyc_n * keep + 1
        self._stance_n[:] = self._stance_n * keep + down.float()
        self._leg_stride = torch.where(landed, stride, self._leg_stride)
        self._leg_strides += landed.long()
        self._leg_onset = torch.where(landed, now[:, None].expand(-1, 2), self._leg_onset)
        self._prev_stance[:] = down

        # step width: ankle centres at foot flat (first step at >= 15 % of the stride), left minus right across the walking direction
        self._flat_done &= ~landed
        pct = (now[:, None] - self._leg_onset) / self._leg_stride.clamp_min(1.0)
        flat = down & (self._leg_strides >= 2) & (pct >= 0.15) & (pct < 0.45) & ~self._flat_done
        self._flat_xy[:] = torch.where(flat[..., None], body[:, self._talus, :2], self._flat_xy)
        self._flat_ok |= flat
        self._flat_done |= flat
        width = ((self._flat_xy[:, 0] - self._flat_xy[:, 1]) * left).sum(-1)
        self._width[:] = torch.where(flat.any(-1) & self._flat_ok.all(-1), width, self._width)

    def _arm_events(self, whole, stride):
        """At the landing of leg l: range and first-harmonic timing of the OPPOSITE shoulder against that hip, last stride."""
        age = torch.remainder(self._ring_i - torch.arange(RING, device=stride.device), RING).float()          # 0 = now
        for leg in (0, 1):
            T = stride[:, leg].clamp(2, RING)
            m = age[None] < T[:, None]
            arm, hip = self._ring[:, :, 1 - leg], self._ring[:, :, 2 + leg]
            amp = arm.masked_fill(~m, -1e6).amax(1) - arm.masked_fill(~m, 1e6).amin(1)
            ph = 2 * torch.pi * age[None] / T[:, None]                                                        # grows into the past
            cs, sn = torch.cos(ph) * m, torch.sin(ph) * m
            # x(t) = cos(w (t - d)) seen over age a = now - t: the age-phase of a later (lagging) signal is smaller
            angle = lambda x: torch.atan2((x * sn).sum(1), (x * cs).sum(1))
            lag = torch.remainder((angle(hip) - angle(arm)) / (2 * torch.pi) * 100 + 50, 100) - 50
            ok = whole[:, leg]
            self._arm_amp[:, leg] = torch.where(ok, amp, self._arm_amp[:, leg])
            self._arm_lag[:, leg] = torch.where(ok, lag, self._arm_lag[:, leg])
            elbow = (self._ring[:, :, 5 - leg] * m).sum(1) / m.sum(1).clamp_min(1)
            self._elbow_mean[:, leg] = torch.where(ok, elbow, self._elbow_mean[:, leg])

    # ---- scores -------------------------------------------------------------------------------------------------------------
    def speed_means(self):
        return self._speed_history.mean(1), self._cmd_history.mean(1)

    def gate(self, value: Tensor, valid: Tensor, off_command: Tensor = None) -> Tensor:
        """[N, 2] leg scores (or [N] with [N] valid) -> [N] gated reward; see the module text."""
        start = self._startup if value.dim() == 1 else self._startup[:, None]
        r = torch.where(valid, value, start.float().expand_as(value))
        r = r if r.dim() == 1 else r.mean(-1)
        r = r * self._match * (~self._no_steps).float()
        return torch.where(self._walk, r, torch.ones_like(r) if off_command is None else off_command)

    def compute_scores(self):
        c, T, dt = self.config, self._T, self.env.dt
        now = self.env.progress_buf.float()
        v, vc = self.speed_means()
        self._walk = walk = self._tar_speed >= c.cadence_min_speed
        err = (v - vc).abs()
        self._match = match = (1 - err / vc.clamp_min(c.cadence_min_speed)).clamp(0, 1)
        f_cmd = self.target_ratio() * (c.cadence_f0_slope * self._tar_speed + c.cadence_f0_intercept)
        since_walk = (now - self._walk_start) * dt
        self._startup = walk & (since_walk < c.startup_strides * 2 / f_cmd + c.startup_extra_s)
        last = torch.where(self._last_side >= 0, torch.maximum(self._last_strike, self._walk_start), self._walk_start)
        self._no_steps = walk & ((now - last) * dt >= c.no_step_grace_s)
        stride = self._leg_stride.clamp_min(1.0)
        pct = (now[:, None] - self._leg_onset) / stride
        self._pct = pct
        self._valid = valid = walk[:, None] & (self._leg_strides >= 2) & (pct <= c.max_pct) & (stride * dt <= c.max_stride_s)
        # forces and torques are means over the last control step; kinematics are read at its end (half a step later)
        pk = ((pct + 0.5 / stride).clamp(0, 1) * 100).round().long()
        pf = (pct.clamp(0, 1) * 100).round().long()
        sp = self._tar_speed.clamp(max(float(T["speed"][0]), LOW_SPEED_FLOOR), float(T["speed"][-1]))
        i = (torch.bucketize(sp, T["speed"], right=True) - 1).clamp(0, len(T["speed"]) - 2)
        a = (sp - T["speed"][i]) / (T["speed"][i + 1] - T["speed"][i])
        near = torch.where(a < 0.5, i, i + 1)

        def at(table, p=None):                                     # linear in speed, nearest percent; [N, 2, k] or [N, k]
            if p is None:
                return torch.lerp(table[i], table[i + 1], a[:, None])
            return torch.lerp(table[i[:, None], p], table[i[:, None] + 1, p], a[:, None, None])

        wide = 1 + c.ratio_tolerance_gain * (self.target_ratio() - 1).abs()
        fa, fk = T["factor_angle"][near], T["factor_kinetic"][near]
        low = self._tar_speed < LOW_SPEED_FLOOR - 0.05                 # nearest table speed would be 0.4 / 0.5 (factor 0 there)
        fa, fk = torch.where(low, LOW_SPEED_TOL, fa), torch.where(low, LOW_SPEED_TOL, fk)
        on_a, on_k = (fa > 0)[:, None], (fk > 0)[:, None]
        ka, kk = (fa.clamp_min(1) * wide)[:, None, None], (fk.clamp_min(1) * wide)[:, None, None]
        ang, mom, trk = self._sig.split((N_ANG, N_MOM, N_TRK), -1)
        ma, mm, mt = self._cyc_mean.split((N_ANG, N_MOM, N_TRK), -1)
        off = list(ANGLE_OFFSETS)
        za_off = (ma - at(T["angle_offset"])[:, None]) / (T["angle_tol_offset"] * ka)
        zt_off = (mt - T["trunk_offset"]) / T["trunk_tol_offset"]
        smix, sspan = c.split_score_linear_mix, c.split_score_span
        angles = split_score((ang - ma - at(T["angle_shape"], pk)) / (T["angle_tol_shape"][pk] * ka), za_off[..., off], smix, sspan)
        angles = torch.where(on_a, angles, 1.0)
        moments = split_score((mom - mm - at(T["moment_shape"], pf)) / (T["moment_tol_shape"][pf] * kk),
                              (mm - at(T["moment_offset"])[:, None]) / (T["moment_tol_offset"] * kk), smix, sspan)
        moments = torch.where(on_k, moments, 1.0)
        w = torch.cat([T["grf_weight"][pf][..., None].expand(-1, -1, 3), T["cop_weight"][pf][..., None].expand(-1, -1, 2)], -1)
        tgt = torch.cat([at(T["grf_mean"], pf), at(T["cop_mean"], pf)], -1)
        tol = torch.cat([T["grf_tol"][pf], T["cop_tol"][pf]], -1) * kk
        k5 = kernel((self._frc - tgt) / tol)
        # a foot that should carry load (CoP scored) but does not has no CoP: that part scores 0
        k5 = torch.cat([k5[..., :3], k5[..., 3:] * (self._frc[..., 2:3] > 0.05)], -1)
        ground = torch.where(on_k & (w.sum(-1) > 0), (w * k5).sum(-1) / w.sum(-1).clamp_min(1e-6), 1.0)
        lo, hi = T["knee_landing_free"]
        knee = kernel((torch.relu(lo - self._knee_land) + torch.relu(self._knee_land - hi)) / T["knee_landing_sd"])
        width = kernel((self._width - at(T["scalar_mean"])[:, 0]) / T["scalar_tol"][0])
        lo, hi = T["arm_amplitude_free"]
        arm = 0.5 * kernel((torch.relu(lo - self._arm_amp) + torch.relu(self._arm_amp - hi)) / T["arm_amplitude"][1]) \
            + 0.5 * kernel((self._arm_lag - T["arm_lag"][0]) / T["arm_lag"][1])
        elbow = elbow_score(self._elbow_mean, c.elbow_free, c.elbow_sd, c.elbow_linear_mix, c.elbow_span)
        trunk = split_score((trk - mt - T["trunk_shape"][pk]) / (T["trunk_tol_shape"][pk] * wide[:, None, None]), zt_off, smix, sspan)
        pa = posture_score(za_off[..., list(POSTURE_ANGLES)], c.posture_linear_mix, c.posture_span)
        pt = posture_score(zt_off[..., list(POSTURE_TRUNK)], c.posture_linear_mix, c.posture_span)
        posture = torch.cat([torch.where(on_a[..., None], pa, 1.0), pt], -1).mean(-1)                         # [N, 2]
        upright = kernel((trk[:, 0] - T["trunk_offset"]) / T["trunk_tol_offset"])[:, 1:].mean(-1)             # bend, turn, lean_world
        f_ratio = (self._measured - f_cmd) / (0.15 * f_cmd)
        self._scores = dict(
            speed_tracking=0.5 * match + 0.5 * torch.exp(-(err / 0.1) ** 2),
            cadence=self.gate(self._cadence_score(f_ratio, f_cmd), self._strikes >= max(2, c.cadence_intervals)),
            arm=self.gate(arm, valid), elbow=self.gate(elbow, valid), trunk=self.gate(trunk, valid, upright),
            posture=self.gate(posture, valid),
            angles=self.gate(angles, valid), knee_landing=self.gate(knee, valid), moments=self.gate(moments, valid),
            ground=self.gate(ground, valid), step_width=self.gate(width, self._flat_ok.all(-1) & valid.any(-1)))
        return self._scores

    def _cadence_score(self, f_ratio: Tensor, f_cmd: Tensor) -> Tensor:
        m = self.config.cadence_linear_mix
        g = torch.exp(-f_ratio ** 2)
        if m <= 0:
            return g
        return (1 - m) * g + m * (1 - (self._measured - f_cmd).abs() / f_cmd.clamp_min(1e-6)).clamp(0, 1)

    def populate_context(self, ctx):
        super().populate_context(ctx)
        s = self.compute_scores()
        # the parents' start-up and "missing" rules (body heights, 1 when invalid) are not used by the v5.0 rewards
        ctx.steering.gait_pct, ctx.steering.gait_pct_valid = self._pct, self._valid
        for k, v in s.items():
            setattr(ctx.steering, f"ht_{k}", v)
        left = torch.where(ctx.steering.phase_stance_left, self._stance[:, 0], self._stance[:, 1])
        other = torch.where(ctx.steering.phase_stance_left, self._stance[:, 1], self._stance[:, 0])
        clock = ((left & ~other).float() - (other & ~left).float()) * ctx.steering.phase_single_support.float()
        ctx.steering.ht_clock = clock * self._match * (~self._no_steps).float()
        # critic-only input: stride-held values that the rewards read but the body state does not show
        ctx.steering.ht_critic = torch.cat([self._match[:, None], self._no_steps[:, None].float(), self._startup[:, None].float(),
                                            self._valid.float(), self._pct.clamp(0, 2), self._stance.float(), self._width[:, None] * 10,
                                            self._knee_land / 10, self._arm_amp / 20, self._arm_lag / 10,
                                            self._cyc_mean[..., :N_ANG].flatten(1) / 10, self._cyc_mean[..., N_ANG:N_ANG + N_MOM].flatten(1) * 5,
                                            self._cyc_mean[..., N_ANG + N_MOM:].flatten(1) / 10], -1).clamp(-10, 10)
        w = (amp_weight(self._tar_speed, self.target_ratio(), self._yaw_rate, *self._amp_tab) if self._amp_tab is not None
             else torch.ones_like(self._tar_speed))
        ctx.steering.amp_region = torch.stack([w, (~self._no_steps).float()], -1)
        # 2026-12-22 (amp_parameters.advantage_mask_key): 1 under a walking command, 0 when the commanded speed is below cadence_min_speed
        ctx.steering.amp_walk_mask = (self._tar_speed >= self.config.cadence_min_speed).float()[:, None]

    # ---- logs ---------------------------------------------------------------------------------------------------------------
    def _accumulate_log(self):
        """Steady walking env-steps (as the curriculum statistics): speed and cadence per commanded speed bin, time without steps,
        step width, left - right differences, landing knee, arms, and muscle torque at its strength cap."""
        now = self.env.progress_buf.float()
        walk = self._tar_speed >= self.config.cadence_min_speed
        last = torch.where(self._last_side >= 0, torch.maximum(self._last_strike, self._walk_start), self._walk_start)
        none = walk & ((now - last) * self.env.dt >= self.config.no_step_grace_s)
        self._acc[:2] += torch.stack([walk.sum(), none.sum()]).double()
        steady = walk & ~self._speed_transition & (now * self.env.dt >= self.walk_stats_warmup_s)
        v, _ = self.speed_means()
        edges = torch.tensor(SPEED_BINS, device=now.device)
        b = (torch.bucketize(self._tar_speed, edges, right=True) - 1).clamp(0, self._log_n - 1)
        row = torch.stack([torch.ones_like(v), v, self._tar_speed, self._measured, none.float()], -1) * steady[:, None]
        self._bins.index_add_(0, b, row)
        if self.config.cadence_ratio_fixed is None:                # 2026-12-31: step rate against the natural law, per commanded ratio, from 0.5 m/s on
            r, law = self.target_ratio(), self.config.cadence_f0_slope * self._tar_speed + self.config.cadence_f0_intercept
            k = torch.bucketize(r, torch.tensor(RHO_BINS, device=r.device), right=True)
            use = (steady & ~none & (self._tar_speed >= 0.5) & (self._strikes >= self.config.cadence_intervals) & (self._since_command > self.config.cadence_intervals))[:, None]      # every counted interval lies after the last command change
            if self._rho_bins is None:
                self._rho_bins = torch.zeros(len(RHO_BINS) + 1, 3, device=r.device)
            self._rho_bins.index_add_(0, k, torch.stack([torch.ones_like(r), r, self._measured / law], -1) * use)
        ok = (steady & self._flat_ok.all(-1) & (self._leg_strides >= 2).all(-1) & ~none).double()
        d = (self._cyc_mean[:, 0] - self._cyc_mean[:, 1]).abs()
        cols = torch.stack([self._width, (self._stance_pct[:, 0] - self._stance_pct[:, 1]).abs(), d[:, 0], d[:, 1], d[:, 2], d[:, 9],
                            self._knee_land.mean(-1), self._arm_amp.mean(-1), self._arm_lag.mean(-1), self._stance_pct.mean(-1)], -1).double()
        self._acc[2] += ok.sum()
        self._acc[3:13] += (cols * ok[:, None]).sum(0)
        self._acc[14] += (self._elbow_mean.mean(-1).double() * ok).sum()
        pm = self._cyc_mean.mean(1)[:, [POSTURE_ANGLES[0], POSTURE_ANGLES[1], N_ANG + N_MOM + POSTURE_TRUNK[0], N_ANG + N_MOM + POSTURE_TRUNK[1]]]
        self._acc[15:19] += (pm.double() * ok[:, None]).sum(0)
        sim = self.env.simulator
        act, lo, hi = (getattr(sim, k, None) for k in ("human_active_torques", "human_negative_caps", "human_positive_caps"))
        if act is not None and lo is not None and torch.is_tensor(lo):
            d = self._leg_dof.flatten()
            hit = (act[:, d] >= 0.98 * hi[:, d]) | (act[:, d] <= -0.98 * lo[:, d].abs())
            self._acc[13] += hit.double().mean(-1).sum()
        self._steps_seen = getattr(self, "_steps_seen", 0) + len(now)

    def epoch_log(self, epoch: int):
        """One printed line group and tensorboard values per epoch (BaseEnv.on_epoch_end)."""
        a, b = self._acc.tolist(), self._bins.tolist()
        sat = a[13] / max(1, getattr(self, "_steps_seen", 0))
        self._acc.zero_(); self._bins.zero_(); self._steps_seen = 0
        n = max(a[2], 1.0)
        names = ("step_width_m", "asym_stance_pct", "asym_hip_deg", "asym_knee_deg", "asym_ankle_deg", "asym_ankle_moment",
                 "knee_landing_deg", "arm_amplitude_deg", "arm_lag_pct", "stance_pct")
        out = {"no_step_fraction": a[1] / a[0] if a[0] else float("nan"), "leg_torque_at_cap": sat}
        out.update({k: (x / n if a[2] else float("nan")) for k, x in zip(names, a[3:13])})
        out["elbow_flexion_deg"] = a[14] / n if a[2] else float("nan")
        pn = ("hip_flexion_mean_deg", "pelvis_tilt_deg", "trunk_lean_deg", "lean_world_deg")
        out.update({k: (x / n if a[2] else float("nan")) for k, x in zip(pn, a[15:19])})
        txt = []
        for (lo, hi), (c, v, vc, f, no) in zip(zip(SPEED_BINS[:-1], SPEED_BINS[1:]), b):
            if c < 1:
                continue
            key = f"{lo:.1f}_{min(hi, 1.6):.1f}"
            out[f"speed_cmd_{key}"], out[f"speed_act_{key}"] = vc / c, v / c
            fa, fb = self.config.human_f0
            fc = self.config.cadence_f0_slope * vc / c + self.config.cadence_f0_intercept
            txt.append(f"{vc / c:.2f}->{v / c:.2f} (n {int(c)}, steps/s {f / c:.2f}, law {fc:.2f}, people {fa * vc / c + fb:.2f}, no-step {no / c:.2f})")
        sph = getattr(self.env.simulator, "foot_sphere_load", None)
        if sph is not None:
            s = sph.tolist()
            tot = sum(s.values()) if isinstance(s, dict) else sum(s)
            lab = self.env.simulator.foot_sphere_names
            if tot > 0:
                share = {k: x / tot for k, x in zip(lab, s)}
                out["sphere_medial"] = sum(x for k, x in share.items() if k.endswith("_med"))
                out["sphere_heel"] = sum(x for k, x in share.items() if "_heel_" in k)
                out["sphere_other"] = sum(x for k, x in share.items() if k.endswith("_other"))
                print(f"[v50_sphere] epoch {epoch} " + " ".join(f"{k} {x:.3f}" for k, x in share.items()), flush=True)
            sph.zero_()
        print(f"[v50_speed] epoch {epoch} commanded->actual m/s: " + ("; ".join(txt) or "no steady walking samples"), flush=True)
        print(f"[v50_gait] epoch {epoch} " + " ".join(f"{k} {out[k]:.3f}" for k in ("no_step_fraction", "leg_torque_at_cap", *names, "elbow_flexion_deg")), flush=True)
        print(f"[v50_posture] epoch {epoch} " + " ".join(f"{k} {out[k]:.2f}" for k in pn), flush=True)
        if self._rho_bins is not None:
            q = [(c, x / c, y / c) for c, x, y in self._rho_bins.tolist() if c >= 1]
            self._rho_bins.zero_()
            n_ = sum(c for c, _, _ in q)
            if n_ > 0:
                mx, my = sum(c * x for c, x, _ in q) / n_, sum(c * y for c, _, y in q) / n_
                vx = sum(c * (x - mx) ** 2 for c, x, _ in q)
                slope = sum(c * (x - mx) * (y - my) for c, x, y in q) / vx if vx > 0 else float("nan")
                out["rho_slope"] = slope                               # 0 = the step rate ignores the command, 1 = follows it fully
                print(f"[v50_rho] epoch {epoch} commanded->measured step-rate ratio: " + "; ".join(f"{x:.2f}->{y:.2f} (n {int(c)})" for c, x, y in q) + f" | slope {slope:.2f}", flush=True)
        # tensorboard: every key is always present (NaN is dropped to the previous value, 0 at the start)
        dev = self._tar_speed.device
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/{k}"] = torch.tensor(v, device=dev)

    def log_values(self):
        return dict(self._log_cache)
