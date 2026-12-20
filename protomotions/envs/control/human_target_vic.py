"""Variable impedance (vic_tc_v4 law) on the v5 human-target walking teacher (candidate, 2026-12-20, no version name).

The v5 teacher steering (HumanTargetSteering: gait events, human-target rewards, AMP weights) and the VIC steering (VicSteering:
20 extra policy outputs, per-env PD gains, feed-forward torque, alpha / beta schedule, impedance prior) share the base class
CadenceGaitPercentSteering, so one class can carry both:

    HumanTargetVicSteering(HumanTargetSteering, VicSteering)      MRO: HumanTarget -> Vic -> CadenceGaitPercent
    HumanTargetSymVicSteering(HumanTargetSymSteering, HumanTargetVicSteering)   (+ left-right symmetry, run A + B)

Every HumanTargetSteering signal and reward is computed by the unchanged HumanTargetSteering code (its update_gait sets the
force-based stance flags that VicSteering reads); VicSteering adds the extra outputs (extra_action_dim = 20), the gains and
the vic_* context fields. Two names exist in both parents and are merged here:
  _setup_sim  HumanTargetSteering: solver-torque / foot-force logs; VicSteering: per-env gain buffers, feed-forward buffers.
              Both run once, on the first call of either path (one shared _sim_ready flag).
  log_values  both dictionaries.
epoch_log adds one [vic] line per epoch (alpha, beta, k_p mean and spread over envs per joint, PhysX stiffness read back).

Law (VicSteeringConfig, vic_law = "v4"; human-controller 261216_hris_controller_context.md section 2.2): per leg joint
    ln k_tot = ln k_c(phi) + H(phi) s,   H = h(phi) + ln(v4_band_margin),   k_p = max(k_tot - k_pass(q), floor)
    tau_ff = LP(tau_res_scale tau_max b) (+ beta x the fixed-PD torque gap while the schedule runs),   s, b = tanh(actions 59..78)
With alpha = 0 the written gains are the teacher's PD table whatever s is, and b = 0 gives no feed-forward: the fixed-PD teacher.
"""
from dataclasses import dataclass

from protomotions.envs.control.human_target_steering import HumanTargetSteering, HumanTargetSteeringConfig
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering, HumanTargetSymSteeringConfig
from protomotions.envs.control.vic_steering import VicSteering, VicSteeringConfig


@dataclass
class HumanTargetVicSteeringConfig(HumanTargetSteeringConfig, VicSteeringConfig):
    # Shared field names take HumanTargetSteeringConfig's defaults (first base): v4_moment_source "solver", body_mass 63.314.
    _target_: str = "protomotions.envs.control.human_target_vic.HumanTargetVicSteering"


@dataclass
class HumanTargetSymVicSteeringConfig(HumanTargetSymSteeringConfig, HumanTargetVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_vic.HumanTargetSymVicSteering"


class HumanTargetVicSteering(HumanTargetSteering, VicSteering):
    def _setup_sim(self):
        HumanTargetSteering._setup_sim(self)
        VicSteering._setup_sim(self)

    def log_values(self):
        out = dict(HumanTargetSteering.log_values(self))
        out.update(VicSteering.log_values(self))
        return out

    def epoch_log(self, epoch: int):
        HumanTargetSteering.epoch_log(self, epoch)
        line = self.vic_gain_summary()
        if line:
            print(f"[vic_gain] epoch {epoch} {line}", flush=True)


class HumanTargetSymVicSteering(HumanTargetSymSteering, HumanTargetVicSteering):
    pass
