"""Focus terms on existing per-stride human targets (candidate, 2026-12-21, no version name; human-plant-v2
output/261221/e02_teacher_v54_gv2_targets, recipes gv2t_focus_r1 / gv2t_focus_noshift_r1). New file: nothing else is changed.

Why: in the gv2t runs (jobs 10432 / 10433, ~640 epochs) head pitch range stays ~26 deg (people ~5), thorax tilt range 10-12 deg
(people ~3), knee loading peak ~-2 deg (people 13-19) and knee at landing ~-3 deg (people ~4-7). Each of these features sits inside a
term of weight w with F features, so one SD of z moves the reward by w / F x 0.5 / span on the linear part (sagittal: 2.2 / 10 x
0.5 / 16 ~ 0.007), too weak against the rest. A focus term scores a SUBSET of the features again, with its own weight and a
steeper linear part, from the SAME z the parent term computed (no new feature code, same targets, same tolerance widening):

  s_f = (1 - m) K(z_f) + m clamp(1 - |z_f| / span_focus, 0, 1)      (upper_score, m 0.5, span_focus 8)
  leg score = mean over the subset,  focus = gate(leg scores, valid & parent features present)   (HumanTargetSteering.gate)

  knee_landing_focus  knee_loading_peak, knee_at_landing     z of ht_sagittal (self._sg_z), gate valid & _sg_ok
  head_focus          head_pitch_rom, head_roll_rom          z of ht_upper    (self._u_z,  ln ranges), gate valid & _u_ok
  thorax_focus        thorax_tilt_rom, thorax_lean_mean      z of ht_upper,                       gate valid & _u_ok
Off a walking command the gate gives 1 (no off_command): standing posture is already scored by ht_upper's standing score.
Scores are published as ht_knee_landing_focus / ht_head_focus / ht_thorax_focus; a recipe turns one on by adding a reward component.

Opt-in extra terms (2026-12-22, config focus_extra_terms, default () = the three terms above only, unchanged):
  upper2_focus        thorax_pelvis_rotation_rom, shoulder_abduction_mean   z of ht_upper, gate valid & _u_ok
                      (thorax-pelvis transverse rotation range and stride-mean shoulder abduction; same scoring)
"""
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from protomotions.envs.control.human_target_sagittal import (SAG_FEATS, HumanTargetWsGroupUpperFrontalSagittalVicSteering,
                                                             HumanTargetWsGroupUpperFrontalSagittalVicSteeringConfig)
from protomotions.envs.control.human_target_sym import HumanTargetSymSteering, HumanTargetSymSteeringConfig
from protomotions.envs.control.human_target_upper import FEATS as UPPER_FEATS
from protomotions.envs.control.human_target_upper import upper_score

# term -> (parent z source, features); the column of each feature in the parent's z is looked up by name
FOCUS = {"knee_landing_focus": ("sagittal", ("knee_loading_peak", "knee_at_landing")),
         "head_focus": ("upper", ("head_pitch_rom", "head_roll_rom")),
         "thorax_focus": ("upper", ("thorax_tilt_rom", "thorax_lean_mean"))}
FOCUS_EXTRA = {"upper2_focus": ("upper", ("thorax_pelvis_rotation_rom", "shoulder_abduction_mean"))}   # opt-in (12-22)
_NAMES = {"sagittal": SAG_FEATS, "upper": UPPER_FEATS}
FOCUS_IDX = {k: tuple(_NAMES[src].index(f) for f in feats) for k, (src, feats) in FOCUS.items()}
FOCUS_EXTRA_IDX = {k: tuple(_NAMES[src].index(f) for f in feats) for k, (src, feats) in FOCUS_EXTRA.items()}
_ALL_IDX = {**FOCUS_IDX, **FOCUS_EXTRA_IDX}
N_FOCUS_FEATS = sum(len(f) for _, f in FOCUS.values())


def focus_terms(extra=()):
    """FOCUS + the requested opt-in terms of FOCUS_EXTRA (in that order)."""
    bad = [k for k in extra if k not in FOCUS_EXTRA]
    if bad:
        raise ValueError(f"unknown focus_extra_terms {bad}; known {sorted(FOCUS_EXTRA)}")
    return {**FOCUS, **{k: FOCUS_EXTRA[k] for k in extra}}


def focus_leg_scores(z: Tensor, idx, mix: float = 0.5, span: float = 8.0) -> Tensor:
    """z [N, 2, F] of a parent term, idx = feature columns -> [N, 2] mean of upper_score over the subset."""
    return upper_score(z[..., list(idx)], mix, span).mean(-1)


@dataclass
class HumanTargetFocusSteeringConfig(HumanTargetSymSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_focus.HumanTargetFocusSteering"
    focus_linear_mix: float = 0.5
    focus_span: float = 8.0
    focus_extra_terms: tuple = ()          # opt-in FOCUS_EXTRA terms (e.g. ("upper2_focus",)); () = unchanged


class HumanTargetFocusSteering(HumanTargetSymSteering):
    """Mixin: needs HumanTargetUpperSteering and HumanTargetSagittalSteering later in the MRO (they set _u_z / _sg_z in
    compute_scores, _u_ok / _sg_ok in update_gait)."""

    def __init__(self, config, env):
        super().__init__(config, env)
        dev = self._tar_speed.device
        terms = self.focus_term_map()
        n_feats = sum(len(f) for _, f in terms.values())
        self._fc_acc = torch.zeros(1 + len(terms) + n_feats, device=dev, dtype=torch.float64)
        self._fc_last = None

    def focus_term_map(self):
        """{term: (parent, features)}: FOCUS + the config's opt-in focus_extra_terms (default none)."""
        return focus_terms(tuple(getattr(self.config, "focus_extra_terms", ()) or ()))

    def focus_scores(self):
        """{term: [N, 2] leg scores} from the parent terms' z of this step."""
        c = self.config
        z = {"sagittal": self._sg_z, "upper": self._u_z}
        return {k: focus_leg_scores(z[src], _ALL_IDX[k], c.focus_linear_mix, c.focus_span) for k, (src, _) in self.focus_term_map().items()}

    def compute_scores(self):
        s = super().compute_scores()
        ok = {"sagittal": self._sg_ok, "upper": self._u_ok}
        legs = self.focus_scores()
        for k, (src, _) in self.focus_term_map().items():
            s[k] = self.gate(legs[k], self._valid & ok[src])
        self._fc_last = {k: s[k] for k in self.focus_term_map()}
        return s

    def step(self):
        super().step()
        if self._fc_last is None or not hasattr(self, "_sg_z") or not hasattr(self, "_u_z"):
            return
        walk = self._tar_speed >= self.config.cadence_min_speed
        ok = (walk & self._sg_ok.all(-1) & self._u_ok.all(-1) & (self.env.progress_buf.float() * self.env.dt >= self.walk_stats_warmup_s)).double()
        self._fc_acc[0] += ok.sum()
        z = {"sagittal": self._sg_z, "upper": self._u_z}
        terms = self.focus_term_map()
        j = 1 + len(terms)
        for i, (k, (src, feats)) in enumerate(terms.items()):
            self._fc_acc[1 + i] += (self._fc_last[k].double() * ok).sum()
            for col in _ALL_IDX[k]:
                self._fc_acc[j] += (z[src][..., col].abs().mean(-1).double() * ok).sum()
                j += 1

    def epoch_log(self, epoch: int):
        super().epoch_log(epoch)
        a = self._fc_acc.tolist()
        self._fc_acc.zero_()
        n = a[0]
        if n < 1:
            print(f"[v50_focus] epoch {epoch} no steady walking samples", flush=True)
            return
        terms = self.focus_term_map()
        out, parts, j = {}, [], 1 + len(terms)
        for i, (k, (_, feats)) in enumerate(terms.items()):
            out[f"focus_{k}"] = a[1 + i] / n
            zs = []
            for f in feats:
                out[f"focus_absz_{f}"] = a[j] / n
                zs.append(f"{f} {a[j] / n:.2f}")
                j += 1
            parts.append(f"{k} {out[f'focus_{k}']:.3f} (|z| " + ", ".join(zs) + ")")
        dev = self._tar_speed.device
        for k, v in out.items():
            if math.isfinite(v):
                self._log_cache[f"v50/{k}"] = torch.tensor(v, device=dev)
        print(f"[v50_focus] epoch {epoch} (gated score of walking samples; |z| L/R mean) " + " | ".join(parts), flush=True)


# ---------------------------------------------------------------------------------------------------- combination (gv2t focus)


@dataclass
class HumanTargetWsGroupUpperFrontalSagittalFocusVicSteeringConfig(HumanTargetFocusSteeringConfig,
                                                                   HumanTargetWsGroupUpperFrontalSagittalVicSteeringConfig):
    _target_: str = "protomotions.envs.control.human_target_focus.HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering"


class HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering(HumanTargetFocusSteering, HumanTargetWsGroupUpperFrontalSagittalVicSteering):
    """gv2t steering (HumanTargetWsGroupUpperFrontalSagittalVicSteering) + the three focus scores."""
