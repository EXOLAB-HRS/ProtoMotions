"""Two-stage reward-weight curriculum inside one run (v42 candidate, 2026-12-08; off unless EnvConfig.reward_curriculum).

Why: the rb1 scratch runs (r1 / r2, 300M) learned to stand still. Besides the cadence term (fixed separately by
CadenceSteeringConfig.cadence_missing_grace_s), the human lower-limb prior terms read 0.97-0.99 for a standing
policy, so from scratch they pay a large, nearly free reward for not walking. Stage 1 trains with those terms at
weight 0 (command tracking, AMP, stability and upper-body terms only); stage 2 restores their configured weights.

Stage 1 -> 2, checked at the end of each epoch (BaseEnv.on_epoch_end):
  mode "epoch":     at switch_epoch.
  mode "criterion": after min_epoch, when the training envs walk for `patience` consecutive epochs:
                    speed ratio sum(v_along) / sum(v_cmd) > speed_ratio_min and stepping fraction > stepping_min over
                    steady walking env-steps (CadenceSteering.pop_walk_stats); fallback switch at max_epoch.
After the switch the stage-2 weights ramp linearly over ramp_epochs (0 = at once).

The configured reward weights are never changed (review fix 2026-12-08): resolved_configs records the stage-2 TARGET
weights and the curriculum, and a resumed run rebuilds the same targets from it. The stage is applied as a per-term
multiplier (weight_scale()) that BaseEnv passes to combine_rewards. Every stage-2 term must have a target weight > 0;
a 0 there (e.g. a config saved by the first version of this module, which zeroed weights in place) raises.

Terms listed in protected_terms must not be staged (project rule 2026-11-09: arm and head terms stay on in every
stage); a staged protected term, a staged term that does not exist, or a protected term with weight <= 0 raises.
The stage and switch epoch are saved in the env checkpoint (BaseEnv.get_state_dict) so a resumed run keeps its stage.
Weights are reward metadata (MdpComponent _METADATA_KEYS), so changing them needs no recompilation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

ARM_HEAD_TERMS = ("vic_upper_prior", "head_roll_stability", "head_angular_stability")


@dataclass
class RewardCurriculumConfig:
    stage2_terms: Tuple[str, ...] = ()
    mode: str = "criterion"                       # "criterion" or "epoch"
    switch_epoch: Optional[int] = None            # mode "epoch": switch here
    min_epoch: int = 0                            # mode "criterion": not before this epoch
    max_epoch: Optional[int] = None               # mode "criterion": fallback switch here (None = never)
    fail_at_max_epoch: bool = False               # v5.0: no forced switch; stage 1 at max_epoch stops the run (RuntimeError)
    speed_ratio_min: float = 0.7
    stepping_min: float = 0.8
    patience: int = 3
    min_samples: int = 1000                       # steady walking env-steps needed in an epoch to judge it
    ramp_epochs: int = 0
    protected_terms: Tuple[str, ...] = ARM_HEAD_TERMS


class RewardCurriculum:
    def __init__(self, config: RewardCurriculumConfig, reward_components: Dict[str, object]):
        if config.mode not in ("criterion", "epoch"):
            raise ValueError(f"reward_curriculum.mode must be 'criterion' or 'epoch', not {config.mode!r}")
        if config.mode == "epoch" and config.switch_epoch is None:
            raise ValueError("reward_curriculum mode 'epoch' needs switch_epoch")
        if not config.stage2_terms:
            raise ValueError("reward_curriculum.stage2_terms is empty")
        missing = [t for t in config.stage2_terms if t not in reward_components]
        if missing:
            raise ValueError(f"reward_curriculum: stage-2 terms not in reward_components: {missing}")
        staged_protected = [t for t in config.stage2_terms if t in config.protected_terms]
        if staged_protected:
            raise ValueError(f"reward_curriculum: arm / head terms must stay on in every stage, not staged: {staged_protected}")
        for t in config.protected_terms:
            if t in reward_components and not float(self._params(reward_components[t]).get("weight", 0.0)) > 0:
                raise ValueError(f"reward_curriculum: protected term {t} has weight <= 0")
        self.config = config
        self.targets = {t: float(self._params(reward_components[t]).get("weight", 0.0)) for t in config.stage2_terms}
        zero = [t for t, w in self.targets.items() if not w > 0]
        if zero:
            raise ValueError(f"reward_curriculum: stage-2 target weights must be > 0 in the config, got 0 for {zero}")
        self.stage = 1
        self.switch_epoch: Optional[int] = None
        self.streak = 0
        self.last_epoch = 0
        self.last_stats: Dict[str, float] = {}
        self._apply(0)

    def weight_scale(self) -> Dict[str, float]:
        """Per-term multiplier of the configured weight for the current stage / ramp (BaseEnv -> combine_rewards)."""
        return self._scales

    @staticmethod
    def _params(component):
        return component.static_params if hasattr(component, "static_params") else component

    def _scale(self, epoch: int) -> float:
        if self.stage == 1:
            return 0.0
        ramp = self.config.ramp_epochs
        return 1.0 if ramp <= 0 else min(1.0, max(0.0, (epoch - self.switch_epoch + 1) / ramp))

    def _apply(self, epoch: int):
        s = self._scale(epoch)
        self._scales = {t: s for t in self.targets}

    def _switch(self, epoch: int, why: str):
        self.stage, self.switch_epoch = 2, epoch
        print(f"[reward_curriculum] stage 1 -> 2 at epoch {epoch} ({why}); terms {list(self.targets)} "
              f"-> {self.targets} over {self.config.ramp_epochs} epochs", flush=True)

    def on_epoch_end(self, epoch: int, walk_stats: Optional[torch.Tensor]):
        """epoch: number of finished epochs (agent.current_epoch after the update). walk_stats: summed
        [count, sum speed, sum commanded speed, sum valid, sum stepping] over the epoch, or None."""
        c = self.config
        self.last_epoch = epoch
        if walk_stats is not None:
            n, v, vc, valid, stepping = (float(x) for x in walk_stats.tolist())
            self.last_stats = dict(samples=n, speed_ratio=v / vc if vc > 0 else 0.0,
                                   valid=valid / n if n > 0 else 0.0, stepping=stepping / n if n > 0 else 0.0)
        if self.stage == 1:
            if c.mode == "epoch":
                if epoch >= c.switch_epoch:
                    self._switch(epoch, f"fixed epoch {c.switch_epoch}")
            else:
                st = self.last_stats
                ok = (walk_stats is not None and st.get("samples", 0) >= c.min_samples
                      and st["speed_ratio"] > c.speed_ratio_min and st["stepping"] > c.stepping_min)
                self.streak = self.streak + 1 if ok else 0
                if epoch >= c.min_epoch and self.streak >= c.patience:
                    self._switch(epoch, f"walking criterion held {self.streak} epochs: {self._fmt()}")
                elif c.max_epoch is not None and epoch >= c.max_epoch and getattr(c, "fail_at_max_epoch", False):
                    print(f"[reward_curriculum] FAILED epoch {epoch}: walking criterion not met ({self._fmt()})", flush=True)
                    raise RuntimeError(f"reward_curriculum: walking criterion not met by epoch {c.max_epoch}; run failed")
                elif c.max_epoch is not None and epoch >= c.max_epoch:
                    self._switch(epoch, f"fallback max_epoch {c.max_epoch}, criterion not met: {self._fmt()}")
        self._apply(epoch)
        print(f"[reward_curriculum] epoch {epoch} stage {self.stage} scale {self._scale(epoch):.3f} {self._fmt()} "
              f"streak {self.streak}", flush=True)

    def _fmt(self):
        st = self.last_stats
        if not st:
            return "no walking stats"
        return (f"speed_ratio {st['speed_ratio']:.3f} stepping {st['stepping']:.3f} valid {st['valid']:.3f} "
                f"samples {int(st['samples'])}")

    def log_values(self) -> Dict[str, float]:
        out = {"reward_curriculum/stage": float(self.stage)}
        out.update({f"reward_curriculum/{k}": float(v) for k, v in self.last_stats.items()})
        return out

    def state_dict(self):
        return dict(stage=self.stage, switch_epoch=self.switch_epoch, streak=self.streak, last_epoch=self.last_epoch,
                    targets=dict(self.targets))

    def load_state_dict(self, state):
        if state.get("targets") and state["targets"] != self.targets:
            print(f"[reward_curriculum] WARNING checkpoint stage-2 targets {state['targets']} != config {self.targets}; "
                  "using the config (the config weights are the targets)", flush=True)
        self.stage = int(state.get("stage", 1))
        self.switch_epoch = state.get("switch_epoch")
        self.streak = int(state.get("streak", 0))
        self.last_epoch = int(state.get("last_epoch", 0))
        self._apply(self.last_epoch)
        print(f"[reward_curriculum] restored stage {self.stage} (switch epoch {self.switch_epoch}, "
              f"epoch {self.last_epoch}, scale {self._scale(self.last_epoch):.3f})", flush=True)
