# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Split stream agent (head and arm outputs, split_stream.py) + a separate force signal for all other outputs (candidate, 2026-12-28, no version name;
human-plant-v2 output/261228/e01_teacher_v54_gv2t_final). New file: AMP / PPO are not changed, SplitStreamAMP behaves as before.

Why: the leg outputs learn from one advantage over 37 terms. force_curve 4 -> 16 in that sum moved its score 0.739 -> 0.747 and effort_curve 0.692 -> 0.701 in 915
epochs, while the head and arm outputs reached their goals in the same run with their own critic and signal.

  T = task advantage x task_reward_w, P = AMP advantage as balanced and masked by AMP (share amp_parameters.discriminator_reward_w), A = clamp((T + P - m) / s, +-clamp_range) = the
  AMP agent's advantage (m, s = its running mean and SD)
  F = gain * S(T) * clamp((G - mean G) / S(G), +-clamp);   G = GAE of sum_k w_k raw_r[k] (force_stream.terms) with its own critic, mean over the environments at each step,
      S = half the 16-84 percentile width (AMP.robust_scale)
  A_R = clamp((k (T' + F) + mean T + P - m) / s, +-clamp_range),   T' = T - mean T,   k = S(T') / S(T' + F)
  A_R replaces A for the outputs R (everything but the head and arm outputs U). The task part keeps its size, so the AMP share of the signal stays what it was. gain 0 gives A.
  The head and arm outputs keep gain_U * z_U + main_mix * A with the unchanged A.
  Critic: as the head and arm critic (copy of the task critic, zero last layer, own optimizer, fixed value scale), saved as "force_critic"; for the first warmup_epochs only it learns.
The terms stay in the task reward with their weights. Logged force_stream/multiplier: by how much the force signal adds to a term's weight, in units of w_k / task_reward_w: a term with task
weight W acts like W + multiplier * w_k.

The size of F does not depend on the sum of the weights: F is divided by the spread S(G), and the sum only sets the unit of the critic's value. A third term makes S(G) larger, so
the two old terms keep their absolute share when gain grows by S(G with it) / S(G without it), not by the ratio of the weight sums. force_stream/multiplier shows it.

2026-12-29: a residual run that freezes all outputs R has nothing for F to move: the force part is skipped (no critic, no buffers, A unchanged), said in one printed line.

The parent's head and arm critic belongs to the parent's terms: it is loaded only when terms and outputs are the same ("key" in the checkpoint), otherwise that critic starts new too.
"""
from dataclasses import dataclass, field
from typing import Dict

import torch

from protomotions.agents.amp.split_stream import SplitStreamAMP, SplitStreamAMPAgentConfig
from protomotions.agents.ppo.utils import discount_values


@dataclass
class ForceStreamConfig:
    terms: Dict[str, float] = field(default_factory=dict)
    gain: float = 0.5
    clamp: float = 4.0
    warmup_epochs: int = 25
    value_range: float = 4.0


@dataclass
class ForceStreamAMPAgentConfig(SplitStreamAMPAgentConfig):
    _target_: str = "protomotions.agents.amp.force_stream.ForceStreamAMP"
    force_stream: ForceStreamConfig = field(default_factory=ForceStreamConfig)


class ForceStreamAMP(SplitStreamAMP):
    def _stream_keys(self):
        c, f = self.config.split_stream, self.config.force_stream
        return (dict(terms=dict(c.terms), outputs=sorted(c.action_idx), value_range=c.value_range), dict(terms=dict(f.terms), value_range=f.value_range))

    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        self._fs_saved = state_dict.get("force_critic")
        ku, kf = self._stream_keys()
        for name, key in (("_us_saved", ku), ("_fs_saved", kf)):
            saved = getattr(self, name)
            if saved is not None and saved.get("key") != key:
                print(f"[force_stream] {'head and arm' if name == '_us_saved' else 'force'} critic of the checkpoint has other terms or outputs: not used, a new one starts", flush=True)
                setattr(self, name, None)

    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        ku, kf = self._stream_keys()
        if "upper_critic" in state_dict:
            state_dict["upper_critic"]["key"] = ku
        if hasattr(self, "_fs_critic"):
            state_dict["force_critic"] = dict(model=self._fs_critic.state_dict(), optimizer=self._fs_opt.state_dict(), warm_epochs=self._fs_epochs, key=kf)
        return state_dict

    # ------------------------------------------------------------------ setup
    def _us_setup(self):
        super()._us_setup()
        c, n = self.config.force_stream, self.config.advantage_normalization
        if not (n.enabled and n.use_ema and n.shift_mean) or not self.config.amp_parameters.advantage_stream_balance:
            raise NotImplementedError("force_stream: running advantage normalisation with shifted mean and advantage_stream_balance only")
        missing = [k for k in c.terms if k not in self.env.config.reward_components]
        if missing or not c.terms:
            raise ValueError(f"force_stream: terms {c.terms}, unknown {missing}")
        self._fs_skip = not self._us_rest_learns
        if self._fs_skip:
            print("[force_stream] skipped: no output outside the head and arm signal can learn (residual weights 0)", flush=True)
            return
        self._fs_critic, self._fs_opt = self._stream_critic()
        self._fs_unit = c.value_range * (1.0 - self.gamma) / sum(abs(w) for w in c.terms.values())
        self._fs_epochs, saved = 0, getattr(self, "_fs_saved", None)
        if saved is not None:
            self._fs_critic.load_state_dict(saved["model"])
            self._fs_opt.load_state_dict(saved["optimizer"])
            self._fs_epochs = int(saved["warm_epochs"])
        print(f"[force_stream] the other outputs learn from the task / AMP advantage + {c.terms} (gain {c.gain:g}, warm-up {c.warmup_epochs} epochs, "
              f"critic {'loaded' if saved is not None else 'new'})", flush=True)

    def register_algorithm_experience_buffer_keys(self):
        super().register_algorithm_experience_buffer_keys()
        if self._fs_skip:
            return
        shape = getattr(self.experience_buffer, "value").shape[2:]
        for k in ("force_value", "next_force_value"):
            self.experience_buffer.register_key(k, shape=shape)
        for k in ("force_rewards", "force_returns"):
            self.experience_buffer.register_key(k)

    # ------------------------------------------------------------------ rollout
    def collect_rollout_step(self, obs_td, step):
        out = super().collect_rollout_step(obs_td, step)
        if self._fs_skip:
            return out
        with torch.no_grad():
            self.experience_buffer.update_data("force_value", step, self._stream_value(self._fs_critic, obs_td))
        return out

    @torch.no_grad()
    def record_rollout_step(self, next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step):
        super().record_rollout_step(next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step)
        if self._fs_skip:
            return
        r = sum(w * extras[f"raw_r/{k}"] for k, w in self.config.force_stream.terms.items()).float()
        self.experience_buffer.update_data("force_rewards", step, r)
        self.experience_buffer.update_data("next_force_value", step, self._stream_value(self._fs_critic, next_obs_td) * (1 - terminated.float()).unsqueeze(-1))

    # ------------------------------------------------------------------ advantages
    def balance_amp_advantage(self, task_part, disc_advantages, mask=None):
        self._fs_task = task_part                                                # T; AMP adds P to it afterwards
        return super().balance_amp_advantage(task_part, disc_advantages, mask)

    @torch.no_grad()
    def compute_advantages(self):
        out = super().compute_advantages()
        if self._fs_skip:
            return out
        b, un = self.experience_buffer, lambda v: v.squeeze(-1) / self._fs_unit
        v = un(b.force_value)
        g = discount_values(b.dones, v, b.force_rewards, un(b.next_force_value), self.gamma, self.tau)
        b.batch_update_data("force_returns", (g + v) * self._fs_unit)
        self._fs_parts = (self._fs_task, out["advantages"] - self._fs_task, g)      # T, P, G
        return out

    @torch.no_grad()
    def pre_process_dataset(self):
        n = self.config.advantage_normalization
        m, s = self.adv_mean_ema.clone(), self.adv_std_ema.clamp_min(n.min_std).clone()      # the values A is normalised with: super() updates them afterwards
        super().pre_process_dataset()                                            # A and the head and arm advantages, from the unchanged A
        if self._fs_skip:
            return
        c, b = self.config.force_stream, self.experience_buffer
        T, P, G = self._fs_parts
        G = G - G.mean(1, keepdim=True)                                          # [steps, envs]
        st, sg = self.robust_scale(T), self.robust_scale(G)
        on = self._fs_epochs >= c.warmup_epochs and bool(st > 1e-8) and bool(sg > 1e-8)
        A, k = b.advantages, 1.0
        if on:
            t = T - T.mean()
            both = t + c.gain * st * (G / sg).clamp(-c.clamp, c.clamp)
            k = self.robust_scale(t) / self.robust_scale(both).clamp_min(1e-8)
            new = ((k * both + T.mean() + P - m) / s).clamp(-n.clamp_range, n.clamp_range)
            corr = torch.corrcoef(torch.stack([A.flatten(), new.flatten()]))[0, 1].item()
            b.batch_update_data("advantages", new)
        ret = b.force_returns
        log = {"force_stream/on": float(on), "force_stream/reward_mean": b.force_rewards.mean().item(), "force_stream/advantage_scale": sg.item(), "force_stream/task_scale": st.item(),
               "force_stream/multiplier": (c.gain * st / sg.clamp_min(1e-8)).item() / self.config.task_reward_w, "force_stream/task_factor": float(k), "force_stream/corr_with_main": corr if on else 1.0,
               "force_stream/value_mean": b.force_value.mean().item(), "force_stream/return_mean": ret.mean().item(),
               "force_stream/critic_explained": (1 - (ret - b.force_value.squeeze(-1)).var() / ret.var().clamp_min(1e-9)).item()}
        self._fs_log = log
        if hasattr(self, "_adv_norm_log"):
            self._adv_norm_log.update(log)
        self._fs_epochs += 1

    # ------------------------------------------------------------------ optimisation
    def perform_optimization_step(self, batch_dict, batch_idx: int) -> Dict:
        log = super().perform_optimization_step(batch_dict, batch_idx)
        if self._fs_skip:
            return log
        log.update(self._stream_critic_step(batch_dict, self._fs_critic, self._fs_opt, "force"))
        return log
