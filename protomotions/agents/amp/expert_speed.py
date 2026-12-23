# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Expert sampling restricted to walking (2026-12-23, amp_parameters.expert_min_speed): AMP reference samples only from the part of each clip
where the centred 0.5 s mean of the horizontal pelvis speed is at least a given value, so that the standing starts / ends of the clips stay out
of the discriminator."""
from typing import Tuple

import torch
from torch import Tensor

WINDOW_S = 0.5


def centred_mean_speed(motion_lib, window_s: float = WINDOW_S) -> Tensor:
    """[F] mean of |v_xy| (m/s) of body 0 (the pelvis) over the frames of the same clip within +- window_s / 2 (cut at the clip's ends)."""
    speed = motion_lib.gvs[:, 0, :2].double().norm(dim=-1)
    n = motion_lib.motion_num_frames
    clip = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
    first = motion_lib.length_starts[clip]
    half = (0.5 * window_s / motion_lib.motion_dt + 1e-3).long()[clip]
    i = torch.arange(len(speed), device=speed.device)
    if len(i) != len(clip) or ((i < first) | (i >= first + n[clip])).any():
        raise ValueError("expert_min_speed: the clips do not cover the motion library's frames in order")
    lo, hi = torch.maximum(i - half, first), torch.minimum(i + half + 1, first + n[clip])
    c = torch.cat([speed.new_zeros(1), speed.cumsum(0)])
    return ((c[hi] - c[lo]) / (hi - lo)).float()


class ExpertSpeedSampler:
    """(motion ids, motion times) with clip probability = motion weight (0 for a clip without a valid part) and time uniform over the clip's
    valid part = the frame intervals [i, i + 1] whose two frames both have centred_mean_speed >= min_speed."""

    def __init__(self, motion_lib, motion_manager, min_speed: float):
        self.motion_lib, self.motion_manager, self.min_speed = motion_lib, motion_manager, min_speed
        n, start = motion_lib.motion_num_frames, motion_lib.length_starts
        ok = centred_mean_speed(motion_lib) >= min_speed
        clip = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
        both = torch.zeros_like(ok)
        both[:-1] = ok[:-1] & ok[1:] & (clip[:-1] == clip[1:])
        self.interval = both.nonzero()[:, 0]                              # first frame (global index) of every valid interval, clip by clip
        self.count = torch.bincount(clip[self.interval], minlength=len(n))
        self.offset = self.count.cumsum(0) - self.count
        w = motion_manager.motion_weights.double()
        share = self.count.double() / (n - 1).clamp_min(1)
        kept = w * (self.count > 0)
        if not kept.sum() > 0:
            raise ValueError(f"amp_parameters.expert_min_speed {min_speed} m/s: no clip with weight > 0 is that fast")
        self.clips, self.clips_kept = int((w > 0).sum()), int((kept > 0).sum())
        self.time_share = float((w * share).sum() / w.sum())              # share of the samples drawn without the option that stay valid
        print(f"[amp_expert_speed] centred {WINDOW_S} s mean pelvis speed >= {min_speed} m/s: {self.clips_kept} of {self.clips} weighted clips, "
              f"{100 * self.time_share:.1f} % of the weighted clip time remain", flush=True)

    def sample(self, num: int) -> Tuple[Tensor, Tensor]:
        self.motion_manager._apply_motion_exclusions()                    # as sample_n_motion_ids; the current weights, not those at start
        ids = torch.multinomial(self.motion_manager.motion_weights * (self.count > 0), num_samples=num, replacement=True)
        x = torch.rand(num, device=ids.device) * self.count[ids]
        k = torch.minimum(x.long(), self.count[ids] - 1)
        frac = (x - k).clamp(1e-3, 1 - 1e-3)                              # float rounding must not reach the neighbouring interval
        frame = self.interval[self.offset[ids] + k] - self.motion_lib.length_starts[ids]
        times = (frame + frac) / (self.motion_lib.motion_num_frames[ids] - 1) * self.motion_lib.motion_lengths[ids]
        return ids, times
