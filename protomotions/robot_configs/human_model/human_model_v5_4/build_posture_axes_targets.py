# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""posture_axes_targets.json (targets of ht_posture_axes, protomotions/envs/control/human_target_posture.py) from people's walking in the AMASS pack on this body.

  python build_posture_axes_targets.py PACK.pt [--out posture_axes_targets.json]

Windows of 1.15 s (one stride) in which the pelvis moves at 0.7-1.6 m/s; clips with at least 5 such windows. Per clip and side: mean of the window means, mean of the
window SDs and ranges. Left and right are pooled with mirrored signs; the two neck axes have one value per clip; neck_side is pooled with both signs (mean 0).
  mean       = mean over clips          sd_between = SD between clips of the clip mean          sd_within = median over clips of the SD within a window
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from protomotions.envs.control.human_target_posture import PA_AXES, PA_BODIES, PA_NECK, posture_axes_deg  # noqa: E402

WINDOW_S, SPEED, SPLIT, MIN_WINDOWS = 1.15, (0.7, 1.6), 1.2, 5


def clips(pack, speed=SPEED):
    """[clips, 2 sides, 5 axes, 3] (clip mean, SD in a window, range in a window), clip speed [clips], clip numbers"""
    names = list(pack["human_model_metadata"]["body_names"]) if "body_names" in pack["human_model_metadata"] else None
    if names is None:
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "human_model_v5_0/assets/human_model_v5_0.xml"))
        names = [m.body(i).name for i in range(1, m.nbody)]
    col = [names.index(b) for b in PA_BODIES]
    out, sp, which = [], [], []
    for c, (s, n) in enumerate(zip(pack["length_starts"].tolist(), pack["motion_num_frames"].tolist())):
        dt = float(pack["motion_dt"][c])
        w = int(round(WINDOW_S / dt))
        if n < w + 5:
            continue
        root = pack["gts"][s:s + n, 0, :2].double()
        v = (root[w:] - root[:-w]).norm(dim=-1) / (w * dt)
        ok = (v > speed[0]) & (v < speed[1])
        if int(ok.sum()) < MIN_WINDOWS:
            continue
        x = posture_axes_deg(pack["gts"][s:s + n, col].double(), pack["grs"][s:s + n, col].double())       # no wrapping needed: people stay far from +-180 deg
        win = x.unfold(0, w, 1)[:len(ok)][ok]                                                        # [windows, 2, 5, w]
        out.append(torch.stack([win.mean(-1), win.std(-1, unbiased=False), win.amax(-1) - win.amin(-1)], -1).mean(0))
        sp.append(float(v[ok].mean()))
        which.append(c)
    return torch.stack(out).numpy(), np.array(sp), which


def statistics(y):
    """{axis: numbers} of [clips, 2, 5, 3]"""
    out = {}
    for i, a in enumerate(PA_AXES):
        v = y[:, 0, i] if i < PA_NECK else y[:, :, i].reshape(-1, 3)
        mean = np.concatenate([v[:, 0], -v[:, 0]]) if a == "neck_side" else v[:, 0]
        out[a] = dict(mean=float(mean.mean()) if a != "neck_side" else 0.0, sd_between=float(mean.std()), sd_within=float(np.median(v[:, 1])), n=len(v),
                      clip_mean_p5_p95=[float(q) for q in np.percentile(mean, (5, 95))], range_median=float(np.median(v[:, 2])),
                      range_p5_p95=[float(q) for q in np.percentile(v[:, 2], (5, 95))])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--out", default=str(Path(__file__).with_name("posture_axes_targets.json")))
    a = ap.parse_args()
    y, sp, _ = clips(torch.load(a.pack, map_location="cpu", weights_only=False))
    st, slow, fast = statistics(y), statistics(y[sp < SPLIT]), statistics(y[sp >= SPLIT])
    side = lambda s: [round(float(np.mean(y[:, s, i, 0])), 2) for i in range(len(PA_AXES))]
    sha = hashlib.sha256()
    with open(a.pack, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            sha.update(b)
    r = lambda v: [round(q, 3) for q in v] if isinstance(v, list) else round(v, 3)
    col = lambda t, k: [r(t[x][k]) for x in PA_AXES]
    keys = ("mean", "sd_between", "sd_within", "clip_mean_p5_p95", "range_median", "range_p5_p95")
    d = dict(name="posture_axes", axes=list(PA_AXES), unit="deg",
             sign="neck_forward + forward, neck_side + left (target 0), arm_inward + towards the other arm, hand_twist + palm inward and back (pronation), hand_bend >= 0; left and right mirrored",
             **{k: col(st, k) for k in keys}, n_values=[st[x]["n"] for x in PA_AXES], n_clips=len(y), window_s=WINDOW_S, speed_m_s=list(SPEED),
             left_mean=side(0), right_mean=side(1),
             split_m_s=SPLIT, below_split=dict(n_clips=int((sp < SPLIT).sum()), **{k: col(slow, k) for k in keys[:3]}),
             above_split=dict(n_clips=int((sp >= SPLIT).sum()), **{k: col(fast, k) for k in keys[:3]}),
             source=dict(file=Path(a.pack).name, sha256=sha.hexdigest(), what="AMASS walking clips on human_model_v5_0 geometry"), builder=Path(__file__).name)
    Path(a.out).write_text(json.dumps(d, indent=1) + "\n")
    print(f"{len(y)} clips ({int((sp < SPLIT).sum())} below {SPLIT} m/s, {int((sp >= SPLIT).sum())} above); deg")
    for x in PA_AXES:
        q, lo, hi = st[x], slow[x], fast[x]
        print(f"  {x:13s} mean {q['mean']:6.1f} SD between {q['sd_between']:4.1f} within {q['sd_within']:4.1f} n {q['n']} | clip mean 5-95 % {q['clip_mean_p5_p95'][0]:6.1f} to {q['clip_mean_p5_p95'][1]:5.1f} | "
              f"range {q['range_median']:4.1f} ({q['range_p5_p95'][0]:.1f} to {q['range_p5_p95'][1]:.1f}) || below / above {SPLIT}: mean {lo['mean']:5.1f} / {hi['mean']:5.1f}, SD {lo['sd_between']:.1f} / {hi['sd_between']:.1f}, "
              f"within {lo['sd_within']:.1f} / {hi['sd_within']:.1f}")
    print("  left / right means", side(0), side(1))
    print(a.out, hashlib.sha256(Path(a.out).read_bytes()).hexdigest())
