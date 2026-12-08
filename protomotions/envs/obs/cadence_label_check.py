"""Startup consistency check of AMP cadence labels against the reward's cadence law and the loaded motion pack.

v42 candidate (2026-12-08). The AMP condition "cadence_cond" gives expert frames a label rho and agent samples the
commanded rho*; the reward cadence_tracking scores f against f* = rho* * (slope * v* + intercept)
(envs/control/cadence_steering.py). Both only mean the same thing when the labels were built as rho = f / f0(v) with
the SAME law, without median normalisation, on the SAME pack. Until now the launcher smoke only compared the label
path (teacher_rb1.sh) and obs/cadence.py only the frame count, so the 12-06 rb1 runs used labels built on the old
law 0.583 v + 1.108 normalised to the median while the reward used 0.810 v + 0.791.

check_cadence_labels() raises CadenceLabelMismatch on:
  - pack: label pack_sha256 != sha256 of the motion file the run loads (or pack_frames != the pack's frame count);
  - law: label slope / intercept metadata != the steering cadence_f0_slope / cadence_f0_intercept;
  - normalisation: the file does not state normalisation "none" (median-normalised labels put rho = 1 at
    raw_median x f0, e.g. 1.08 x f0, an 8 % offset against the reward);
  - data: when the file carries raw_rho and step_speed, the stored labels must equal clamp(f / f0_reward(v)) with
    f = raw_rho * f0_label(v) on every labelled frame (a direct refit of label x f0 against speed);
  - range: rho_range != (cadence_ratio_min, cadence_ratio_max);
  - min speed: label min_speed != cadence_min_speed (pass allow_min_speed_mismatch=True to only warn).

CLI (for launcher smokes, CPU only):
  python -m protomotions.envs.obs.cadence_label_check --resolved RUN/models/X/resolved_configs.yaml [--motion PACK.pt]
  python -m protomotions.envs.obs.cadence_label_check --labels L.pt --motion PACK.pt --slope 0.81 --intercept 0.791 \
      --rho-min 0.8 --rho-max 1.35 --min-speed 0.3
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

import torch


class CadenceLabelMismatch(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def check_cadence_labels(label_file, motion_file, slope: float, intercept: float, rho_range=None,
                         min_speed: float | None = None, allow_min_speed_mismatch: bool = False,
                         law_tol: float = 1e-6, label_tol: float = 1e-4, pack_frames: int | None = None,
                         motion_sha256: str | None = None, require_data: bool = False) -> dict:
    """Raise CadenceLabelMismatch if the label file does not match the reward law / pack; return a summary dict.
    A missing or non-finite rho_range is an error whenever rho_range is given (review fix 12-08: NaN compared false and
    passed). require_data=True (v42 recipe) also makes raw_rho / step_speed mandatory, so the per-frame refit always runs
    (a file with every label 1 passed on metadata alone)."""
    label_file = Path(label_file)
    if not label_file.is_file():
        raise CadenceLabelMismatch(f"cadence labels {label_file} do not exist")
    data = torch.load(label_file, map_location="cpu", weights_only=False)
    errors, notes = [], []

    if motion_file is not None or motion_sha256 is not None:
        sha = motion_sha256 or _sha256(Path(motion_file))
        if data.get("pack_sha256") != sha:
            errors.append(f"pack: labels built for {str(data.get('pack_sha256'))[:12]}, run loads {sha[:12]} ({motion_file})")
    if pack_frames is not None and int(data.get("pack_frames", -1)) != int(pack_frames):
        errors.append(f"pack frames: labels {data.get('pack_frames')}, pack {pack_frames}")

    ls, li = data.get("slope"), data.get("intercept")
    if ls is None or li is None:
        errors.append("law: label file has no slope / intercept metadata")
    elif abs(float(ls) - slope) > law_tol or abs(float(li) - intercept) > law_tol:
        errors.append(f"law: labels {float(ls):.4f} v + {float(li):.4f}, reward {slope:.4f} v + {intercept:.4f}")
    norm = str(data.get("normalisation", ""))
    if not norm.startswith("none"):
        errors.append(f"normalisation: label file states {norm or 'nothing'} (median-normalised, raw_median "
                      f"{data.get('raw_median')}); the reward needs absolute rho = f / f0(v)")

    labels = data["labels"].float()
    if not bool(torch.isfinite(labels).all()):
        errors.append("data: labels contain NaN / inf")
    lo, hi = (float(x) for x in data.get("rho_range", (float("nan"), float("nan"))))
    range_ok = math.isfinite(lo) and math.isfinite(hi) and lo < hi
    if rho_range is not None:
        if not range_ok:
            errors.append(f"range: label file has no finite rho_range ({data.get('rho_range')!r})")
        elif abs(lo - float(rho_range[0])) > 1e-9 or abs(hi - float(rho_range[1])) > 1e-9:
            errors.append(f"range: labels clamped to {(lo, hi)}, command range {tuple(rho_range)}")

    has_data = "raw_rho" in data and "step_speed" in data
    if require_data and not has_data:
        errors.append("data: label file has no raw_rho / step_speed, the per-frame refit cannot run")
    if has_data and ls is not None and range_ok:
        raw, v = data["raw_rho"].float(), data["step_speed"].float()
        moving = ~raw.isnan()
        f = raw[moving] * (float(ls) * v[moving] + float(li))
        expect = (f / (slope * v[moving] + intercept)).clamp(lo, hi)
        err = (labels[moving] - expect).abs()
        worst = float(err.max()) if err.numel() else 0.0
        if worst > label_tol:
            errors.append(f"data: stored labels differ from clamp(f / f0_reward(v)) by up to {worst:.4f}")
        notes.append(f"refit {int(moving.sum())} labelled frames, max |label - f/f0(v)| {worst:.2e}")
        if not bool((labels[~moving] == 1).all()):
            errors.append("data: unlabelled frames (no step or below min speed) are not 1")
        if int(moving.sum()) == 0:
            errors.append("data: no labelled (walking) frames")
    elif not has_data:
        notes.append("no raw_rho / step_speed in the file: metadata check only")

    ms = data.get("min_speed")
    if min_speed is not None and (ms is None or abs(float(ms) - min_speed) > 1e-9):
        msg = f"min speed: labels {ms}, reward cadence_min_speed {min_speed}"
        if allow_min_speed_mismatch:
            notes.append("WARNING " + msg)
        else:
            errors.append(msg)

    if errors:
        raise CadenceLabelMismatch(f"cadence labels {label_file}:\n  - " + "\n  - ".join(errors))
    return dict(label_file=str(label_file), pack_sha256=data.get("pack_sha256"), slope=float(ls), intercept=float(li),
                rho_range=(lo, hi), min_speed=ms, notes=notes)


def check_resolved(resolved_yaml, motion_file=None, allow_min_speed_mismatch=False, require_data=False) -> dict:
    """Run check_cadence_labels on a run's resolved_configs.yaml (steering law / range and the AMP label file)."""
    import yaml
    d = yaml.safe_load(open(resolved_yaml))
    s = d["env"]["control_components"]["steering"]
    label = d["agent"]["reference_obs_components"]["cadence_cond"]["label_file"]
    motion = motion_file or d.get("motion_lib", {}).get("motion_file")
    return check_cadence_labels(label, motion, float(s["cadence_f0_slope"]), float(s["cadence_f0_intercept"]),
                                (float(s["cadence_ratio_min"]), float(s["cadence_ratio_max"])),
                                float(s["cadence_min_speed"]), allow_min_speed_mismatch, require_data=require_data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--resolved")
    p.add_argument("--labels")
    p.add_argument("--motion")
    p.add_argument("--slope", type=float)
    p.add_argument("--intercept", type=float)
    p.add_argument("--rho-min", type=float)
    p.add_argument("--rho-max", type=float)
    p.add_argument("--min-speed", type=float)
    p.add_argument("--allow-min-speed-mismatch", action="store_true")
    p.add_argument("--require-data", action="store_true", help="raw_rho / step_speed mandatory (v42)")
    a = p.parse_args(argv)
    try:
        if a.resolved:
            out = check_resolved(a.resolved, a.motion, a.allow_min_speed_mismatch, a.require_data)
        else:
            rng = (a.rho_min, a.rho_max) if a.rho_min is not None else None
            out = check_cadence_labels(a.labels, a.motion, a.slope, a.intercept, rng, a.min_speed,
                                       a.allow_min_speed_mismatch, require_data=a.require_data)
    except CadenceLabelMismatch as e:
        print(f"CADENCE LABEL CHECK FAILED: {e}", file=sys.stderr)
        return 3
    print("cadence label check ok:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
