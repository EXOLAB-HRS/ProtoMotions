# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Joint trim of a finished ws344 policy (2026-12-30, human-plant-v2 output/261230/e03_teacher_output_trim). Candidate.

Corrects constant joint offsets and too large joint ranges of a trained teacher at its OUTPUT, without training. The map file of
the ws344 adapter gets one more entry,
    "trim": {"name": ..., "dofs": {"<v5 DOF>": [g, b], ...}, "com": [[x, y, z], ...]}
    g = gain (> 0), b = offset in rad, com = centre of mass of the 26 bodies in their own frame [m]
and for these DOFs
    target sent to the body   q = g q_policy + b                     (trim_targets)
    pose shown to the policy  q_policy = (q - b) / g                 (virtual_state)
The second line matters: shifting only the outputs (shift_pose.py, 12-29) showed the policy an arm and neck pose it had never seen and
nearly every standing start fell. Here the body tree is rebuilt with the policy's own angles, so its inputs stay near those of training.
What it can still feel: the shifted mass, and for g < 1 every deviation of the joint from its target 1/g times larger. Without "trim" in the map file nothing here runs.
The value functions, judges and rewards are not adapted: this is for rollouts and for teaching the student modules, not for PPO training."""
import torch
from torch import Tensor

from protomotions.utils import rotations as R

_T = {}


def _cross(a, b):
    return torch.cross(a, b, dim=-1)


def _rot(q, v):
    return R.quat_rotate(q, v, True)


def _conj(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def _mul(a, b):
    return R.quat_mul(a, b, True)


def tables(m: dict, device, dtype) -> dict:
    """Constant tensors of the trim in map m (None when it has none)."""
    if not m.get("trim"):
        return None
    key = (id(m), str(device), dtype)
    if key not in _T:
        names = m["new_dof_names"]; g = torch.ones(len(names), dtype=torch.float64); b = torch.zeros_like(g)
        for k, (gain, off) in m["trim"]["dofs"].items():
            if not gain > 0:
                raise ValueError(f"trim gain of {k} must be > 0, is {gain}")
            g[names.index(k)], b[names.index(k)] = gain, off
        moved = (g != 1) | (b != 0); bodies = []
        for i, x in enumerate(m["bodies"]):
            idx = [h[0] for h in x["new_hinges"]]; t = bool(idx) and bool(moved[idx].any())
            if i and x["parent"] >= i:
                raise ValueError("bodies are not listed parent first")
            if t and x["new_seq"] == "hinge":
                raise ValueError(f"{x['name']}: trim of a one-hinge joint is not supported")
            ax = torch.tensor([h[1] for h in x["new_hinges"]], dtype=torch.float64)
            bodies.append(dict(parent=x["parent"], idx=idx, trim=t, seq="".join("XYZ"[int(a.abs().argmax())] for a in ax),
                               ax=ax.to(device, dtype) if idx else None, sign=[float(a[a.abs().argmax()]) for a in ax]))
            if t and (sorted(bodies[-1]["seq"]) != ["X", "Y", "Z"] or not torch.equal(ax.abs().sum(-1), torch.ones(3, dtype=torch.float64))):
                raise ValueError(f"{x['name']}: trim needs three canonical hinges")
        com = torch.tensor(m["trim"]["com"], dtype=torch.float64)
        if com.shape != (len(bodies), 3):
            raise ValueError("trim: com needs one [x, y, z] per body")
        _T[key] = dict(com=com.to(device, dtype), g=g.to(device, dtype), b=b.to(device, dtype), moved=moved.to(device), bodies=bodies,
                       first=min((i for i, x in enumerate(bodies) if x["trim"]), default=len(bodies)), keep=m)      # keep: id(m) stays unique
    return _T[key]


def trim_targets(q: Tensor, t: dict, lo: Tensor, hi: Tensor) -> Tensor:
    """v5 targets of the policy (already limited to the joint range) -> v5 targets sent to the body."""
    return torch.where(t["moved"], torch.minimum(torch.maximum(t["g"] * q + t["b"], lo), hi), q)


def _axis_quat(ax: Tensor, ang: Tensor) -> Tensor:
    return torch.cat((ax * torch.sin(ang / 2)[:, None], torch.cos(ang / 2)[:, None]), -1)


def _joint(ax: Tensor, th: Tensor):
    """Angles [M, 3] of three intrinsic hinges -> rotation quaternion and the three rate axes in the parent frame."""
    q1 = _axis_quat(ax[0], th[:, 0]); q12 = _mul(q1, _axis_quat(ax[1], th[:, 1]))
    J = torch.stack((ax[0].expand(len(th), 3), _rot(q1, ax[1].expand(len(th), 3).contiguous()), _rot(q12, ax[2].expand(len(th), 3).contiguous())), -1)
    return _mul(q12, _axis_quat(ax[2], th[:, 2])), J


def _solve(J: Tensor, w: Tensor) -> Tensor:
    """J rate = w for the three hinge axes (columns of J). det J = +- cos(middle angle); kept away from 0, so gimbal lock gives finite rates."""
    a, b, c = J.unbind(-1); bc = _cross(b, c); det = (a * bc).sum(-1, keepdim=True)
    det = torch.where(det < 0, det.clamp(max=-0.05), det.clamp(min=0.05))
    return torch.cat([(x * w).sum(-1, keepdim=True) for x in (bc, _cross(c, a), _cross(a, b))], -1) / det


def _euler(q: Tensor, seq: str, sign) -> Tensor:
    from protomotions.envs.ws344_adapter import euler_intrinsic
    return euler_intrinsic(R.quaternion_to_matrix(q, True), seq) * torch.tensor(sign, device=q.device, dtype=q.dtype)


def virtual_state(pos: Tensor, rot: Tensor, vel: Tensor, ang: Tensor, t: dict):
    """World body states [..., B, 3 or 4] (quaternions x, y, z, w) of the real body -> the same state with the trimmed joints at the
    policy's own angles; pelvis unchanged. Positions are the link origins, linear velocities those of the centres of mass (IsaacLab)."""
    shape = pos.shape[:-2]; B = pos.shape[-2]
    p, r, v, w = raw = [x.reshape(-1, B, x.shape[-1]) for x in (pos, rot, vel, ang)]
    ok = (r.square().sum(-1) > 0.25).all(-1)[:, None, None]      # history frames not written yet are all zero: passed on unchanged
    r = torch.where(ok, r, torch.tensor([0, 0, 0, 1], device=r.device, dtype=r.dtype)); com = t["com"].expand(len(r), B, 3)
    v = v - _cross(w, _rot(r, com)); P, Q, V, W = (list(x.unbind(1)) for x in (p, r, v, w))
    dirty = [False] * B
    for i, b in enumerate(t["bodies"]):
        k = b["parent"]
        if i < t["first"] or not (b["trim"] or dirty[k]):
            continue
        dirty[i] = True; pc = _conj(r[:, k]); rp = _rot(pc, p[:, i] - p[:, k]); qr = _mul(pc, r[:, i]); wr = _rot(pc, w[:, i] - w[:, k])
        res = _rot(pc, v[:, i] - v[:, k] - _cross(w[:, k], p[:, i] - p[:, k]))      # link origins: 0 up to the solver's joint error
        if b["trim"]:
            g, o = t["g"][b["idx"]], t["b"][b["idx"]]; th = _euler(qr, b["seq"], b["sign"]); _, J = _joint(b["ax"], th)
            rate = _solve(J, wr) / g; qr, Jv = _joint(b["ax"], (th - o) / g); wr = (Jv @ rate.unsqueeze(-1)).squeeze(-1)
        arm = _rot(Q[k], rp); P[i] = P[k] + arm; Q[i] = _mul(Q[k], qr); W[i] = W[k] + _rot(Q[k], wr); V[i] = V[k] + _cross(W[k], arm) + _rot(Q[k], res)
    V = [V[i] + _cross(W[i], _rot(Q[i], com[:, i])) if dirty[i] else raw[2][:, i] for i in range(B)]
    return tuple(torch.where(ok, torch.stack(x, 1), y).reshape(*shape, B, -1) for x, y in zip((P, Q, V, W), raw))
