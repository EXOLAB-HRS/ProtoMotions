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
What it can still feel: the shifted mass, and for g < 1 every deviation of the joint from its target 1/g times larger. Without "trim"
in the map file nothing here runs.
The value functions, judges and rewards are not adapted: this is for rollouts and for teaching the student modules, not for PPO training."""
import torch
from torch import Tensor

from protomotions.utils import rotations as R

_T = {}


def _cross(a, b):
    return torch.cross(a, b, dim=-1)


def _rot(M, v):
    return (M @ v.unsqueeze(-1)).squeeze(-1)


def tables(m: dict, device, dtype) -> dict:
    """Constant tensors of the trim in map m (None when it has none)."""
    if not m.get("trim"):
        return None
    key = (id(m), str(device), dtype)
    if key not in _T:
        names = m["new_dof_names"]; g = torch.ones(len(names), dtype=torch.float64); b = torch.zeros_like(g); B = m["bodies"]
        for k, (gain, off) in m["trim"]["dofs"].items():
            if not gain > 0:
                raise ValueError(f"trim gain of {k} must be > 0, is {gain}")
            g[names.index(k)], b[names.index(k)] = gain, off
        moved = (g != 1) | (b != 0); com = torch.tensor(m["trim"]["com"], dtype=torch.float64)
        if com.shape != (len(B), 3):
            raise ValueError("trim: com needs one [x, y, z] per body")
        t = dict(body=[], dof=[], ax=[], sign=[], ijk=[], par=[]); depth, dirty = [0] * len(B), [False] * len(B)
        for i, x in enumerate(B):
            idx = [h[0] for h in x["new_hinges"]]; k = x["parent"]
            if i and k >= i:
                raise ValueError("bodies are not listed parent first")
            if idx and moved[idx].any():
                ax = torch.tensor([h[1] for h in x["new_hinges"]], dtype=torch.float64); p = ax.abs().argmax(-1).tolist()
                if x["new_seq"] == "hinge" or sorted(p) != [0, 1, 2] or not torch.equal(ax.abs().sum(-1), torch.ones(3, dtype=torch.float64)):
                    raise ValueError(f"{x['name']}: trim needs three hinges along the body axes")
                t["body"].append(i); t["dof"].append(idx); t["ax"].append(ax); t["sign"].append(ax.sum(-1)); t["ijk"].append(p); t["par"].append(1.0 if (p[1] - p[0]) % 3 == 1 else -1.0)
                dirty[i] = True
            dirty[i] = dirty[i] or bool(i and dirty[k]); depth[i] = depth[k] + 1 if i and dirty[k] else int(dirty[i])
        L = lambda x: torch.tensor(x, dtype=torch.long, device=device)      # noqa: E731
        d = [i for i in range(len(B)) if dirty[i]]
        _T[key] = dict(g=g.to(device, dtype), b=b.to(device, dtype), moved=moved.to(device), com=com.to(device, dtype), n=len(d), parent=L([max(0, x["parent"]) for x in B]),
                       keep=m, dirty=torch.tensor(dirty, device=device), level=[(L([i for i in d if depth[i] == s]), L([B[i]["parent"] for i in d if depth[i] == s])) for s in range(1, max(depth) + 1)])
        if d:
            _T[key].update(body=L(t["body"]), dof=L(t["dof"]), ax=torch.stack(t["ax"]).to(device, dtype), sign=torch.stack(t["sign"]).to(device, dtype), ijk=L(t["ijk"]), par=torch.tensor(t["par"], device=device, dtype=dtype))
    return _T[key]


def trim_targets(q: Tensor, t: dict, lo: Tensor, hi: Tensor) -> Tensor:
    """v5 targets of the policy (already limited to the joint range) -> v5 targets sent to the body."""
    return torch.where(t["moved"], torch.minimum(torch.maximum(t["g"] * q + t["b"], lo), hi), q)


def _euler(M: Tensor, t: dict) -> Tensor:
    """Relative rotations [M, K, 3, 3] of the K trimmed joints -> their three intrinsic hinge angles [M, K, 3]."""
    i, j, k = t["ijk"].unbind(-1); n, e = torch.arange(len(i), device=M.device), t["par"]; m = lambda a, b: M[:, n, a, b]      # noqa: E731
    return torch.stack((torch.atan2(-e * m(j, k), m(k, k)), torch.asin((e * m(i, k)).clamp(-1, 1)), torch.atan2(-e * m(i, j), m(i, i))), -1) * t["sign"]


def _joint(th: Tensor, ax: Tensor):
    """Angles [M, K, 3] about the axes ax [K, 3 hinges, 3] -> rotation and the three rate axes in the parent frame (columns)."""
    s, c = torch.sin(th)[..., None, None], torch.cos(th)[..., None, None]; x, y, z = ax.unbind(-1); o = torch.zeros_like(x)
    H = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*ax.shape, 3); A = torch.eye(3, device=ax.device, dtype=ax.dtype) + s * H + (1 - c) * (H @ H)
    A1, A2, A3 = A.unbind(-3); A12 = A1 @ A2; a1, a2, a3 = ax.expand(*th.shape, 3).unbind(-2)
    return A12 @ A3, torch.stack((a1, _rot(A1, a2), _rot(A12, a3)), -1)


def _solve(J: Tensor, w: Tensor) -> Tensor:
    """J rate = w for the three hinge axes (columns of J). det J = +- cos(middle angle); kept away from 0, so gimbal lock gives finite rates."""
    a, b, c = J.unbind(-1); bc = _cross(b, c); det = (a * bc).sum(-1, keepdim=True)
    det = torch.where(det < 0, det.clamp(max=-0.05), det.clamp(min=0.05))
    return (torch.stack((bc, _cross(c, a), _cross(a, b)), -2) @ w.unsqueeze(-1)).squeeze(-1) / det


def virtual_state(pos: Tensor, rot: Tensor, vel: Tensor, ang: Tensor, t: dict):
    """World body states [..., B, 3 or 4] (quaternions x, y, z, w) of the real body -> the same state with the trimmed joints at the
    policy's own angles; pelvis unchanged. Positions are the link origins, linear velocities those of the centres of mass (IsaacLab)."""
    if not t["n"]:
        return pos, rot, vel, ang
    shape, B = pos.shape[:-2], pos.shape[-2]; p, r, v, w = raw = [x.reshape(-1, B, x.shape[-1]) for x in (pos, rot, vel, ang)]
    ok = (r.square().sum(-1) > 0.25).all(-1)[:, None, None]      # history frames not written yet are all zero: passed on unchanged
    M = R.quaternion_to_matrix(torch.where(ok, r, torch.tensor([0, 0, 0, 1], device=r.device, dtype=r.dtype)), True); k, com = t["parent"], t["com"]
    vo = v - _cross(w, _rot(M, com)); Mt = M[:, k].transpose(-1, -2)      # vo = velocities of the link origins
    # every body in its parent's frame: position, rotation, angular velocity, and the origin's velocity left over (solver's joint error, about 0)
    d = p - p[:, k]; pr, Mr, wr, res = _rot(Mt, d), Mt @ M, _rot(Mt, w - w[:, k]), _rot(Mt, vo - vo[:, k] - _cross(w[:, k], d))
    b, dof = t["body"], t["dof"]; th = _euler(Mr[:, b], t); _, J = _joint(th, t["ax"]); Mv, Jv = _joint((th - t["b"][dof]) / t["g"][dof], t["ax"])
    Mr = Mr.index_copy(1, b, Mv); wr = wr.index_copy(1, b, _rot(Jv, _solve(J, wr[:, b]) / t["g"][dof]))
    P, N, V, W = p.clone(), M.clone(), vo.clone(), w.clone()
    for c, a in t["level"]:      # rebuilt from the trunk outwards
        F = N[:, a]; arm = _rot(F, pr[:, c]); P[:, c] = P[:, a] + arm; W[:, c] = W[:, a] + _rot(F, wr[:, c]); N[:, c] = F @ Mr[:, c]; V[:, c] = V[:, a] + _cross(W[:, a], arm) + _rot(F, res[:, c])
    use = ok & t["dirty"][None, :, None]; new = (P, R.matrix_to_quaternion(N, True), V + _cross(W, _rot(N, com)), W)
    return tuple(torch.where(use, x, y).reshape(*shape, B, -1) for x, y in zip(new, raw))
