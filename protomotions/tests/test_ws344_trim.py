"""Joint trim (protomotions/envs/ws344_trim.py): the policy sees its own pose when the body holds the trimmed one."""
import copy, json
from pathlib import Path

import torch

from protomotions.envs import ws344_adapter as W, ws344_trim as T
from protomotions.utils import rotations as R

MAP = Path(__file__).resolve().parents[2] / "examples/experiments/steering/data/ws344_v36_to_v54_map.json"
D = torch.float64


def body_states(m, q, qd, com):
    """Independent forward kinematics by finite differences: joint centres fixed in the parent, velocities of centre-of-mass points."""
    gen = torch.Generator().manual_seed(1); off = 0.2 * torch.randn(len(m["bodies"]), 3, generator=gen, dtype=D); N = len(q)
    root = torch.randn(N, 4, generator=gen, dtype=D); root = root / root.norm(dim=-1, keepdim=True); wroot = torch.randn(N, 3, generator=gen, dtype=D)
    def fk(s):
        a = q + s * qd; P, M = [], []
        for i, b in enumerate(m["bodies"]):
            if i == 0:
                P.append(torch.zeros(N, 3, dtype=D) + s * wroot[:, [1, 2, 0]]); M.append(W.hinge_matrix_batch(wroot * s) @ R.quaternion_to_matrix(root, True)); continue
            X = torch.eye(3, dtype=D).expand(N, 3, 3)
            for k, ax in b["new_hinges"]:
                X = X @ W.hinge_matrix(torch.tensor(ax, dtype=D), a[:, k])
            k = b["parent"]; P.append(P[k] + (M[k] @ off[i])); M.append(M[k] @ X)
        return torch.stack(P, 1), torch.stack(M, 1)
    e = 1e-5; p, M = fk(0.0); (p1, M1), (p2, M2) = fk(-e), fk(e); c = lambda P, X: P + (X @ com[None, :, :, None])[..., 0]
    S = (M2 - M1) / (2 * e) @ M.transpose(-1, -2)
    return p, R.matrix_to_quaternion(M, True), (c(p2, M2) - c(p1, M1)) / (2 * e), torch.stack((S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]), -1)


def _expm(v):
    a = v.norm(dim=-1); o = torch.zeros(len(v), 3, 3, dtype=v.dtype)
    for i in range(len(v)):
        K = torch.tensor([[0, -v[i, 2], v[i, 1]], [v[i, 2], 0, -v[i, 0]], [-v[i, 1], v[i, 0], 0]], dtype=v.dtype); o[i] = torch.matrix_exp(K)
    return o


W.hinge_matrix_batch = _expm      # test helper only


def _case(com_scale=0.2):
    m = copy.deepcopy(json.loads(MAP.read_text())); n = len(m["new_dof_names"]); gen = torch.Generator().manual_seed(0)
    m["trim"] = dict(name="test", dofs={"Neck_y": [1.0, -0.6], "Neck_x": [0.5, 0.2], "L_Shoulder_z": [0.7, -1.0], "R_Wrist_z": [0.3, 0.1], "Chest_z": [0.6, 0.0]})
    com = com_scale * torch.randn(len(m["bodies"]), 3, generator=torch.Generator().manual_seed(2), dtype=D); m["trim"]["com"] = com.tolist()
    qp = 0.5 * (2 * torch.rand(16, n, generator=gen, dtype=D) - 1); qd = 3 * torch.randn(16, n, generator=gen, dtype=D)      # the policy's pose
    t = T.tables(m, "cpu", D)
    return m, t, qp, qd, t["g"] * qp + t["b"], t["g"] * qd, com


def test_policy_sees_its_own_pose():
    m, t, qp, qd, q, qdr, com = _case()
    want, got = body_states(m, qp, qd, com), T.virtual_state(*body_states(m, q, qdr, com), t)
    assert (want[0] - got[0]).abs().max() < 1e-9
    assert (R.quaternion_to_matrix(want[1], True) - R.quaternion_to_matrix(got[1], True)).abs().max() < 1e-9
    assert (want[3] - got[3]).abs().max() < 1e-6 and (want[2] - got[2]).abs().max() < 1e-6


def test_history_shape_and_untouched_bodies():
    m, t, _, _, q, qdr, com = _case(); s = body_states(m, q, qdr, com); a = T.virtual_state(*s, t)
    b = T.virtual_state(*(x.reshape(4, 4, *x.shape[1:]) for x in s), t)
    for x, y, z in zip(a, b, s):
        assert torch.equal(x, y.reshape(x.shape)); assert torch.equal(x[:, :13], z[:, :13])      # pelvis and legs exactly unchanged


def test_targets_and_no_trim():
    m, t, qp, _, q, _, _ = _case(); lo, hi = torch.full((59,), -9.0, dtype=D), torch.full((59,), 9.0, dtype=D)
    assert torch.allclose(T.trim_targets(qp, t, lo, hi), q) and T.tables(json.loads(MAP.read_text()), "cpu", D) is None


def test_empty_history_and_gimbal_lock_are_finite():
    m, t, _, _, q, qdr, com = _case(); s = [x.clone() for x in body_states(m, q, qdr, com)]
    for x in s:
        x[3] = 0
    a = T.virtual_state(*s, t); assert all(torch.equal(x[3], y[3]) and torch.isfinite(x).all() for x, y in zip(a, s))
    q[:, m["new_dof_names"].index("L_Shoulder_x")] = torch.pi / 2; assert all(torch.isfinite(x).all() for x in T.virtual_state(*body_states(m, q, qdr, com), t))
    J = torch.randn(9, 3, 3, dtype=D); J = J * torch.where(torch.linalg.det(J).abs() < 0.1, 0.0, 1.0)[:, None, None] + torch.eye(3, dtype=D) * (torch.linalg.det(J).abs() < 0.1)[:, None, None]
    w = torch.randn(9, 3, dtype=D); assert torch.allclose(T._solve(J, w), torch.linalg.solve(J, w[..., None])[..., 0])
