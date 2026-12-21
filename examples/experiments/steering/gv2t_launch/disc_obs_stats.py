"""2026-12-21 (gv2t LSGAN review follow-up): agent vs expert statistics of the compact discriminator observation disc_local_obs.

Agent = a gait_val_v1 rollout dir (gv1_chunk_*.pt: q, qd, root_pos_rel, root_rot (x y z w), root_vel, root_ang_vel, body_pos_rel of the
26 bodies, all in the world frame shifted by the env origin; flat ground). Expert = the AMP motion pack (MotionLib, frames sampled
uniformly in time over all clips). Both go through protomotions/envs/obs/amp_local.amp_local_frame_obs (frame 0 = step t, frame 1 =
step t - 1 control step). Rollout pairs that straddle a reset (root jump > 0.5 m in one step) or a fall (chunk_*.pt "fell") are dropped.

Printed per feature block and frame: mean / std of agent and expert, the mean shift in expert SDs |mu_a - mu_e| / sqrt(var_e + 1e-5)
(1e-5 = the discriminator obs normaliser epsilon, RunningMeanStd; it clamps the normalised value at +-5), the SD ratio sd_a / sd_e
(median over the block's features), the 10 features with the largest shift, a heading-frame sanity check (L_Hip - R_Hip must point
to +y: wrong quaternion order would show here), and the velocity-consistency cue: per DOF SD of (dof_vel - finite difference of
dof_pos / dt), agent vs expert (sim velocities vs mocap velocities).

CPU is fine:  python disc_obs_stats.py ROLLOUT_DIR AMASS_PACK.pt [--samples 20000] [--no-dof-vel] [--json out.json]
"""
import argparse, glob, json, pathlib, sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))           # ProtoMotions root
from protomotions.envs.obs import amp_local                                        # noqa: E402
from protomotions.utils import rotations                                           # noqa: E402

BODIES = ['Pelvis', 'L_Hip', 'L_Knee', 'L_Talus', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee', 'R_Talus', 'R_Ankle', 'R_Toe', 'Torso', 'Spine',
          'Chest', 'Neck', 'Head', 'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist',
          'R_Hand']


def blocks(nd, nk, dof_vel):
    b = [("root_h", 1), ("root_rot_tn", 6), ("root_vel", 3), ("root_ang_vel", 3), ("dof_pos", nd)] + ([("dof_vel", nd)] if dof_vel else []) + [("key_pos", 3 * nk)]
    out, i = [], 0
    for f in (0, 1):
        for name, n in b:
            out.append((f"f{f}.{name}", i, i + n)); i += n
    return out


def lateral_check(root_rot, lhip, rhip):
    """median y and |x| of (L_Hip - R_Hip) in the heading frame (should be y > 0, |x| small)."""
    h = rotations.calc_heading_quat_inv(root_rot, True)
    v = rotations.quat_rotate(h, lhip - rhip, True)
    return float(v[:, 1].median()), float(v[:, 0].abs().median())


def agent_obs(rdir, key_ids, dof_vel, dt):
    ch = sorted(glob.glob(str(rdir / "gv1_chunk_*.pt")))
    if not ch:
        raise SystemExit(f"no gv1_chunk_*.pt in {rdir}")
    d = [torch.load(c, map_location="cpu", weights_only=False) for c in ch]
    cat = lambda k: torch.cat([x[k] for x in d], 0).float()                     # [T, N, ...]
    q, qd, rp, rr, rv, ra, bp = (cat(k) for k in ("q", "qd", "root_pos_rel", "root_rot", "root_vel", "root_ang_vel", "body_pos_rel"))
    T, N = q.shape[:2]
    ok = torch.ones(T, N, dtype=torch.bool); ok[0] = False
    ok[1:] &= (rp[1:] - rp[:-1]).norm(dim=-1) < 0.5
    fl = sorted(glob.glob(str(rdir / "chunk_*.pt")))
    if fl:
        fell = torch.cat([torch.load(c, map_location="cpu", weights_only=False)["fell"] for c in fl], 0).bool()
        if fell.shape == (T, N):
            ok &= ~fell; ok[1:] &= ~fell[:-1]
    t, n = torch.nonzero(ok, as_tuple=True)
    fr = lambda s: amp_local.amp_local_frame_obs(rp[s, n], rr[s, n], rv[s, n], ra[s, n], q[s, n], qd[s, n], bp[s, n][:, key_ids],
                                                 torch.zeros(len(n)), True, dof_vel)
    obs = torch.cat([fr(t), fr(t - 1)], -1)
    vel_res = (qd[t, n] - (q[t, n] - q[t - 1, n]) / dt)                         # velocity minus backward difference
    lat = lateral_check(rr[t, n], bp[t, n][:, BODIES.index("L_Hip")], bp[t, n][:, BODIES.index("R_Hip")])
    return obs, vel_res, lat, dict(steps=T, envs=N, pairs=len(n))


def expert_obs(pack, key_ids, dof_vel, dt, samples, seed):
    from protomotions.components.motion_lib import MotionLib, MotionLibConfig
    ml = MotionLib(MotionLibConfig(motion_file=str(pack)), device="cpu")
    g = torch.Generator().manual_seed(seed)
    lens = ml.motion_lengths.float()
    ids = torch.multinomial(lens / lens.sum(), samples, replacement=True, generator=g)
    times = dt + (lens[ids] - dt).clamp(min=0) * torch.rand(samples, generator=g)
    obs = amp_local.compute_amp_local_obs_from_motion_lib(ml, ids, times, dt=dt, key_body_ids=key_ids, num_frames=2,
                                                          include_dof_vel=dof_vel)
    s0, s1 = ml.get_motion_state(ids, times), ml.get_motion_state(ids, (times - dt).clamp(min=0))
    vel_res = s0.dof_vel - (s0.dof_pos - s1.dof_pos) / dt
    lat = lateral_check(s0.rigid_body_rot[:, 0], s0.rigid_body_pos[:, BODIES.index("L_Hip")], s0.rigid_body_pos[:, BODIES.index("R_Hip")])
    return obs, vel_res, lat, dict(samples=samples, motions=int(ml.num_motions()))


def main():
    p = argparse.ArgumentParser(); p.add_argument("rollout", type=pathlib.Path); p.add_argument("pack", type=pathlib.Path)
    p.add_argument("--samples", type=int, default=20000); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dt", type=float, default=1 / 30); p.add_argument("--no-dof-vel", action="store_true"); p.add_argument("--json", type=pathlib.Path)
    a = p.parse_args(); dv = not a.no_dof_vel
    meta = a.rollout / "gv1_meta.json"; dof_names = [str(k) for k in range(59)]
    if meta.is_file():
        m = json.loads(meta.read_text()); dof_names = m.get("dof_names") or dof_names
        if m.get("body_names") and m["body_names"] != BODIES: raise SystemExit("rollout body order differs from human_model_v5")
        if abs(m.get("dt_control", a.dt) - a.dt) > 1e-9: raise SystemExit(f"rollout dt {m['dt_control']} != --dt {a.dt}")
    key = amp_local.key_body_ids_from_names(BODIES)
    A, va, la, ia = agent_obs(a.rollout, key, dv, a.dt)
    E, ve, le, ie = expert_obs(a.pack, key, dv, a.dt, a.samples, a.seed)
    assert A.shape[1] == E.shape[1] == 2 * amp_local.amp_local_frame_dim(59, len(key), dv)
    ma, sa, me, se = A.mean(0), A.std(0), E.mean(0), E.std(0)
    shift = (ma - me).abs() / torch.sqrt(se ** 2 + 1e-5)
    ratio = sa / se.clamp_min(1e-6)
    print(f"agent {ia} -> {A.shape[0]} obs; expert {ie}; obs dim {A.shape[1]} (+1 cadence in the discriminator); joint velocities {dv}")
    print(f"heading check (L_Hip - R_Hip in heading frame, median y / |x| m): agent {la[0]:.3f} / {la[1]:.3f}, expert {le[0]:.3f} / {le[1]:.3f}")
    print(f"{'block':18s} {'dim':>4s} {'mean_a':>8s} {'mean_e':>8s} {'sd_a':>8s} {'sd_e':>8s} {'shift_med':>9s} {'shift_max':>9s} {'sdratio_med':>11s}")
    rows = []
    for name, i, j in blocks(59, len(key), dv):
        r = dict(block=name, dim=j - i, mean_a=float(ma[i:j].mean()), mean_e=float(me[i:j].mean()), sd_a=float(sa[i:j].mean()),
                 sd_e=float(se[i:j].mean()), shift_med=float(shift[i:j].median()), shift_max=float(shift[i:j].max()),
                 sdratio_med=float(ratio[i:j].median()))
        rows.append(r)
        print(f"{name:18s} {r['dim']:4d} {r['mean_a']:8.3f} {r['mean_e']:8.3f} {r['sd_a']:8.3f} {r['sd_e']:8.3f} {r['shift_med']:9.2f} {r['shift_max']:9.2f} {r['sdratio_med']:11.2f}")
    names = []
    for name, i, j in blocks(59, len(key), dv):
        lab = (dof_names if name.endswith(("dof_pos", "dof_vel")) else
               [f"{b}.{c}" for b in amp_local.HUMAN_MODEL_V5_KEY_BODIES for c in "xyz"] if name.endswith("key_pos") else list(range(j - i)))
        names += [f"{name}[{x}]" for x in lab]
    top = torch.argsort(shift, descending=True)[:10]
    print("largest mean shifts (expert SDs):", ", ".join(f"{names[k]} {float(shift[k]):.2f} (sd ratio {float(ratio[k]):.2f})" for k in top))
    ra, re_ = va.std(0), ve.std(0)
    print(f"velocity consistency: SD of dof_vel - (dof_pos_t - dof_pos_t-1) / dt, median over 59 DOFs (rad/s): agent {float(ra.median()):.3f}, "
          f"expert {float(re_.median()):.3f}; agent / expert median ratio {float((ra / re_.clamp_min(1e-6)).median()):.2f}")
    if a.json:
        a.json.write_text(json.dumps(dict(agent=ia, expert=ie, dof_vel=dv, heading_check=dict(agent=la, expert=le), blocks=rows,
                                          top=[(names[k], float(shift[k]), float(ratio[k])) for k in top],
                                          vel_residual_sd_median=dict(agent=float(ra.median()), expert=float(re_.median()))), indent=1) + "\n")


if __name__ == "__main__":
    main()
