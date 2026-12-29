"""Residual fine-tune specs (2026-12-26): which actor outputs may leave the frozen parent policy, by joint NAME, and their action indices.

Actor output (79) = 59 joint targets + J stiffness s + J feed-forward torque b, J = len(steering.vic_joints), in vic_joints order (vic_steering._split:
extra[:, :J] stiffness, extra[:, J:2J] feed-forward). The 59 joint targets are in the order the ACTION FUNCTION reads them: with the ws344 adapter
that is the OLD (human_model_v3.6) DOF order of its map file (old_dof_names), not the robot's dof_names; the two agree for the legs but not for the
trunk and arms. The names come from the configs; no index is written down here.

usage: resid_spec.py --resolved <run model folder>/resolved_configs.pt --spec kneeankle     stdout: the HC_RESID_WIDX value; stderr: the table
"""
import json
import pathlib

SPECS = {"kneeankle": {"L_Knee_y": 1.0, "R_Knee_y": 1.0, "L_Ankle_y": 1.0, "R_Ankle_y": 1.0, "L_Hip_y": 0.3, "R_Hip_y": 0.3},   # 0.3 = weight of the earlier arm-fix residual
         "hipkneeankle": {f"{s}_{j}_y": 1.0 for j in ("Hip", "Knee", "Ankle") for s in "LR"}}                                     # 2026-12-26 round 2: the hip is what must change
# 2026-12-27: + head and arms, joint targets only (they have no stiffness / torque output). Old-body names: Elbow_z = elbow flexion (the new Elbow_y), all three shoulder targets make its flexion.
UPPER_JOINTS = ("Neck_x", "Neck_y", "Neck_z", "Head_x", "Head_y", "Head_z", *(f"{s}_Shoulder_{a}" for s in "LR" for a in "xyz"), "L_Elbow_z", "R_Elbow_z")
SPECS["hipkneeankle_upper"] = {**SPECS["hipkneeankle"], **{j: 1.0 for j in UPPER_JOINTS}}
TRUNK_ROT = ("Torso_z", "Spine_z", "Chest_z")                             # 2026-12-28: + the trunk's rotation about the vertical (joint targets), same names and axes in both bodies
SPECS["hipkneeankle_upper_rot"] = {**SPECS["hipkneeankle_upper"], **{j: 1.0 for j in TRUNK_ROT}}
# 2026-12-29: + forearm and hand (joint targets), old-body names; Elbow_z = elbow flexion is in UPPER_JOINTS. upper_rot_hand = the same without any leg output: the legs stay the parent's.
HAND_JOINTS = tuple(f"{s}_{j}" for s in "LR" for j in ("Elbow_x", "Elbow_y", "Wrist_x", "Wrist_y", "Wrist_z"))
SPECS["hipkneeankle_upper_rot_hand"] = {**SPECS["hipkneeankle_upper_rot"], **{j: 1.0 for j in HAND_JOINTS}}
SPECS["upper_rot_hand"] = {j: 1.0 for j in UPPER_JOINTS + TRUNK_ROT + HAND_JOINTS}
# 2026-12-30: + every other leg, hip and trunk output, so that the task / AMP signal can move the whole body it sees: hip side and rotation, subtalar, toe, trunk lean forward and to the side.
# They are not in the head and arm signal. Still the parent's: L/R_Thorax (shoulder girdle) and L/R_Hand (fingers), 12 targets. Hip_x and Subtalar_x also have a stiffness and a torque output.
BODY_VIC = tuple(f"{s}_{j}" for s in "LR" for j in ("Hip_x", "Subtalar_x"))
BODY_TARGETS = (*(f"{s}_{j}" for s in "LR" for j in ("Hip_z", "Toe_y")), *(f"{b}_{a}" for b in ("Torso", "Spine", "Chest") for a in "xy"))
SPECS["body_hand"] = {**SPECS["hipkneeankle_upper_rot_hand"], **{j: 1.0 for j in BODY_VIC + BODY_TARGETS}}
TARGET_ONLY = UPPER_JOINTS + TRUNK_ROT + HAND_JOINTS + BODY_TARGETS        # no stiffness / torque output


def locate(path, sha256):
    """The file with this SHA-256: the recorded path or, on another server, the same <experiment>/<run>/models/<model>/<file> under $CKPT_ROOT."""
    import hashlib
    import os
    p = pathlib.Path(path)
    for c in (p, *((pathlib.Path(os.environ["CKPT_ROOT"]).joinpath(*p.parts[-n:]) for n in (5, 4)) if os.environ.get("CKPT_ROOT") else ())):
        if c.is_file() and hashlib.sha256(c.read_bytes()).hexdigest() == sha256:
            return str(c.resolve())
    raise SystemExit(f"REFUSED: no file with SHA-256 {sha256[:16]} at {path} or under CKPT_ROOT {os.environ.get('CKPT_ROOT')}")


def chain(parent):
    """[(file, sha256)] a residual parent stands on, top down, from its hc_residual.json (dict): base, then root ("f1,f2")."""
    fs = [parent["base"], *filter(None, (parent.get("root") or "").split(","))]
    hs = [parent["base_sha256"], *filter(None, (parent.get("root_sha256") or "").split(","))]
    if len(fs) != len(hs):
        raise SystemExit("REFUSED: hc_residual.json: files and SHA-256 differ in number")
    return [(locate(f, h), h) for f, h in zip(fs, hs)]


def output_names(env_cfg, robot_cfg):
    """Names of the 79 actor outputs: 'target L_Knee_y', 'stiffness L_Knee_y', 'torque L_Knee_y'."""
    fn, vic = env_cfg.action_config["fn"], list(env_cfg.control_components["steering"].vic_joints)
    dofs = list(robot_cfg.kinematic_info.dof_names)
    if fn.__name__ == "v36_workshop_pd_action":
        f = pathlib.Path(env_cfg.action_config["map_file"])
        f = f if f.is_file() else pathlib.Path(__file__).resolve().parents[1] / "data" / f.name          # a config written on another server or in another worktree
        m = json.loads(f.read_text())
        if list(m["new_dof_names"]) != dofs:
            raise SystemExit("REFUSED: robot DOF order differs from the adapter map")
        dofs = list(m["old_dof_names"])
    if len(set(dofs)) != len(dofs) or len(set(vic)) != len(vic):
        raise SystemExit("REFUSED: repeated joint names")
    return [f"target {j}" for j in dofs] + [f"stiffness {j}" for j in vic] + [f"torque {j}" for j in vic]


def table(env_cfg, robot_cfg, spec, num_out):
    """[(index, name, weight)] of the outputs with a weight > 0; every joint of the spec must have all three output kinds."""
    names = output_names(env_cfg, robot_cfg)
    if len(names) != num_out:
        raise SystemExit(f"REFUSED: {len(names)} named outputs, actor has {num_out}")
    return sorted((names.index(f"{kind} {j}"), f"{kind} {j}", w) for j, w in SPECS[spec].items() for kind in (("target",) if j in TARGET_ONLY else ("target", "stiffness", "torque")))


def widx(rows):
    return ",".join(f"{i}:{w:g}" for i, _, w in rows)


if __name__ == "__main__":
    import argparse
    import sys
    p = argparse.ArgumentParser(); p.add_argument("--resolved"); p.add_argument("--spec", choices=sorted(SPECS)); p.add_argument("--roots"); a = p.parse_args()
    if a.roots:                                                                      # 2026-12-27: HC_RESID_ROOT for a parent with this hc_residual.json
        print(",".join(f for f, _ in chain(json.loads(pathlib.Path(a.roots).read_text())))); sys.exit()
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))
    import torch
    c = torch.load(a.resolved, map_location="cpu", weights_only=False)
    rows = table(c["env"], c["robot"], a.spec, c["agent"].model.actor.num_out)
    for i, n, w in rows:
        print(f"[resid_spec] {i:2d}  {n:20s} {w:g}", file=sys.stderr)
    print(widx(rows))
