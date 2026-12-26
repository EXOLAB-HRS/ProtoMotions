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


def output_names(env_cfg, robot_cfg):
    """Names of the 79 actor outputs: 'target L_Knee_y', 'stiffness L_Knee_y', 'torque L_Knee_y'."""
    fn, vic = env_cfg.action_config["fn"], list(env_cfg.control_components["steering"].vic_joints)
    dofs = list(robot_cfg.kinematic_info.dof_names)
    if fn.__name__ == "v36_workshop_pd_action":
        m = json.loads(pathlib.Path(env_cfg.action_config["map_file"]).read_text())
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
    return sorted((names.index(f"{kind} {j}"), f"{kind} {j}", w) for j, w in SPECS[spec].items() for kind in ("target", "stiffness", "torque"))


def widx(rows):
    return ",".join(f"{i}:{w:g}" for i, _, w in rows)


if __name__ == "__main__":
    import argparse
    import sys
    p = argparse.ArgumentParser(); p.add_argument("--resolved", required=True); p.add_argument("--spec", required=True, choices=sorted(SPECS)); a = p.parse_args()
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))
    import torch
    c = torch.load(a.resolved, map_location="cpu", weights_only=False)
    rows = table(c["env"], c["robot"], a.spec, c["agent"].model.actor.num_out)
    for i, n, w in rows:
        print(f"[resid_spec] {i:2d}  {n:20s} {w:g}", file=sys.stderr)
    print(widx(rows))
