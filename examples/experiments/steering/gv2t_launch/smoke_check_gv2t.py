# 2026-12-29 RECIPE *_ha_fs_ks* / *_ha_fs_pk* -> [v50_kneestiff] line and scalars, pk: + [v50_postureaxes]; RESID=upper_rot_hand (legs frozen) -> the "[force_stream] skipped" line and no force signal;
# the force critic is in the checkpoint, with this run's terms, exactly when the force signal runs.
# 2026-12-26 RECIPE *_ef* -> [v50_effortcurve] line, effort_curve term, v50/effortcurve_* scalars (refused in the others); residual parent -> [hc_resid] line of its root.
# 2026-12-26 KEEP_STATE=1 (environment, as in gv2t_job.sh) -> the knee ramp blend is 1 from the first epoch on; RESID=<spec> -> [hc_resid] line, hc_residual.json, and the
# checkpoint is marked, the marks equal hc_residual.json and every trained output row moved; a checkpoint with marks in a run without RESID is refused.
# 2026-12-24 noangvel: RECIPE *noangvel* -> discriminator input 73 (= amp40 without the pelvis angular velocity of both frames).
# 2026-12-23 walkdisc: RECIPE *walkdisc* -> [amp_expert_speed] line at 0.3 m/s + discriminator/agent_{acc,logit}_{walk,stand}, agent_reward_walk (the other recipes
# must not have them).
# 2026-12-22 kneefix: RECIPE *gv2t_kneefix* -> every focus3 check + env/vic_kpass/* scalars, ramp blend rising from ~0; *kneefix_amp20* -> balance scalars with a
# share of 0.1-0.35, adv_norm/amp_mask_mean in (0, 1), input 79.
# 2026-12-22 focus3: RECIPE *gv2t_focus3* -> [v50_focus3] line, the four new terms, v50/focus3_* scalars, input 97; *focus3_ampbal* -> the adv_norm/balance_*
# scalars (the other recipes must not have them).
# 2026-12-21 LSGAN follow-ups: RECIPE *lsganlocal* -> discriminator input 293 (compact local obs); *_gv2t_all_lsgan* counts as all.
# 2026-12-21 copy in ProtoMotions gv2t_launch (portable kit) of human-plant-v2 e02 scripts/smoke_check_gv2t.py; RECIPE *_gv2t_all* counts as focus + noshift.
# 2026-12-21 e02 focus follow-ups: RECIPE *focus* -> [v50_focus] line + knee_landing_focus / head_focus / thorax_focus terms; *noshift* ->
# [ws344_shift] lines whose arm-shift multiplier decreases (other recipes: no [ws344_shift] line allowed).
# 2026-12-21 e02_teacher_v54_gv2_targets copy of e01 scripts/smoke_check_ws344.py: RECIPE *gv2t* counts as upper + frontal + ws groups (weight 0, still
# logged) + NEW sagittal ([v50_sagittal] line, sagittal_targets term); v50/sagittal_* scalars printed.
# 2026-12-21 e01_workshop_policy_v54_ft copy of e13 scripts/smoke_check_r2.py: RECIPE *ws344* counts as the wsref r2 recipe (same terms / lines).
# 2026-12-21 e13 r2 copy of scripts/smoke_check.py: RECIPE *wsref_r2* -> [v50_wsgroup] line + ws_arms / ws_trunk / ws_hipfoot terms instead of ws_pose_track.
# 2026-12-21 e13 copy of e10 scripts/smoke_check.py: RECIPE *wsref* -> [v50_wspose] line + ws_pose_track term, *upfr* counts as upper +
# frontal; the smoke checkpoint discriminator input must be 777 (26 bodies) and finite.
# 2026-12-20 e10 copy of e01 scripts/vic/smoke_check.py: + gait_symmetry term; RECIPE (env, exported by teacher_ft_vicab.sh) *upper* -> [v50_upper]
# line + upper_targets term, *frontal* -> [v50_frontal] line + frontal_targets term; the VIC schedule must stay at alpha 1, beta 0 (continuation).
# 2026-12-20 VIC copy (output/261220/e01 scripts/vic): + VIC checks (argv[3] = gain log npz): [vic_gain] / [vic] lines, PhysX stiffness
# read back = written gains, k_p spread over envs > 0 on the sagittal leg joints at the end, VIC rewards logged, actor 79 outputs in the
# smoke checkpoint, episode length / speed printed for comparison with the teacher smoke. Eval-hook block removed.
# 2026-12-17 human-plant-v2 e02 copy of e01 scripts/smoke_check.py (+ K10 capture-line check). Earlier header:
# 2026-12-16 human-plant-v2 e06 copy of human-controller 261216 e06_teacher_v52_consistency/scripts/smoke_check.py (eval hook path disabled).
"""Smoke result: finite losses, every new log line present, both stages' terms logged, fps, torque at the strength cap."""
import glob, math, re, sys, numpy as np
from tensorboard.backend.event_processing import event_accumulator as ea
S, L = sys.argv[1:3]; G = sys.argv[3] if len(sys.argv) > 3 else None; log = open(L, errors="replace").read(); bad = []
a = ea.EventAccumulator(sorted(glob.glob(S + "/**/events.out.tfevents*", recursive=True))[-1], size_guidance={ea.SCALARS: 0}); a.Reload(); T = a.Tags()["scalars"]; v = {t: np.array([x.value for x in a.Scalars(t)]) for t in T}
F3SCORES = [f"v50/focus3_{k}" for k in ("pushoff_focus", "upper3_focus", "impedance_focus", "frontal_shape")]
KCR = "_kc" in __import__("os").environ.get("RECIPE", ""); FXR = "_fx" in __import__("os").environ.get("RECIPE", "")   # 12-24 recipes with the knee curve term; 12-25 + force curve term
nan = [t for t in T if not np.isfinite(v[t]).all()]
if nan: bad.append(f"non-finite scalars {nan[:8]}")
import os; RC = os.environ.get("RECIPE", ""); UPL, FRL, WSL = "upper" in RC or "upfr" in RC or "gv2t" in RC, "frontal" in RC or "upfr" in RC or "gv2t" in RC, "wsref" in RC or "ws344" in RC or "gv2t" in RC   # e01: ws344 = wsref r2 terms
SAL = "gv2t" in RC; FOC, NOS = "focus" in RC or "gv2t_kneefix" in RC or "_gv2t_all" in RC, "noshift" in RC or "_gv2t_all" in RC; KNEE, A40 = "gv2t_kneefix" in RC, "gv2t_kneefix_amp40" in RC; A20 = "gv2t_kneefix_amp20" in RC or A40; FO3, BAL = "gv2t_focus3" in RC or KNEE, "gv2t_focus3_ampbal" in RC or A20   # kit: all / allnoamp = focus + shift ramp                                    # e02: sagittal; focus follow-ups
for line in ("[v50_speed] epoch", "[v50_gait] epoch", "[v50_posture] epoch", "[v50_sphere] epoch", "[reward_curriculum] epoch") + (("[v50_upper] epoch",) if UPL else ()) + (("[v50_frontal] epoch",) if FRL else ()) + (("[v50_wspose] epoch", "[v50_wsgroup] epoch", "[v50_wsdof] epoch") if WSL else ()) + (("[v50_sagittal] epoch",) if SAL else ()) + (("[v50_focus] epoch",) if FOC else ()) + (("[v50_focus3] epoch",) if FO3 else ()):
    n = log.count(line); print(f"{line!r}: {n} lines; last: " + (re.findall(re.escape(line) + r".*", log) or ["-"])[-1][:420]); bad += [] if n else [f"missing {line}"]
if KCR:
    n = log.count("[v50_kneecurve] epoch"); print("[v50_kneecurve]:", (re.findall(r"\[v50_kneecurve\].*", log) or ["-"])[-1][:300]); bad += [] if n else ["missing [v50_kneecurve]"]
    bad += [f"missing v50/kneecurve_{k}" for k in ("score", "absz_angle", "absz_moment", "loading_angle", "loading_moment") if not any(f"v50/kneecurve_{k}" in t for t in T)]
if FXR:
    n = log.count("[v50_forcecurve] epoch"); print("[v50_forcecurve]:", (re.findall(r"\[v50_forcecurve\].*", log) or ["-"])[-1][:300]); bad += [] if n else ["missing [v50_forcecurve]"]
    bad += [f"missing v50/forcecurve_{k}" for k in ("score", "absz", "braking", "push") if not any(f"v50/forcecurve_{k}" in t for t in T)]
elif "[v50_forcecurve]" in log: bad.append("[v50_forcecurve] lines in a recipe without the term")
n = log.count("[v50_rho] epoch"); print("[v50_rho]:", (re.findall(r"\[v50_rho\].*", log) or ["-"])[-1][:300])          # 12-31: only the recipes with a random step-rate ratio
if bool(n) != ("_rho" in RC): bad.append(f"[v50_rho]: {n} lines for {RC}")
if "_rho" in RC and not any(x.endswith("v50/rho_slope") for x in T): bad.append("missing v50/rho_slope")
CURVES = {t: ks for t, tag, ks in (("thorax", ("_tc4", "_tc2", "_tsw"), ("score", "absz_rot", "absz_tilt")), ("ankle", ("_ac4",), ("score", "absz_angle", "absz_moment", "pushoff_angle", "swing_angle")), ("effort", ("_ef",), ("score", "score_hip_moment", "score_hip_power", "score_ankle_power", "score_hip_work", "score_knee_work", "score_knee_absorption", "score_ankle_work", "hip_work", "knee_work", "knee_absorption", "ankle_work", "hip_positive_power", "ankle_positive_power", "hip_moment_10_30")), ("upper", ("_ha_",), ("score", "score_head_rotation", "score_shoulder_flexion", "score_elbow_flexion", "absz_head_rotation"))) if any(g in RC for g in tag)}   # 12-25; 12-27 upper
for t in ("thorax", "ankle", "effort", "upper"):
    n = log.count(f"[v50_{t}curve] epoch"); print(f"[v50_{t}curve]:", (re.findall(rf"\[v50_{t}curve\].*", log) or ["-"])[-1][:400])
    if bool(n) != (t in CURVES): bad.append(f"[v50_{t}curve]: {n} lines, term in the recipe: {t in CURVES}")
    bad += [f"missing v50/{t}curve_{k}" for k in CURVES.get(t, ()) if not any(f"v50/{t}curve_{k}" in x for x in T)]
for tag, lab, line, ks in (("_ha_fs_pk", "posture", "postureaxes", ("score", *(f"{x}_{y}" for x in ("score", "absz") for y in ("neck_forward", "neck_side", "arm_inward", "hand_twist", "hand_bend")), "deg_neck_forward", "deg_arm_inward_L", "deg_arm_inward_R", "deg_hand_twist_L", "deg_hand_twist_R")),
                           (("_ha_fs_pk", "_ha_fs_ks"), "kneestiff", "kneestiff", ("score", "outside", "k_0_5", "k_30_45", "k_95_100"))):   # 12-29
    on_ = any(g in RC for g in ((tag,) if isinstance(tag, str) else tag)); n = log.count(f"[v50_{line}] epoch"); print(f"[v50_{line}]:", (re.findall(rf"\[v50_{line}\].*", log) or ["-"])[-1][:400])
    if bool(n) != on_: bad.append(f"[v50_{line}]: {n} lines, term in the recipe: {on_}")
    if on_: bad += [f"missing v50/{lab}_{k}" for k in ks if not any(t.endswith(f"v50/{lab}_{k}") for t in T)]
FROZEN = "_ha_fs_" in RC and os.environ.get("RESID") == "upper_rot_hand"                       # 12-29: no output for the force signal to move
for tag, line in ((("_hd", "_ha_fs_pk_ua"), "[start_heading] reset of"), (("_ss20", "_sx20"), "[stand_start] reset of"), ("_sq", "[v50_stand] epoch")):                                 # 12-26 round 5 start options
    print(line, (re.findall(re.escape(line) + r".*", log) or ["-"])[0][:200]); bad += [] if (line in log) == any(g in RC for g in ((tag,) if isinstance(tag, str) else tag)) else [f"{line}: in log {line in log}, option in the recipe {tag}"]
if ("[split_stream] outputs" in log) != ("upper" in CURVES): bad.append("[split_stream] line and recipe differ")          # 12-27 separate head and arm signal
if "upper" in CURVES:
    print("[split_stream]:", (re.findall(r"\[split_stream\].*", log) or ["-"])[0][:300])
    for k in ("split_stream/on", "split_stream/critic_explained", "split_stream/reward_mean", "split_stream/advantage_std", "split_stream/value_mean", "split_stream/return_mean", "actor/upper_clip_frac", "losses/upper_critic_loss"):
        x = next((v[t] for t in T if t.endswith(k)), None); bad += [f"missing {k}"] if x is None else []
        if x is not None: print(f"  {k} first {x[0]:.4g} last {x[-1]:.4g}")
    g_ = lambda k: next((float(v[t][-1]) for t in T if t.endswith(k)), float("nan"))
    if g_("split_stream/on") != 1: bad.append("split stream never switched on")
    if not g_("split_stream/advantage_std") > 0 or not g_("actor/upper_clip_frac") > 0: bad.append("split stream: no advantage or no change of the head and arm outputs")
    UA = "_ha_fs_pk_ua" in RC                                                                 # 12-29 judge of neck, head and arms (..._ua_r1, ..._uaonly_r1)
    if ("[upper_style] judge of neck, head and arms" in log) != UA: bad.append("[upper_style] line and recipe differ")
    if UA:
        for x in re.findall(r"\[(?:upper_style|start_heading)\].*", log)[:4]: print(x[:300])
        for k in ("on", "reward_mean", "d_people", "d_policy", "acc_people", "acc_policy", "grad_sq", "corr_with_terms", "critic_explained"):
            x = next((v[t] for t in T if t.endswith("upper_style/" + k)), None); bad += [f"missing upper_style/{k}"] if x is None else []
            if x is not None: print(f"  upper_style/{k} first {x[0]:.4g} last {x[-1]:.4g}")
        if g_("upper_style/on") != 1 or not 0 < g_("upper_style/reward_mean") < 1 or not g_("upper_style/d_people") > g_("upper_style/d_policy"): bad.append("arm and neck judge: not on, or it does not tell people from the policy at all")
    for suf, tag, keys in (("_ua_rt_r1", "[trunk_stream] outputs", ("trunk_stream/on", "trunk_stream/advantage_std", "trunk_stream/critic_explained", "actor/trunk_loss")), ("_ts_wb_r1", "share of the judge in the signal of the other outputs 0.2", ("upper_style/main_on", "upper_style/corr_with_main", "upper_style/main_std_before", "upper_style/main_std_after"))):      # 12-30 round 2
        if (tag in log) != RC.endswith(suf): bad.append(f"{tag} line and recipe differ")
        if RC.endswith(suf):
            for k in keys:
                x = next((v[t] for t in T if t.endswith(k)), None); bad += [f"missing {k}"] if x is None else []
                if x is not None: print(f"  {k} first {x[0]:.4g} last {x[-1]:.4g}")
            if (g_(keys[0]) != 1): bad.append(f"{keys[0]}: not on")
            if suf == "_ts_wb_r1" and not 0.7 < g_("upper_style/corr_with_main") < 0.9999: bad.append("whole-body judge does not change (or replaces) the main advantage")
    if ("people's pelvis-chest turn x 0.55" in log) != ("_ua_ts" in RC): bad.append("people's trunk turn line and recipe differ")
    if ("[force_stream] skipped" in log) != FROZEN or (FROZEN and (any("force_stream/" in t or "force_critic" in t for t in T) or "[split_stream] every other output is frozen" not in log)): bad.append(f"[force_stream] skipped line / scalars and RESID {os.environ.get('RESID')} differ")
    if ("[force_stream] the other outputs" in log) != ("_ha_fs_" in RC and not FROZEN): bad.append("[force_stream] line and recipe differ")          # 12-28 force signal of the legs
    if FROZEN: print("[force_stream]", (re.findall(r"\[force_stream\].*", log) or ["-"])[0][:200])
    elif "_ha_fs_" in RC:
        for x in re.findall(r"\[force_stream\].*", log)[:4]: print("[force_stream]", x[:300])
        for k in ("on", "multiplier", "corr_with_main", "task_factor", "critic_explained", "reward_mean", "value_mean", "return_mean"):
            x = next((v[t] for t in T if t.endswith("force_stream/" + k)), None); bad += [f"missing force_stream/{k}"] if x is None else []
            if x is not None: print(f"  force_stream/{k} first {x[0]:.4g} last {x[-1]:.4g}")
        if g_("force_stream/on") != 1 or not g_("force_stream/multiplier") > 0 or not 0.3 < g_("force_stream/corr_with_main") < 0.9999: bad.append("force stream: not on, no size, or it does not change (or replaces) the main advantage")
        if not abs(g_("force_stream/value_mean") - g_("force_stream/return_mean")) < 0.5 * abs(g_("force_stream/return_mean")): bad.append("force stream: the critic's mean value is not near the mean return")
        if not any(t.endswith("losses/force_critic_loss") for t in T): bad.append("missing losses/force_critic_loss")
    if "_ha_fs_" in RC and "score_shoulder_abduction" not in "".join(T): bad.append("missing v50/uppercurve_score_shoulder_abduction")
    if not abs(g_("split_stream/value_mean") - g_("split_stream/return_mean")) < 0.5 * abs(g_("split_stream/return_mean")): bad.append("split stream: the critic's mean value is not near the mean return")
if "CUDA graph captured" not in log: bad.append("CUDA graph not captured")
if "short_range=True" not in log: bad.append("CUDA graph capture line without short_range=True (v5.4 K10 not active)")   # e02 v5.4 addition
need = ["vic_imp_prior", "vic_cocontraction", "heading_rew", "head_roll_stability", "head_angular_stability", "speed_tracking", "cadence_tracking", "cadence_phase_contact", "vic_upper_prior", "trunk_posture", "human_angles", "human_moments", "ground_force", "knee_landing", "step_width", "elbow_flexion", "posture_means", "gait_symmetry"] + (["upper_targets"] if UPL else []) + (["frontal_targets"] if FRL else []) + (["ws_arms", "ws_trunk", "ws_hipfoot"] if WSL else []) + (["sagittal_targets"] if SAL else []) + (["knee_landing_focus", "head_focus", "thorax_focus"] if FOC else []) + (["upper2_focus", "pushoff_focus", "upper3_focus", "impedance_focus", "frontal_shape"] if FO3 else [])
for n in need + (["knee_curve"] if KCR else []) + (["force_curve"] if FXR else []) + [f"{t}_curve" for t in CURVES] + (["knee_stiffness"] if "_ha_fs_pk" in RC or "_ha_fs_ks" in RC else []) + (["posture_axes"] if "_ha_fs_pk" in RC else []):
    k = f"env/raw_r/{n}_mean"
    if k in v: print(f"  raw {n:24s} first {v[k][0]:.3f} last {v[k][-1]:.3f}")
    else: bad.append(f"missing {k}")
for k in sorted(T):
    if re.search(r"fps|amp_region|v50/|reward_curriculum/|unnormalized_amp|episode_length|fallen|discriminator_termination|agent_acc|pos_acc", k): print(f"  {k} first {v[k][0]:.4g} last {v[k][-1]:.4g}")
BK = [f"adv_norm/balance_{k}" for k in ("gain", "task_robust_scale", "amp_robust_scale", "gain_capped", "amp_share")]            # 12-22 focus3
if FO3:
    nk = sum("v50/focus3_" in k for k in T); print(f"  focus3 scalars {nk}"); bad += [] if nk >= 20 else [f"only {nk} v50/focus3_* scalars"]
    for k in F3SCORES: bad += [] if any(k in t for t in T) else [f"missing {k}"]
    for k in ("adv_norm/task_stream_std", "adv_norm/amp_stream_std"): print(f"  {k} first {v[k][0]:.4g} last {v[k][-1]:.4g}")
if BAL:
    miss = [k for k in BK if k not in v]
    if miss: bad.append(f"missing {miss}")
    else:
        for k in BK: print(f"  {k} first {v[k][0]:.4g} last {v[k][-1]:.4g}")
        s_ = v["adv_norm/balance_amp_share"][len(v["adv_norm/balance_amp_share"]) // 2:]
        lo_, hi_ = (0.1, 0.35) if A20 and not A40 else (0.6, 0.95) if RC.endswith("_a80_r1") else (0.4, 0.8) if RC.endswith("_a60_r1") else (0.1, 0.45) if RC.endswith("_ts_wb_r1") else (0.2, 0.6)      # 12-30 more AMP
        if not lo_ < float(s_.mean()) < hi_: bad.append(f"AMP share of the advantage {float(s_.mean()):.3f} over the second half, expected {lo_}-{hi_}")
elif any(k in v for k in BK): bad.append("advantage balance scalars in a recipe without it")
MK = "adv_norm/amp_mask_mean"
if A20:
    if MK not in v or not (v[MK] >= 0).all() or not (v[MK] <= 1).all() or not 0 < float(v[MK].mean()) < 1: bad.append(f"standing mask {v.get(MK)}")
    else: print(f"  {MK} mean {v[MK].mean():.3f} min {v[MK].min():.3f} max {v[MK].max():.3f}")
elif MK in v: bad.append("standing mask in a recipe without it")
WDK = [f"discriminator/agent_{k}" for k in ("acc_walk", "acc_stand", "logit_walk", "logit_stand", "reward_walk")]              # 12-23 walkdisc
es = re.findall(r"\[amp_expert_speed\].*", log)
if "walkdisc" in RC:
    print(f"'[amp_expert_speed]': {len(es)} lines; {es[:1]}")
    if len(es) != 1 or ">= 0.3 m/s" not in es[0]: bad.append(f"expert speed sampler lines {es}")
    miss = [k for k in WDK if k not in v]
    if miss: bad.append(f"missing {miss}")
    for k in WDK:
        if k in v: print(f"  {k} first {v[k][0]:.4g} last {v[k][-1]:.4g}")
elif "_ha_fs_pk_ua" in RC:                                                                    # 12-29: the judge of neck, head and arms uses the same sampler (one line); the main judge must not be walk-only
    if len(es) != 1 or ">= 0.3 m/s" not in es[0] or any(k in v for k in WDK): bad.append(f"expert speed sampler of the arm and neck judge: lines {es}, walk-only keys {[k for k in WDK if k in v]}")
elif es or any(k in v for k in WDK): bad.append("walk-only discriminator output in a recipe without it")
KB = [t for t in T if "vic_kpass/" in t]
if KNEE:
    for t in sorted(KB): print(f"  {t} first {v[t][0]:.4g} last {v[t][-1]:.4g}")
    b_ = next((v[t] for t in KB if t.split("vic_kpass/")[1].startswith("blend")), None)
    if len(KB) < 5 or b_ is None: bad.append(f"vic_kpass scalars {KB}")
    elif os.environ.get("KEEP_STATE") == "1":
        if not (b_ == 1.0).all(): bad.append(f"knee ramp blend not 1 throughout although the parent's state is kept: {b_[0]} .. {b_[-1]}")
    elif not (b_[0] < 0.1 and b_[-1] > b_[0] and b_[-1] <= 1.0 and (np.diff(b_) >= -1e-6).all()): bad.append(f"knee ramp blend not rising from 0: {b_[0]} .. {b_[-1]}")
elif KB: bad.append("vic_kpass scalars in a recipe without the option")
sh = [float(x) for x in re.findall(r"\[ws344_shift\] calls \d+ env-steps \d+ arm-shift multiplier ([\d.]+)", log)]   # e02 focus follow-ups
print(f"'[ws344_shift]': {len(sh)} lines, multipliers {sh}")
if NOS and not (len(sh) >= 2 and sh[0] == 1.0 and all(b < a for a, b in zip(sh, sh[1:]))): bad.append(f"arm-shift multiplier not decreasing from 1: {sh}")
if not NOS and sh: bad.append("[ws344_shift] lines in a recipe without the schedule")
# ---- VIC (2026-12-20)
import json, torch
vg = re.findall(r"\[vic_gain\] epoch (\d+) (.*)", log)
print(f"'[vic_gain] epoch': {len(vg)} lines")
if not vg: bad.append("missing [vic_gain] lines")
else:
    for ep, rest in (vg[0], vg[len(vg) // 2], vg[-1]): print(f"  vic_gain epoch {ep}: {rest[:600]}")
    dk = [float(x) for x in re.findall(r"physx_max_abs_diff ([-\d.eE+]+)", vg[-1][1])]
    if not dk: bad.append("PhysX stiffness read back missing")
    elif dk[0] > 1e-3 * 150: bad.append(f"PhysX stiffness differs from the written gains by {dk[0]}")
vj = [json.loads(x) for x in re.findall(r"\[vic\] (\{.*\})", log)]
if vj and any((x["alpha"], x["beta"]) != (1.0, 0.0) for x in vj): bad.append("VIC schedule left alpha 1 / beta 0 in a continuation")
if vj: print("  [vic] first", {k: vj[0][k] for k in ("step", "alpha", "beta", "fall_rate", "fall_base", "held_steps")}, "last", {k: vj[-1][k] for k in ("step", "alpha", "beta", "fall_rate", "fall_base", "held_steps")})
else: bad.append("missing [vic] lines")
if G:
    z = np.load(G); kp = z["k_act"].astype(np.float64)                       # [T, N, J] PD stiffness written (k_act log column = k_p)
    joints = list(z["joints"]); T = len(kp); last = kp[int(0.8 * T):]
    sd = last.std(1).mean(0); print(f"  gain log: {T} control steps, {kp.shape[1]} envs; k_p spread over envs (mean over the last 20 %):", dict(zip(joints, np.round(sd, 3))))
    print("  k_p mean first step", dict(zip(joints, np.round(kp[0].mean(0), 2))), "last", dict(zip(joints, np.round(kp[-1].mean(0), 2))))
    sag = [i for i, j in enumerate(joints) if j[2:] in ("Hip_y", "Knee_y", "Ankle_y")]
    if not (sd[sag] > 1e-3).all(): bad.append("k_p does not vary over envs at the end of the smoke")
ck = sorted(glob.glob(S + "/models/*/last.ckpt"))
if ck:
    st = torch.load(ck[-1], map_location="cpu", weights_only=False); bad += ["no upper_critic in the checkpoint"] if ("upper" in CURVES) != ("upper_critic" in st) else []
    fk = ((st.get("force_critic") or {}).get("key") or {}).get("terms"); pn = "_ha_fs_pk" in RC                                                                        # 12-29
    if ("force_critic" in st) != ("_ha_fs_" in RC and not FROZEN) or (fk is not None and ("knee_stiffness" in fk) != (pn or "_ha_fs_ks" in RC)): bad.append(f"force critic in the checkpoint: {fk}")
    if "upper" in CURVES and "_ha_fs_" in RC and ("posture_axes" in st["upper_critic"]["key"]["terms"]) != pn: bad.append(f"head and arm critic in the checkpoint: {st['upper_critic']['key']}")
    if ("upper_style" in st) != ("_ha_fs_pk_ua" in RC): bad.append("arm and neck judge in the checkpoint and recipe differ")
    st = st["model"]
    no = st["_actor.mu.mlp.4.weight"].shape[0]; ls = st["_actor.logstd"]
    print(f"  checkpoint actor outputs {no}, log std 59-68 {sorted(set(ls[59:69].tolist()))} 69-78 {sorted(set(ls[69:79].tolist()))}, |w| rows 59-78 {float(st['_actor.mu.mlp.4.weight'][59:].abs().max()):.3g}")
    if no != 79: bad.append(f"actor outputs {no}")
    if os.environ.get("KEEP_STATE") == "1":
        for k in ("adv_norm/std_ema", "adv_norm/clamp_frac", "actor/update_skipped", "actor/clip_frac"):
            if k in v: print(f"  {k} first {v[k][0]:.4g} last {v[k][-1]:.4g}")
    rs = os.environ.get("RESID", ""); mk = "_actor.hc_resid_w_e6" in st; hl = re.findall(r"\[hc_resid\] base.*", log)
    if bool(rs) != mk or bool(rs) != bool(hl): bad.append(f"residual {rs or 'off'}: checkpoint marks {mk}, [hc_resid] lines {len(hl)}")
    elif rs:
        sc = json.load(open(glob.glob(S + "/models/*/hc_residual.json")[0])); print(" ", hl[0][:400])
        if bool(sc.get("root")) != ("base is itself a residual on" in log): bad.append("the parent's own residual: log and hc_residual.json differ")
        w_ = {i: x / 1e6 for i, x in enumerate(st["_actor.hc_resid_w_e6"].tolist()) if x}
        if w_ != {i: x for i, _, x in sc["weights"]} or bytes(st["_actor.hc_resid_base_sha"].tolist()).hex() != sc["base_sha256"]: bad.append(f"residual marks {w_} differ from hc_residual.json")
        bs = torch.load(sc["base"], map_location="cpu", weights_only=False)["model"]; d_ = (st["_actor.mu.mlp.4.weight"] - bs["_actor.mu.mlp.4.weight"]).abs().amax(1)
        print(f"  residual checkpoint: weights {w_}; largest change of the last layer, trained rows {float(d_[list(w_)].min()):.3g}..{float(d_[list(w_)].max()):.3g}")
        if not (d_[list(w_)] > 0).all(): bad.append("a trained output row did not change")
        gt = ":".join(f"{x / 1e6:g}" for x in st["_actor.hc_resid_gate_e6"].tolist()) if "_actor.hc_resid_gate_e6" in st else None      # 12-31
        print("  residual gate", gt)
        if gt != sc.get("gate") or bool(gt) != ("_ts_rho" in RC): bad.append(f"residual gate {gt}, hc_residual.json {sc.get('gate')}")
        if FROZEN:                                                                            # legs frozen: only rows of the last layer may have moved
            h_ = max(float((st[k] - bs[k]).abs().max()) for k in st if k.startswith("_actor.mu.") and k.endswith((".weight", ".bias")) and not k.startswith("_actor.mu.mlp.4."))
            print(f"  legs frozen: largest change of the actor's hidden layers {h_:.3g}"); bad += [f"hidden layers of the actor moved by {h_} although every other output is frozen"] if h_ != 0 else []
    if WSL:
        di = st["_discriminator.models.0.mlp.0.weight"].shape[1]; print(f"  checkpoint discriminator input {di}")
        want_di = 537 if "notwist" in RC else 73 if "noangvel" in RC else 79 if A20 else 97 if "chainamp_noarm" in RC or FO3 else 169 if "chainamp" in RC else 175 if "lsganlocalnv" in RC else 293 if "lsganlocal" in RC else 777   # kit: D 18 bodies; lsganlocal 2 x 146 + 1; nv 2 x 87 + 1; "chainamp_noarm" (also ..._noarm_gp20_r1, 12-22) tested before "chainamp"
        if di != want_di: bad.append(f"discriminator input {di}, expected {want_di}")
else: bad.append("no smoke checkpoint")
print("SMOKE", "FAILED " + "; ".join(bad) if bad else "PASSED"); sys.stdout.flush()
sys.exit(bool(bad))
