"""2026-12-30 round 2 (same file, Hangang): recipes ..._ua_rt_r1, ..._ua_ts_r1, ..._ua_ts_wb_r1 (AMPFIX2: what the two judges take for people / see, trunk rotation outputs with their own signal, stronger knee stiffness and side lean terms in the force signal).
2026-12-30 (same file, Hangang): recipes ..._ha_fs_pk_ua_a60_r1, ..._ua_nt_a60_r1, ..._ua_nt_a80_r1 (AMPUP_STEPS: larger AMP weight; nt = the arm and neck judge does not see the pelvis-chest rotation); --resid-continue finds the files of the parent's residual by SHA-256 on another server.
2026-12-29 (same file): recipes ..._ha_fs_pk_ua_r1 / ..._uaonly_r1 (UA_STEPS): a second judge for neck, head and arms (agent UpperStyleAMP) and reset_heading_from_spawn; both may also be steps from the parent.
2026-12-27 round 3 (same file): recipe ..._tr_kc8_ef8_fx16_r1 (WSTEP: force_curve 4.0 -> 16.0) and the run option --resid-continue (off by default; needs --resid and --keep-state): the
parent is a residual run and THIS run goes on training the same residual: the frozen base, its root and the weights are the parent's own (hc_residual.json, files checked by SHA-256), not the parent checkpoint.
2026-12-26 round 2 (same file): recipe ..._tr_kc8_ef8_r1 (NEWTERM: effort_curve 8.0, class ...ThoraxEffortVicSteering). --keep-state also accepts a parent several recipe steps back
(A3 = control of the control): every step between is a weight step or a new term, and the parent's configs may differ in exactly those. --resid also accepts a parent that is itself a
residual checkpoint: HC_RESID_ROOT = the file it stands on, from the parent's hc_residual.json (model.py: the frozen base is then the parent's whole policy).
2026-12-26 (same file): recipe ..._tsw_sx20_tr_kc8_r1 (WSTEP: knee_curve 8.0, knee_landing_focus 1.0) and two run options, both off by default:
--keep-state = continue the parent's training state instead of a fork that restarts it: the parent's own discriminator, all four optimizers, the advantage
  EMA (a fork starts it at 0 / 1: 99 % of the advantages clamped, ~100 epochs until it settles) and the motion weights are kept; epoch / transitions still start at 0. Needs the same AMP
  pack, the same discriminator input, a parent whose recipe is this recipe's control, a finished knee ramp; the parent's resolved configs may differ only in the recipe step.
--resid SPEC (resid_spec.py; needs --keep-state) = residual on the frozen --parent-ckpt: HC_RESID_* of the environment must be exactly the spec's; recorded in manifest.json and hc_residual.json.
2026-12-24 (same file): weight steps on M2 (= kl3_mom15): WSTEP names every such recipe, its control recipe and the reward weights it changes
(old, new). They count as KL3MOM15 in every other check; their whole config is compared with the control's and may differ in those weights only.
2026-12-24 (same file): gv2t_kneefix_amp40_kl3_mom15_r1 (KL3MOM15) = kl3 with human_moments 1.5 instead of 0.5; counts as KL3 and AMP40 elsewhere, but its
whole config is compared with kl3's (not amp40's).
2026-12-24 (same file): gv2t_kneefix_amp40_mom15_r1 (MOM15) = amp40 with human_moments 1.5 instead of 0.5; counts as AMP40 in every other check.
Its whole config, and from now on also kl3's, is compared with amp40's like walkdisc's.
2026-12-24 (same file): gv2t_kneefix_amp40_noangvel_r1 (NOANG) = amp40 whose discriminator does not see the pelvis angular velocity (input 73 instead of 79);
counts as AMP40 in every other check, and its whole config is compared with amp40's like walkdisc's.
2026-12-23 (same file): gv2t_kneefix_amp40_walkdisc_r1 (WALKDISC) = amp40 with amp_parameters.discriminator_mask_key amp_walk_mask and expert_min_speed 0.3
(counts as AMP40 in every other check). Its whole config is compared with amp40's: anything else that differs is refused. The two options are refused in
every other recipe.
2026-12-23 (same file): gv2t_kneefix_amp40_r1 (AMP40) = kneefix_amp20 with task / AMP 0.6 / 0.4; gv2t_kneefix_amp40_kl3_r1 (KL3) = amp40 with knee_landing_focus 3.0.
Both count as AMP20 (= the kneefix recipes with a balanced, masked AMP and a head-less fresh discriminator) in every other check.
2026-12-22 kneefix follow-ups (same file): recipes gv2t_kneefix_r1 and gv2t_kneefix_amp20_r1 (KNEE_RECIPE; every focus3 check applies) + the VIC
option v4_kpass_min_angle_deg {"Knee_y": 5} with a 3200-step ramp (refused in every other recipe). amp20 (AMP20) also: advantage_stream_balance on,
task / AMP 0.8 / 0.2, advantage_mask_key amp_walk_mask (observation present, read by no network), discriminator chain Pelvis->Chest, key bodies
L/R_Ankle, input 79, started FRESH; the parent must be a 97-input run for both.
2026-12-22 focus3 follow-ups (same file): recipes gv2t_focus3_r1 and gv2t_focus3_ampbal_r1 (FOCUS3_RECIPE; both count as NOARM_GP20 / NOARM_RECIPE /
CHAIN_RECIPE: AMASS, LSGAN, grad penalty 20, input 97) + the terms pushoff_focus 1.5 / upper3_focus 1.5 / impedance_focus 1.0 / frontal_shape 1.0
(protected), target file HC_FOCUS3_TARGETS (SHA pinned), steering class of human_target_focus3.py. The discriminator is KEPT from the parent (recipe
FRESH_DISCRIMINATOR False): the parent's discriminator must have 97 inputs and the parent's AMP pack must be AMASS (checked in check mode too).
advantage_stream_balance must be on in ampbal only. Mode init = the train path up to the forked checkpoint, without starting the training.
2026-12-22 gp20 follow-up (same file): recipe gv2t_focus2_chainamp_noarm_gp20_r1 = noarm with discriminator_grad_penalty 20 (NOARM_GP20,
counts as NOARM_RECIPE and CHAIN_RECIPE; F3 wants grad penalty 20, all else as noarm; exact endswith, so no confusion with noarm_r1 / chainamp_r1).
2026-12-22 noarm follow-up (same file): recipe gv2t_focus2_chainamp_noarm_r1 counts as a chain recipe (NOARM_RECIPE): chain pairs
Pelvis->Chest, Chest->Head; 45 DOFs out (27 of chainamp + 18 L/R Elbow / Wrist / Hand); key bodies Head, L/R_Ankle; input 2 x 48 + 1 = 97.
2026-12-22 follow-ups (same file, old recipes unchanged): recipes gv2t_focus2_chainamp_r1 (CHAIN: focus_r1 + upper2_focus 1.0 +
AMASS + fresh LSGAN discriminator (grad penalty 5, lr 2.5e-5, logit wd 0.05) + disc_local_obs without joint velocities with the chain
option: 27 trunk / neck / head / clavicle / shoulder DOFs out, 4 chain rotations in, input 2 x 84 + 1 = 169) and gv2t_focus2_noamp_r1
(focus_r1 + upper2_focus 1.0, AMP reward weight 0, task 0.6). Checks: upper2_focus weight / protected / steering focus_extra_terms
only in these two; chain ids = amp_local.chain_option_ids for the env and the expert; task / AMP 0.6 / 0.0 for noamp.
2026-12-21 review follow-up (same file): KIND lsganlocalnv (gv2t_all_lsganlocalnv_r1, disc_local_obs without joint velocities,
input 2 x 87 + 1 = 175); lsgan recipes' grad penalty 5 (was 10); every recipe: discriminator_reward_threshold < 0 and
discriminator_max_cumulative_bad_transitions >= 2**20 (style-reward termination off), printed.
2026-12-21 LSGAN follow-ups (same file): recipes gv2t_all_lsgan_r1 (KIND lsgan) and gv2t_all_lsganlocal_r1 (KIND lsganlocal) count as
"all" (F1 / F2 / F5 checks, AMASS, fresh discriminator); checks: amp_parameters.discriminator_loss lsgan (others bce), F3 = grad penalty
10 / lr 2.5e-5 / logit wd 0.05, task 0.6 / AMP 0.4 (every recipe), discriminator input = 777 (lsgan) or the compact local observation
disc_local_obs 2 x 146 + cadence 1 = 293 (lsganlocal: same function / key bodies / frames for the env and the expert reference).
2026-12-21 portable launcher of the gv2t follow-up fine-tunes (ProtoMotions examples/experiments/steering/gv2t_launch; copy of
human-plant-v2 output/261221/e02_teacher_v54_gv2_targets/scripts/teacher_v54p_gv2t.py). Changes only:
- no host path: every input comes from the environment (gv2t_launch/data.env on top of the site env): the v4.2 command reference
  check json is HC_V42_CHECK_JSON (SHA-pinned like every other input);
- --parent-ckpt: the parent model dir is the checkpoint's own directory (its name must equal the parent manifest's model dir name,
  so a run copied to another server with an absolute "model" path in its manifest still matches);
- recipes accepted: gv2t_focus_r1, gv2t_focus_noshift_r1 (+ _amass), gv2t_all_r1, gv2t_allnoamp_r1 only; checks F1 focus terms,
  F2 arm-shift schedule (15M env steps: noshift / all / allnoamp), F5 linear slopes (all / allnoamp: split_score_linear_mix 0.5,
  span 8; head_angular_stability linear_mix 0.5, span 8; others none), F3 ampfix (gv2t_all_r1: grad penalty 20, discriminator lr
  2.5e-5, logit weight decay 0.05; others 5 / 1e-4 / 0.01);
- discriminator FRESH when the AMP pack differs from the parent's OR the recipe sets FRESH_DISCRIMINATOR (all / allnoamp); the
  forked checkpoint's discriminator optimizer lr is set to the recipe's (saved param_groups would keep the parent's 1e-4).
Text of the e02 launcher follows.
2026-12-21 e02_teacher_v54_gv2_targets (output/261221) copy of e01 scripts/teacher_v54p_ws344.py for the GV2T fine-tunes of
the ws344 run (ft-ws344armsym1-to-v54-r1-s3202) from its epoch_1071.ckpt. Changes only:
- recipes mlp_human_model_v5_tc_walk33_v54_ft_gv2t_r1 (AMP = workshop pack) and ..._gv2t_amass_r1 (AMP = AMASS pack); steering
  HumanTargetWsGroupUpperFrontalSagittalVicSteering (protomotions/envs/control/human_target_sagittal.py); checks: ws_arms / ws_trunk
  / ws_hipfoot weight 0 (still configured), upper_targets 2.6 / frontal_targets 1.2 / sagittal_targets 2.2 (form, SHA, protected),
  their sum >= the ws weight they replace (6.0); V50_MOTION must contain the recipe's MOTION_TAG.
- parent = --parent-run (the finished ws344 run) + --parent-ckpt (its epoch_NNN.ckpt; env state = the env_*.ckpt of that run):
  forked like e13 (epoch / transitions 0, optimizer moments cleared, learning rates as saved, adaptive lr state dropped);
  discriminator KEPT when the AMP pack is the parent's (gv2t_r1), started FRESH (seeded torch default init, obs normaliser
  reset; input 777 unchanged) when the pack differs (gv2t_amass_r1). No --init / zero-shot / warm-up.
- --ckpt-every N epochs (default 50).
- 2026-12-21 focus follow-ups (same file, old recipes unchanged): recipes ..._gv2t_focus_r1 / ..._gv2t_focus_noshift_r1 (+ _amass
  variants); steering HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering (protomotions/envs/control/human_target_focus.py);
  checks: focus terms knee_landing_focus 1.0 / head_focus 1.0 / thorax_focus 0.6 protected, focus span 8 / mix 0.5; adapter option
  ws_arm_shift_scale_schedule = 15M (noshift) or absent; the gv2t recipes must have neither. The parent may be a gv2t run
  (--parent-run + --parent-ckpt epoch_NNN.ckpt of that run, chosen after evaluation).
Text of the e01 ws344 launcher follows.
2026-12-21 e01_workshop_policy_v54_ft (output/261221) copy of e13 scripts/teacher_v54p_wsref_r2.py for the WS344 continuation
(workshop policy armsym1 weights on human_model_v5.4). Changes only:
- recipes mlp_human_model_v5_tc_walk33_v54_ft_ws344_r1 (adapter) and ..._ws344_noadapt_r1 (zero-shot control), same steering class
  and every recipe check of r2; extra checks: actor 2048-1024, adapter action fn / obs funcs (or the native ones for noadapt).
- no parent fork: --init FILE = the prepared initial checkpoint (scripts/build_ws344_init.py; SHA printed and recorded), env state
  from --parent-run (the finished A+B run: curriculum stage 2, VIC alpha 1 / beta 0, motion weights emptied as in e13).
- --zero-shot: policy frozen (actor lr 0 in the init checkpoint optimizer AND the config, adaptive lr off) = the initial policy rolled
  out in the training env (mapping check / critic + discriminator warm-up); warm_to_init.py checks that the actor did not change.
Text of the e13 r2 launcher follows.
2026-12-21 e13 r2 copy of scripts/teacher_v54p_wsref.py (r1 launcher, not edited; jobs 10376 / 10377 use it). Changes only:
- recipe mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r2 only; steering HumanTargetWsPoseGroupSymVicSteering
  (protomotions/envs/control/human_target_wsref_r2.py); checks: no ws_pose_track; ws_arms / ws_trunk / ws_hipfoot weights 3 / 2 / 1,
  c 45 / 10 / 17, groups partition the recipe's 39 WS_DOFS, protected, pose share >= 40 %; human_moments 0.5, ground_force 0.4.
- --parent-ckpt FILE (option): start from a checkpoint of a RUNNING whole-body ws run (e.g. r1's epoch_NNN.ckpt), env state =
  the env_*.ckpt next to it; the parent run's manifest need not be completed; its discriminator (input 777) is KEPT, not reset.
  Without --parent-ckpt the parent is a finished A + B run exactly as in r1 (fresh discriminator).
Text of the r1 launcher follows.
2026-12-21 e13 copy (output/261220/e13_workshop_motion_reference) of e10 scripts/teacher_v54p_vicab.py for the workshop-reference
continuations of run A+B: recipes mlp_human_model_v5_tc_walk33_v54_ft_vicab_wsref_r1 (WS) and ..._wsref_upfr_r1 (WSUF) only; steering
classes of protomotions/envs/control/human_target_wsref.py; pins: motion / labels / AMP cells = the e13 workshop pack files (env), +
HC_WS_TABLE (phase table); ws_pose_track checked (weight 4.0, protected, floor / mix / span, DOF list = recipe, no human_angles DOF);
discriminator = all 26 bodies; fork: actor, critic, disc critic and normalisers from the parent, the DISCRIMINATOR starts fresh
(input 537 -> 777: torch default init of every _discriminator.* parameter, seeded, obs normaliser mean 0 / var 1 / count 1; its
optimizer state is cleared like the others). Text of the e10 copy follows.
2026-12-20 e10 copy (output/261220/e10_teacher_v54_gap_runs) of e01 scripts/vic/teacher_v54p_vic.py for the continuations of run A+B.
Changes: only the recipes mlp_human_model_v5_tc_walk33_v54_ft_vicab_{upper,frontal,upperfrontal}_r1 (VU / VF / VUF); steering classes
of protomotions/envs/control/human_target_vicgap.py; the recipe's VIC dict = A+B's with the schedule ended (alpha_init 1, beta_init 0,
schedule False: already in VIC_EXPECTED_DIFF); pins HC_UPPER_TARGETS (VU, VUF) and HC_FRONTAL_TARGETS (VF, VUF); upper_targets 1.6 and
frontal_targets 1.6 checked (form, SHA, protected); parent = a finished VIC run with 79 actor outputs and an env state whose
vic_schedule is alpha 1, beta 0: the parent checkpoint is forked WITHOUT the 59 -> 79 extension (forward check: same outputs).
Text of the e01 VIC copy follows.
2026-12-20 VIC copy (runs B and A+B) of scripts/teacher_v54p.py (run A launcher, not edited). Changes, VIC recipes only:
- recipes mlp_human_model_v5_tc_walk33_v54_ft_vic_r1 (B) and mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1 (A+B) accepted;
  the posture / symmetry weights of A+B are A's (1.6 / 0.3), of B the teacher's (0.8 / none).
- check: the steering is HumanTargetVicSteering(Config) (B) or HumanTargetSymVicSteering(Config) (A+B) with the recipe's VIC dict;
  every VIC field the recipe takes from the v4.2 VIC teacher equals that run's value; the remaining VIC fields that differ from
  the v4.2 run are listed (VIC_EXPECTED_DIFF) and nothing else may differ; VIC rewards and weights; actor outputs 79 with the s log
  std slice; the v4.2 command comparison runs over the teacher (non-VIC) fields only, as before.
- fork (59 -> 79 actor outputs): extend_actor_outputs of human-controller teacher_followup.py (20 rows with zero weights and
  biases, log std of the new rows = parent mean, then outputs 59-68 = -1.2 as U_LOGSTD); verified by a forward pass: the first
  59 means equal the parent's, the 20 new ones are 0. Critic, discriminator and their normalisers are the parent's.
Text of the run A copy follows.
2026-12-20 copy for output/261220/e01_teacher_v54_posture_vic (run A, recipe v54_ft_posesym_r1): posture_means weight 1.6 and
gait_symmetry 0.3 accepted for that recipe only; everything else unchanged.
v5.4 body copy (2026-12-17, human-plant-v2 output/261217/e02_hm54_knee_short_range) of e01 scripts/teacher_v53p.py: robot
human_model_v5_4, recipe names v54_scratch_r2 / r3, USD pin = the v5.3 USD file (v5.4 uses it unchanged), K10 short-range damper
printed and required on both knees (and K7 still required); flow unchanged. Text of the v5.3 copy follows.
v5.3 body copy (2026-12-16, human-plant-v2 e06_val_strengthen_hm53) of human-controller 261216 e06_teacher_v52_consistency
scripts/teacher_v52p.py: robot human_model_v5_3, USD path v5.3, recipe names v53_scratch_r2 / r3, K7 command_lag_s printed and
required; flow unchanged. Text of the v5.2 copy follows.
v5.2 body copy (2026-12-16, e06) of e05 teacher_v51p.py: robot, USD pin and the two recipe names (v52_scratch_r2 / r3) changed only.
v5.1 posture runs (2026-12-16): copy of e03 teacher_v51.py with --recipe, --experiment and an optional --parent-run (continuation:
the parent's last.ckpt is forked as in e01_teacher_v50_elbow teacher_v50ft.py: epoch / transitions 0, optimizer moments reset, env state
with the curriculum at stage 2). Both recipes add the posture term (posture_means 0.8); the check refuses anything else.
Check / train entry of the v5.0 teacher (the v5.0 body has no a7-based frozen robot to compare with, so teacher_followup.py is
not used). check: verify input SHAs, build the config on CPU, compare the commands with the v4.2 run, print every term and weight.
train: same check, then protomotions/train_agent.py with the same command form as teacher_followup.py; manifest.json = status."""
import argparse, copy, dataclasses, hashlib, json, os, pathlib, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("mode", choices=["check", "init", "train"]); p.add_argument("--envs", type=int, default=2048); p.add_argument("--batch", type=int, default=8192)
p.add_argument("--steps", type=int, default=300_000_000); p.add_argument("--seed", type=int, required=True); p.add_argument("--output", type=pathlib.Path); p.add_argument("--json", type=pathlib.Path); p.add_argument("--ckpt-frac", type=float, default=0.1)
p.add_argument("--recipe", required=True); p.add_argument("--experiment", required=True); p.add_argument("--parent-run", type=pathlib.Path); p.add_argument("--parent-ckpt", type=pathlib.Path); p.add_argument("--ckpt-every", type=int, default=50)
p.add_argument("--keep-state", action="store_true"); p.add_argument("--resid"); p.add_argument("--resid-continue", action="store_true")   # 2026-12-26, 12-27
a = p.parse_args(); E = os.environ; PM = pathlib.Path(E["V50_PM"]); NAME = a.recipe; EXP = a.experiment
sys.path.insert(0, str(PM)); sha = lambda f: hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
A = PM / "protomotions/robot_configs/human_model/human_model_v5_3/assets"
pins = {"motion": (E["V50_MOTION"], E["V50_MOTION_SHA"]), "labels": (E["HC_V50_LABELS"], E["V50_LABELS_SHA"]), "targets": (E["HC_V50_TARGETS"], E["HC_V50_TARGETS_SHA"]), "amp_cells": (E["HC_V50_AMP_CELLS"], E["V50_AMP_CELLS_SHA"]), "usd": (A / "human_model_v5_3.usda", E["V50_USD_SHA"])}   # v5.4 MODEL assets = this file
UP = FR = SA = True                                                                    # e02: upper + frontal + sagittal
pins["ws_table"] = (E["HC_WS_TABLE"], E["HC_WS_TABLE_SHA"])
if UP: pins["upper_targets"] = (E["HC_UPPER_TARGETS"], E["HC_UPPER_TARGETS_SHA"])
if FR: pins["frontal_targets"] = (E["HC_FRONTAL_TARGETS"], E["HC_FRONTAL_TARGETS_SHA"])
if SA: pins["sagittal_targets"] = (E["HC_SAGITTAL_TARGETS"], E["HC_SAGITTAL_TARGETS_SHA"])
if a.recipe.endswith(("_gv2t_focus3_r1", "_gv2t_focus3_ampbal_r1", "_gv2t_kneefix_r1", "_gv2t_kneefix_amp20_r1", "_gv2t_kneefix_amp40_r1", "_gv2t_kneefix_amp40_kl3_r1", "_gv2t_kneefix_amp40_walkdisc_r1", "_gv2t_kneefix_amp40_noangvel_r1", "_gv2t_kneefix_amp40_mom15_r1", "_gv2t_kneefix_amp40_kl3_mom15_r1", "_gv2t_kneefix_amp40_m2_po45_r1", "_gv2t_kneefix_amp40_m2_po45_ang30_up30_r1", "_gv2t_kneefix_amp40_m2_kc4_r1", "_gv2t_kneefix_amp40_m2_po45_kc4_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_r1", "_gv2t_kneefix_amp40_m2_po45_kc4_fx4_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_ac4_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_ac4_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc2_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_tsw_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq_tsw_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_kc6_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_tsw_kc6_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fx32_ef16_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fx8_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_ks_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_uaonly_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_a60_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_nt_a60_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_nt_a80_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_rt_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_r1", "_gv2t_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_wb_r1")): pins["focus3_targets"] = (E["HC_FOCUS3_TARGETS"], E["HC_FOCUS3_TARGETS_SHA"])   # 12-22
pins["v42_check"] = (E["HC_V42_CHECK_JSON"], E["HC_V42_CHECK_JSON_SHA"])                 # portable launcher
for k, (f, want) in pins.items():
    if sha(f) != want: raise SystemExit(f"REFUSED: {k} {f} SHA {sha(f)[:16]} != {want[:16]}")
pman, pck, penv = {}, None, []
if a.parent_run:                                                        # parent: a finished v5.1 scratch run
    pmf = a.parent_run / "manifest.json"; pman = json.loads(pmf.read_text()) if pmf.is_file() else {"status": "not started"}
    if "model" not in pman: raise SystemExit(f"REFUSED: parent manifest {pmf} has no 'model' entry (status {pman.get('status')}): not a launcher run folder")
    pmodel = pathlib.Path(pman["model"]); pck = pmodel / "last.ckpt"; penv = sorted(pmodel.glob("env_*.ckpt"))
    parent_done = pman.get("status") == "completed" and pck.is_file() and pman.get("checkpoint_sha256") == sha(pck)
    if a.parent_ckpt:                                                   # r2 option: a checkpoint of a running ws run (immutable epoch_*.ckpt preferred)
        pck = a.parent_ckpt.resolve(); penv = sorted(pck.parent.glob("env_*.ckpt"))
        if pmodel.name != pck.parent.name: raise SystemExit(f"REFUSED: --parent-ckpt {pck} is not in the parent run's model dir {pmodel}")
        pman = dict(pman, checkpoint_sha256=sha(pck), parent_checkpoint=str(pck), parent_status_at_fork=pman.get("status")); parent_done = pck.is_file()
    print(f"parent {a.parent_run.name}: status {pman.get('status')}, checkpoint {pck.name}, ok {parent_done}, env state {[x.name for x in penv]}")
    if not (parent_done and len(penv) == 1): raise SystemExit("REFUSED: parent run not completed (manifest status / checkpoint SHA / one env_*.ckpt)")
    import torch as _t                                                     # e10: parent = finished VIC run (79 outputs, schedule ended), also in check mode
    _pm = _t.load(pck, map_location="cpu", weights_only=False)["model"]; _ev = _t.load(penv[0], map_location="cpu", weights_only=False)
    _vs = (_ev.get("vic_schedule") or {}).get("steering") or {}
    print(f"parent actor outputs {_pm['_actor.mu.mlp.4.weight'].shape[0]}, env vic_schedule {_vs}, curriculum {_ev.get('reward_curriculum', {}).get('stage')}")
    if _pm["_actor.mu.mlp.4.weight"].shape[0] != 79 or (_vs.get("alpha"), _vs.get("beta")) != (1.0, 0.0): raise SystemExit("REFUSED: parent is not a finished VIC run (79 outputs, alpha 1, beta 0)")
    PARENT_DISC_IN = int(_pm["_discriminator.models.0.mlp.0.weight"].shape[1]); print("parent discriminator input", PARENT_DISC_IN)
    PARENT_RESID = None                                                     # 2026-12-26: a residual parent needs --resid, and the file it stands on
    if any(k.startswith("_actor.hc_resid_") for k in _pm):
        if not a.resid: raise SystemExit("REFUSED: the parent checkpoint is a residual checkpoint (its actor alone is not its policy): only with --resid")
        PARENT_RESID = json.loads((pck.parent / "hc_residual.json").read_text())
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import resid_spec as _rs                 # 2026-12-27: the files the parent stands on, top down, each found by SHA-256
        PARENT_CHAIN = _rs.chain(PARENT_RESID)
        PARENT_RESID["base"] = PARENT_CHAIN[0][0]                              # 12-30: also for --resid-continue, so that it works on another server
        if a.resid_continue and PARENT_RESID.get("root"): PARENT_RESID["root"] = ",".join(f for f, _ in PARENT_CHAIN[1:])
        if bytes(_pm["_actor.hc_resid_base_sha"].tolist()).hex() != PARENT_RESID["base_sha256"] or sha(PARENT_RESID["base"]) != PARENT_RESID["base_sha256"] or {i: x / 1e6 for i, x in enumerate(_pm["_actor.hc_resid_w_e6"].tolist()) if x} != {i: x for i, _, x in PARENT_RESID["weights"]}: raise SystemExit("REFUSED: the parent checkpoint's residual marks, its hc_residual.json and the base file do not agree")
    PARENT_KPASS = _vs.get("kpass_min_angle_steps")
    del _pm, _ev
if (a.keep_state or a.resid) and not (a.parent_run and a.parent_ckpt): raise SystemExit("REFUSED: --keep-state / --resid need --parent-run and --parent-ckpt")
if a.resid and not a.keep_state: raise SystemExit("REFUSED: --resid needs --keep-state")
if a.resid_continue:                                                                 # 2026-12-27: same residual as the parent's (spec, base, root); the parent block above has checked the marks and the base file
    if not (a.resid and PARENT_RESID): raise SystemExit("REFUSED: --resid-continue needs --resid and a parent that is a residual checkpoint")
    if a.resid != PARENT_RESID["spec"]: raise SystemExit(f"REFUSED: --resid-continue: the parent's residual is {PARENT_RESID['spec']}, not {a.resid}")
    # the root file(s) were checked by SHA-256 in resid_spec.chain above
if not a.resid and any(k.startswith("HC_RESID") for k in E): raise SystemExit("REFUSED: HC_RESID_* is set without --resid")
import importlib, torch
from protomotions.utils.config_builder import build_standard_configs
m = importlib.import_module("examples.experiments.steering." + NAME)
ca = argparse.Namespace(robot_name="human_model_v5_4", simulator="isaaclab", headless=True, num_envs=a.envs, batch_size=a.batch, training_max_steps=a.steps, experiment_name=str(a.output or EXP), motion_file=E["V50_MOTION"])
cfg = build_standard_configs(ca, m.terrain_config, m.scene_lib_config, m.motion_lib_config, m.env_config, m.configure_robot_and_simulator, m.agent_config)
env, ag, rob = cfg["env"], cfg["agent"], cfg["robot"]; s = dataclasses.asdict(env.control_components["steering"]); w = {k: v.static_params["weight"] for k, v in env.reward_components.items()}; cur = dataclasses.asdict(env.reward_curriculum)
v42 = json.load(open(E["HC_V42_CHECK_JSON"]))["steering"]                 # portable: SHA-pinned in pins (v42_check)
norm = lambda x: json.loads(json.dumps(x)); same_not = {"_target_", "max_stride_s", "max_pct", "foot_contact_heights", "stance_heights", "cadence_missing_grace_s", "body_mass", "v4_moment_source"}
diff = {k: (v42[k], norm(s[k])) for k in s if k in v42 and k not in same_not and v42[k] != norm(s[k])}
VIC_NAMES = {f"mlp_human_model_v5_tc_walk33_v54_ft_gv2t_{v}_r1": "HumanTargetWsGroupUpperFrontalSagittalFocusVicSteering" for v in ("focus", "focus_amass", "focus_noshift", "focus_noshift_amass", "all", "allnoamp", "allnotwist", "all_lsgan", "all_lsganlocal", "all_lsganlocalnv", "focus2_chainamp", "focus2_chainamp_noarm", "focus2_chainamp_noarm_gp20", "focus2_noamp")}   # portable launcher: follow-ups only
WSTEP = {"m2_po45": ("kl3_mom15", {"pushoff_focus": (1.5, 4.5)}),                       # 12-24 weight steps on M2: recipe -> (control, {reward term: (control's weight, new)})
         "m2_po45_ang30_up30": ("m2_po45", {"human_angles": (1.5, 3.0), "upper3_focus": (1.5, 3.0)}),
         "m2_kc4": ("kl3_mom15", {}), "m2_po45_kc4": ("m2_po45", {}), "m2_kc4_fx4": ("m2_kc4", {}), "m2_po45_kc4_fx4": ("m2_po45_kc4", {}),
         "m2_kc4_fx4_mom30_up30_th18": ("m2_kc4_fx4", {"human_moments": (1.5, 3.0), "thorax_focus": (0.6, 1.8), "upper3_focus": (1.5, 3.0)}),
         "m2_kc4_fx4_mom30_up30_th18_tc4": ("m2_kc4_fx4_mom30_up30_th18", {}), "m2_kc4_fx4_mom30_up30_th18_ac4": ("m2_kc4_fx4_mom30_up30_th18", {}),
         "m2_kc4_fx4_mom30_up30_th18_tc4_ac4": ("m2_kc4_fx4_mom30_up30_th18_tc4", {}), "m2_kc4_fx4_mom30_up30_th18_tc2": ("m2_kc4_fx4_mom30_up30_th18", {}),
         "m2_kc4_fx4_mom30_up30_th18_hd": ("m2_kc4_fx4_mom30_up30_th18", {}), "m2_kc4_fx4_mom30_up30_th18_hd_ss20": ("m2_kc4_fx4_mom30_up30_th18_hd", {}), "m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq": ("m2_kc4_fx4_mom30_up30_th18_hd_ss20", {}),
         **{f"m2_kc4_fx4_mom30_up30_th18{x}_tsw": (f"m2_kc4_fx4_mom30_up30_th18{x}", {"thorax_focus": (1.8, 0.1), "upper3_focus": (3.0, 1.5)}) for x in ("", "_hd", "_hd_ss20_sq")},   # 12-26 round 6: thorax curve instead of the thorax range terms, same sum
         **{f"m2_kc4_fx4_mom30_up30_th18{x}_tsw_kc6": (f"m2_kc4_fx4_mom30_up30_th18{x}_tsw", {"knee_curve": (4.0, 6.0), "knee_landing_focus": (3.0, 1.0)}) for x in ("", "_hd")},   # 12-26 round 6: knee curve instead of the knee numbers per stride, same sum
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20": ("m2_kc4_fx4_mom30_up30_th18_tsw", {}), "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20", {}),   # 12-26 round 7
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr", {"knee_curve": (4.0, 8.0), "knee_landing_focus": (3.0, 1.0), "pushoff_focus": (1.5, 4.5)}),   # 12-26 knee / ankle residual
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8", {"pushoff_focus": (4.5, 1.5)}),   # 12-26 hip / ankle effort; pushoff_focus as in A3
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8", {"force_curve": (4.0, 16.0)}),   # 12-27 fore-aft ground force
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16", {}),   # 12-27 head and arm outputs learn from their own signal
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fx32_ef16": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha", {"force_curve": (16.0, 32.0), "effort_curve": (8.0, 16.0)}),
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fx8": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha", {"force_curve": (16.0, 8.0)}),
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha", {}),   # 12-28 mean abduction and chest rotation in the head and arm signal, force signal for the legs
         "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs", {}), "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_ks": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs", {})}   # 12-29 knee stiffness in the force signal; pk: + posture axes, forearm and hand outputs in the head and arm signal
WSTEP.update({"m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk", {}), "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_uaonly": ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua", {})})   # 12-29 second judge for neck, head and arms, command in the body's direction at the start
UA_STEPS = {"m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua": 0.7, "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_uaonly": 1.0}                                                      # step -> share of the head and arm signal
# 12-30 more AMP from the parent's own recipe: step -> (share of the head and arm signal, (task, AMP) weights, the arm and neck judge sees the pelvis-chest rotation). Each is a direct step from ..._ha_fs_pk_ua.
AMPUP_STEPS = {"m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_a60": (0.7, (0.4, 0.6), True), "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_nt_a60": (0.7, (0.4, 0.6), False), "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_nt_a80": (0.7, (0.2, 0.8), False)}
WSTEP.update({k: ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua", {}) for k in AMPUP_STEPS}); UA_STEPS.update({k: v[0] for k, v in AMPUP_STEPS.items()})
# 12-30 round 2: step -> expected values. Each is a direct step from ..._ha_fs_pk_ua; all have the same new force signal.
AMPFIX2 = {"m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_rt": dict(twist=1.0, whole=False, main=0.0, ta=(0.6, 0.4), trunk={"thorax_curve": 3.2}), "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts": dict(twist=0.55, whole=False, main=0.0, ta=(0.6, 0.4), trunk={}),
           "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_wb": dict(twist=0.55, whole=True, main=0.2, ta=(0.75, 0.25), trunk={})}
WSTEP.update({k: ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua", {}) for k in AMPFIX2}); UA_STEPS.update({k: 0.7 for k in AMPFIX2})
# 12-31 the step-rate ratio rho as a real command: step -> (fraction of commands at rho = 1, gate of the residual "centre:width", cadence weight in the force signal). ..._c32: the cadence weights doubled.
RHO_STEPS = {"m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_rho": (0.3, None, None), "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_rho": (0.1, "1:0.1", 16.0), "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_rho_c32": (0.1, "1:0.1", 32.0)}
WSTEP.update({k: (k.rsplit("_", 1)[0], {"cadence_tracking": (16.0, 32.0), "cadence_phase_contact": (4.0, 8.0)} if k.endswith("_c32") else {"cadence_tracking": (0.8, 16.0), "cadence_phase_contact": (0.1, 4.0)}) for k in RHO_STEPS})
for _k in ("m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_rho", "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_rho_c32"): UA_STEPS[_k], AMPFIX2[_k] = 0.7, AMPFIX2["m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts"]
STREAM_TERM_STEPS = {"m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk", "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_ks"}                          # 12-29: steps that add terms of environment weight 0 AND change the streams that read them
STREAM_STEPS = {"m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs"}                                                      # 12-28: steps that change only the agent's streams and the curves of the head and arm term (values checked below)
SPLIT_STEPS = {"m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha"}                                  # steps that also change the agent to split_stream
NEWOPT = {"m2_kc4_fx4_mom30_up30_th18_hd": {".env.control_components.steering.reset_heading_from_spawn": (False, True)},          # 12-26 round 5: start options, no reward change: recipe -> {config value: (control, new)}
          "m2_kc4_fx4_mom30_up30_th18_hd_ss20": {".env.stand_start_prob": (0.0, 0.2), ".env.stand_start_pose_file": (None, "robot_configs/human_model/human_model_v5_4/stand_pose.json")},
          "m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq": {".env.control_components.steering.force_curve_stand_score": (False, True)},
          "m2_kc4_fx4_mom30_up30_th18_tsw_sx20": {".env.stand_start_prob": (0.0, 0.2), ".env.stand_start_pose_file": (None, "robot_configs/human_model/human_model_v5_4/stand_pose.json"), ".env.stand_start_face_x": (False, True)},   # 12-26 round 7
          "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr": {".env.control_components.steering.thorax_curve_lab_file": (None, "robot_configs/human_model/human_model_v5_4/thorax_rotation_targets.json"), ".env.control_components.steering.thorax_curve_lab_sha256": (None, "67d44147d53e9e41fa9fa95cd0f21f3bc7fec7b74ffc740986eb84c38e0ccf89")}}
NEWTERM = {"m2_kc4": {"knee_curve": 4.0}, "m2_po45_kc4": {"knee_curve": 4.0}, "m2_kc4_fx4": {"force_curve": 4.0}, "m2_po45_kc4_fx4": {"force_curve": 4.0}, "m2_kc4_fx4_mom30_up30_th18_tc4": {"thorax_curve": 4.0},
           "m2_kc4_fx4_mom30_up30_th18_ac4": {"ankle_curve": 4.0}, "m2_kc4_fx4_mom30_up30_th18_tc4_ac4": {"ankle_curve": 4.0},
           "m2_kc4_fx4_mom30_up30_th18_tc2": {"thorax_curve": 2.0}, "m2_kc4_fx4_mom30_up30_th18_hd_tsw": {"thorax_curve": 3.2}, "m2_kc4_fx4_mom30_up30_th18_tsw": {"thorax_curve": 3.2}, "m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq_tsw": {"thorax_curve": 3.2}, "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8": {"effort_curve": 8.0}, "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha": {"upper_curve": 0.0},
           "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk": {"posture_axes": 0.0, "knee_stiffness": 0.0}, "m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_ks": {"knee_stiffness": 0.0}}  # 12-25 round 2                                                 # 12-24 steps that add a reward term to their control: recipe -> {term: weight}
_ws = NAME.split("_gv2t_kneefix_amp40_")[-1][:-len("_r1")]; STEP = _ws if _ws in WSTEP else None
SW, KCW, _k = {}, {}, STEP                                                                         # weights that differ from M2's, over the whole chain of steps
while _k in WSTEP: SW, KCW, _k = {**{t: n for t, (_, n) in WSTEP[_k][1].items()}, **SW}, {**NEWTERM.get(_k, {}), **KCW}, WSTEP[_k][0]
KCW = {t: SW.get(t, x) for t, x in KCW.items()}
AMPBAL_RECIPE = NAME.endswith("_gv2t_focus3_ampbal_r1"); KL3MOM15 = NAME.endswith("_gv2t_kneefix_amp40_kl3_mom15_r1") or STEP is not None; KL3 = NAME.endswith("_gv2t_kneefix_amp40_kl3_r1") or KL3MOM15; WALKDISC = NAME.endswith("_gv2t_kneefix_amp40_walkdisc_r1"); NOANG = NAME.endswith("_gv2t_kneefix_amp40_noangvel_r1"); MOM15 = NAME.endswith("_gv2t_kneefix_amp40_mom15_r1"); AMP40 = NAME.endswith("_gv2t_kneefix_amp40_r1") or KL3 or WALKDISC or NOANG or MOM15; AMP20 = NAME.endswith("_gv2t_kneefix_amp20_r1") or AMP40; KNEE_RECIPE = NAME.endswith("_gv2t_kneefix_r1") or AMP20; FOCUS3_RECIPE = NAME.endswith("_gv2t_focus3_r1") or AMPBAL_RECIPE or KNEE_RECIPE                       # 12-22 focus3
VIC_NAMES.update({f"mlp_human_model_v5_tc_walk33_v54_ft_gv2t_{v}_r1": "HumanTargetWsGroupUpperFrontalSagittalFocus3VicSteering" for v in ("focus3", "focus3_ampbal", "kneefix", "kneefix_amp20", "kneefix_amp40", "kneefix_amp40_kl3", "kneefix_amp40_walkdisc", "kneefix_amp40_noangvel", "kneefix_amp40_mom15", "kneefix_amp40_kl3_mom15", *(f"kneefix_amp40_{x}" for x in WSTEP))})
NOARM_GP20 = NAME.endswith("_gv2t_focus2_chainamp_noarm_gp20_r1") or FOCUS3_RECIPE; NOARM_RECIPE = NAME.endswith("_gv2t_focus2_chainamp_noarm_r1") or NOARM_GP20; CHAIN_RECIPE = NAME.endswith("_gv2t_focus2_chainamp_r1") or NOARM_RECIPE; NOAMP_RECIPE = NAME.endswith("_gv2t_focus2_noamp_r1"); FOCUS2_RECIPE = CHAIN_RECIPE or NOAMP_RECIPE   # 12-22
LSGAN_RECIPE = NAME.endswith(("_gv2t_all_lsgan_r1", "_gv2t_all_lsganlocal_r1", "_gv2t_all_lsganlocalnv_r1")) or CHAIN_RECIPE; LOCAL_RECIPE = NAME.endswith(("_gv2t_all_lsganlocal_r1", "_gv2t_all_lsganlocalnv_r1")) or CHAIN_RECIPE   # 12-21 LSGAN
LOCAL_DOF_VEL = not (NAME.endswith("_gv2t_all_lsganlocalnv_r1") or CHAIN_RECIPE)   # review 12-21: nv = no joint velocities
ALL_RECIPE = NAME.endswith(("_gv2t_all_r1", "_gv2t_allnoamp_r1", "_gv2t_allnotwist_r1")) or (LSGAN_RECIPE and not CHAIN_RECIPE); AMPFIX_RECIPE = NAME.endswith(("_gv2t_all_r1", "_gv2t_allnotwist_r1"))
FOCUS_RECIPE = True; SHIFT_SCHED = 15_000_000 if ("_noshift" in NAME or ALL_RECIPE) else None
if KCW: VIC_NAMES[NAME] = f"HumanTargetWsGroupUpperFrontalSagittalFocus3Knee{'Force' if 'force_curve' in KCW else ''}{'Thorax' if 'thorax_curve' in KCW else ''}{'Ankle' if 'ankle_curve' in KCW else ''}{'Effort' if 'effort_curve' in KCW else ''}{'Upper' if 'upper_curve' in KCW else ''}{'Stiff' if 'knee_stiffness' in KCW else ''}{'Posture' if 'posture_axes' in KCW else ''}VicSteering"      # 12-24 knee curve term, 12-25 + force curve term
STEER_MOD = "human_target_posture." if "knee_stiffness" in KCW else "human_target_headarm." if "upper_curve" in KCW else "human_target_effort." if "effort_curve" in KCW else "human_target_ankle." if "ankle_curve" in KCW else "human_target_thorax." if "thorax_curve" in KCW else "human_target_force." if "force_curve" in KCW else "human_target_knee." if KCW else "human_target_focus3." if FOCUS3_RECIPE else "human_target_focus." if FOCUS_RECIPE else "human_target_sagittal."   # e02   # e01 ws344       # e13 r2 only       # e13: workshop-reference continuations only
if NAME not in VIC_NAMES: raise SystemExit(f"REFUSED: this VIC launcher runs {sorted(VIC_NAMES)} only")
from protomotions.envs.control.vic_steering import VicSteeringConfig as _VC
from protomotions.envs.control.human_target_steering import HumanTargetSteeringConfig as _HC
VIC_FIELDS = {f.name for f in dataclasses.fields(_VC)} - {f.name for f in dataclasses.fields(_HC)}
vdiff = {k: diff.pop(k) for k in list(diff) if k in VIC_FIELDS}      # VIC fields: checked below against the recipe and the v4.2 run
if NAME in VIC_NAMES:      # 2026-12-20 run A (+B) and its e10 continuations: v5 elbow Elbow_y replaces v4.2 Elbow_z (= v5.0 sym03)
    for k in ("sym_joints", "sym_tol_deg"):
        if k == "sym_joints": ok = k in diff and diff[k][1] == diff[k][0][:8] + [["Elbow_y", 1.0, 6.0]] and diff[k][0][8][0] == "Elbow_z"   # review 12-20: full list
        else: ok = k in diff and diff[k][1] == {**diff[k][0], "Elbow_y": 9.8}                       # 9.8 = SYM_TOL_DEG["Elbow_z"] (human_target_sym.V50_SYM_TOL)
        if ok: diff.pop(k)
diff.pop("tar_speed_min", None)                                        # review r1: 0.3 here, 0.2 in v4.2 (checked below)
RHO = RHO_STEPS.get(STEP); RHO_WANT = {"cadence_ratio_fixed": None, "cadence_natural_fraction": RHO[0], "ratio_tolerance_gain": 6.0} if RHO else {}
want = {"cadence_f0_slope": 0.824, "cadence_f0_intercept": 0.894, "cadence_ratio_fixed": 1.0, **RHO_WANT}       # cadence stage A (decision 12-11); 12-31 stage B: RHO_STEPS
if (s["cadence_ratio_min"], s["cadence_ratio_max"]) != (0.8, 1.35): raise SystemExit(f"REFUSED: rho range {s['cadence_ratio_min']}-{s['cadence_ratio_max']}")
if RHO and w.get("cadence_phase_contact") != SW["cadence_phase_contact"]: raise SystemExit("REFUSED: gait clock weight")
for k, x in want.items():
    if norm(s[k]) != x: raise SystemExit(f"REFUSED: {k} {s[k]}, expected {x}")
    diff.pop(k, None)
if (s["cadence_linear_mix"], w["cadence_tracking"]) != (0.5, SW.get("cadence_tracking", 0.8)): raise SystemExit("REFUSED: cadence reward form")
if (list(s["elbow_free"]), s["elbow_sd"], s["elbow_linear_mix"], s["elbow_span"], w.get("elbow_flexion")) != ([22.0, 41.0], 6.0, 0.5, 22.0, 0.3): raise SystemExit("REFUSED: elbow term")
PW = (1.6, 0.3) if NAME in VIC_NAMES else (0.8, None)       # (posture_means, gait_symmetry)
if (s["posture_linear_mix"], s["posture_span"], w.get("posture_means"), w.get("gait_symmetry")) != (0.5, 4.0, *PW): raise SystemExit("REFUSED: posture / symmetry term")
TW = {"mlp_human_model_v5_tc_walk33_v54_scratch_r2": (0.5, 0.5, 0.4), "mlp_human_model_v5_tc_walk33_v54_scratch_r3": (1.5, 1.0, 0.8),
      "mlp_human_model_v5_tc_walk33_v54_ft_r1": (1.5, 1.0, 0.8), "mlp_human_model_v5_tc_walk33_v54_ft_posesym_r1": (1.5, 1.0, 0.8), "mlp_human_model_v5_tc_walk33_v54_ft_vic_r1": (1.5, 1.0, 0.8), "mlp_human_model_v5_tc_walk33_v54_ft_posesym_vic_r1": (1.5, 1.0, 0.8), **{k: (SW.get("human_angles", 1.5), SW.get("human_moments", 1.5 if MOM15 or KL3MOM15 else 0.5), SW.get("ground_force", 0.4)) for k in VIC_NAMES}}      # 2026-12-19 continuation from a finished walking run   # 2026-12-16 consistency pair
if (w["human_angles"], w["human_moments"], w["ground_force"]) != TW.get(NAME): raise SystemExit(f"REFUSED: target term weights {w} for {NAME}")
if UP:                                                                    # e09 upper-body human targets, unchanged
    if (w.get("upper_targets"), s["upper_span"], s["upper_linear_mix"], s["upper_shape"], s["upper_targets_sha256"]) != (2.6, 16.0, 0.5, True, E["HC_UPPER_TARGETS_SHA"]): raise SystemExit("REFUSED: upper_targets term")
    if "upper_targets" not in cur["protected_terms"]: raise SystemExit("REFUSED: upper_targets must be protected (on in every stage)")
elif "upper_targets" in w: raise SystemExit("REFUSED: upper_targets outside VU / VUF")
if FR:                                                                    # e10 frontal / transverse + GRF first peak
    if (w.get("frontal_targets"), s["frontal_span"], s["frontal_linear_mix"], s["frontal_lowpass_hz"], s["frontal_targets_sha256"]) != (1.2, 16.0, 0.5, 10.0, E["HC_FRONTAL_TARGETS_SHA"]): raise SystemExit("REFUSED: frontal_targets term")
    if "frontal_targets" not in cur["protected_terms"]: raise SystemExit("REFUSED: frontal_targets must be protected (on in every stage)")
elif "frontal_targets" in w: raise SystemExit("REFUSED: frontal_targets outside VF / VUF")
if SA:                                                                    # e02 sagittal / kinetic per-stride targets
    if (w.get("sagittal_targets"), s["sagittal_span"], s["sagittal_linear_mix"], s["sagittal_lowpass_hz"], s["sagittal_targets_sha256"]) != (2.2, 16.0, 0.5, 10.0, E["HC_SAGITTAL_TARGETS_SHA"]): raise SystemExit("REFUSED: sagittal_targets term")
    if "sagittal_targets" not in cur["protected_terms"]: raise SystemExit("REFUSED: sagittal_targets must be protected (on in every stage)")
if (s["alpha_init"], s["beta_init"], s["schedule"]) != (1.0, 0.0, False): raise SystemExit("REFUSED: VIC schedule must be ended (alpha 1, beta 0, off) in a continuation")
PACK = {"ws_pack_v54": ("ws_v54", "ws_amp_weight_cells"), "amass_pack_v50_r3_nosoft": ("amass_v50_r3_nosoft", "amp_weight_cells_v50")}   # e02: pack -> labels, cells
if m.MOTION_TAG not in PACK or m.MOTION_TAG not in E["V50_MOTION"] or PACK[m.MOTION_TAG][0] not in E["HC_V50_LABELS"] or PACK[m.MOTION_TAG][1] not in E["HC_V50_AMP_CELLS"]: raise SystemExit(f"REFUSED: recipe motion {m.MOTION_TAG} vs env pack / labels / cells {E['V50_MOTION']} {E['HC_V50_LABELS']} {E['HC_V50_AMP_CELLS']}")
if "v51fit" not in E["HC_V50_TARGETS"]: raise SystemExit("REFUSED: this launcher runs on the v51fit table")
# ---- e13 ws_pose_track
HA_DOFS = {f"{x}_{j}" for x in "LR" for j in ("Hip_y", "Knee_y", "Ankle_y", "Hip_x")}
GW = {"ws_arms": 0.0, "ws_trunk": 0.0, "ws_hipfoot": 0.0}; GC = {"arms": 45.0, "trunk": 10.0, "hipfoot": 17.0}   # e02: weight 0 (kept, logged)
HW = {"upper_targets": 2.6, "frontal_targets": 1.2, "sagittal_targets": 2.2}
if "ws_pose_track" in w or {k: w.get(k) for k in GW} != GW: raise SystemExit(f"REFUSED: r2 pose terms {w}")
if (s["ws_tol_floor_deg"], s["ws_out_of_range_tol"], s["ws_table_sha256"], s["ws_z_cap"]) != (3.0, 1.5, E["HC_WS_TABLE_SHA"], 30.0): raise SystemExit("REFUSED: ws table / tolerance")
if tuple(s["ws_dofs"]) != tuple(m.WS_DOFS) or set(s["ws_dofs"]) & HA_DOFS or len(s["ws_dofs"]) != 39: raise SystemExit(f"REFUSED: ws_dofs {s['ws_dofs']}")
_g = [(str(g[0]), tuple(g[1]), float(g[2])) for g in s["ws_groups"]]
if {g[0]: g[2] for g in _g} != GC or sorted(x for g in _g for x in g[1]) != sorted(m.WS_DOFS) or sum(len(g[1]) for g in _g) != 39: raise SystemExit(f"REFUSED: ws_groups {_g}")
if set(GW) & set(cur["protected_terms"]): raise SystemExit("REFUSED: weight-0 ws group terms cannot be protected (RewardCurriculum refuses)")   # e02
_bad_prot = [t for t in cur["protected_terms"] if t in w and not w[t] > 0]
if _bad_prot: raise SystemExit(f"REFUSED: protected terms with weight <= 0: {_bad_prot}")   # e02: same rule as RewardCurriculum.__init__ (smoke 10430)
from protomotions.envs.reward_curriculum import RewardCurriculum as _RC        # e02: build the curriculum on CPU (its own checks)
_RC(env.reward_curriculum, env.reward_components); print("reward curriculum builds on CPU: protected", list(cur["protected_terms"]))
_ws_share = sum(GW.values()) / sum(w.values()); _h_share = sum(HW.values()) / sum(w.values())
print(f"ws pose groups {GW} (c {GC}, DOFs {[len(g[1]) for g in _g]}) = {100 * _ws_share:.1f} %; human per-stride targets {HW} = {100 * _h_share:.1f} % of the task weight sum {sum(w.values()):.2f}")
if {k: w.get(k) for k in HW} != HW or sum(HW.values()) < 6.0 - 1e-9 or not set(HW) <= set(cur["protected_terms"]): raise SystemExit(f"REFUSED: human target weights {w}")
if rob.human_model_profile != "human_model_v5_4": raise SystemExit("REFUSED: body")
from protomotions.robot_configs.human_model.common.profile import load_profile
from protomotions.robot_configs.human_model.registry import get_model
_p = load_profile("human_model_v5_4"); k10 = {n: (_p["joints"][n].get("short_range_damping_nms_per_rad", 0.0), _p["joints"][n].get("short_range_window_deg", 0.0)) for n in _p["joints"] if _p["joints"][n].get("short_range_damping_nms_per_rad", 0.0)}
print("K10 short-range damper (b N m s/rad, window deg):", k10)
if k10 != {"L_Knee_y": (1.45, 2.25), "R_Knee_y": (1.45, 2.25)}: raise SystemExit(f"REFUSED: v5.4 K10 values {k10}")
if get_model("human_model_v5_4").asset_path("usd").resolve() != (A / "human_model_v5_3.usda").resolve(): raise SystemExit("REFUSED: v5.4 USD path")
from protomotions.robot_configs.human_model.human_model_v5_4 import model_config as _m54
if _m54.diagnostic_note(): print(_m54.diagnostic_note())
lag = (rob.human_model_parameters or {}).get("command_lag_s"); print("K7 command_lag_s", lag)
if os.environ.get("HC_HUMAN_COMMAND_LAG", "1").strip().lower() in ("0", "false", "off"):      # teacher setting (2026-12-18): command lag off
    if lag is not None: raise SystemExit("REFUSED: HC_HUMAN_COMMAND_LAG=0 but command_lag_s is set")
    print("TEACHER SETTING: K7 command lag OFF (HC_HUMAN_COMMAND_LAG=0); this is not the plant joint_val_v3 passed (D1 rows)")
elif not (isinstance(lag, float) and 0 < lag < 1): raise SystemExit("REFUSED: v5.3 K7 command_lag_s missing")
if diff: raise SystemExit(f"REFUSED: commands differ from the v4.2 run: {diff}")
if (v42["tar_speed_min"], s["tar_speed_min"]) != (0.2, 0.3): raise SystemExit(f"REFUSED: tar_speed_min {s['tar_speed_min']}, expected 0.3")
for k in ("vic_upper_prior", "head_roll_stability", "head_angular_stability"): assert w[k] > 0, f"arm / head rule: {k}"
assert not set(cur["stage2_terms"]) & set(cur["protected_terms"])
if a.parent_run: assert (cur["mode"], cur["switch_epoch"], cur["ramp_epochs"], cur["fail_at_max_epoch"]) == ("epoch", 0, 0, False), cur
else: assert cur["mode"] == "criterion" and cur["fail_at_max_epoch"] and (cur["max_epoch"], cur["ramp_epochs"]) == (3000, 300), cur
# ---- VIC (2026-12-20)
st_cfg = env.control_components["steering"]
if type(st_cfg).__name__ != VIC_NAMES[NAME] + "Config" or not st_cfg._target_.endswith(STEER_MOD + VIC_NAMES[NAME]): raise SystemExit(f"REFUSED: steering {type(st_cfg).__name__} / {st_cfg._target_}")
for k, x in m.VIC.items():
    if norm(s[k]) != norm(x): raise SystemExit(f"REFUSED: VIC field {k} = {s[k]}, recipe {x}")
FROM_V42 = ("vic_law", "vic_joints", "v4_band_margin", "v4_load_lo", "v4_load_hi", "v4_load_tau_s", "v4_late_anchor", "v4_late_p", "v4_stance_T0_s", "v4_k_floor_frac", "v4_imp_scale", "v4_passive",
            "v4_imp_see_series", "v4_metab_ce", "v4_imp_skip_swing_knee", "delta_tau_up_s", "delta_tau_down_s", "frontal_human_ref", "fresh_stance", "delta_band", "delta_band_margin", "coact_unit_cost", "damp_delta_gain", "tau_ff_lowpass_s")
for k in FROM_V42:
    if norm(s[k]) != v42[k]: raise SystemExit(f"REFUSED: VIC field {k} = {s[k]} is said to be the v4.2 run's, which has {v42[k]}")
# Differences from the v4.2 VIC run that this recipe makes on purpose (anything else refuses): contract tau_res_scale, warm-start schedule
# from fixed PD (walka1 A2 + substep prior), no v4.2 reward tables / arm terms / v3.5 torque norms (the v5 teacher has its own targets).
VIC_EXPECTED_DIFF = {"tau_res_scale", "alpha_init", "beta_init", "schedule", "v4_prior_substep", "v4_moment_table", "v4_kinetic_table", "v4_kinetic_friction",
                     "v4_strategy", "v4_strategy_band_k", "v4_strategy_scale", "v4_strategy_cap", "v4_tau_norm", "v4_upper_table", "v4_arm_abd", "gait_r_table"}   # gait_r_table: logging only (Fukuchi r), v4.2 layout file
extra_vd = {k: vdiff[k] for k in vdiff if k not in VIC_EXPECTED_DIFF}
if extra_vd: raise SystemExit(f"REFUSED: unexpected VIC differences from the v4.2 run: {extra_vd}")
print("VIC differences from the v4.2 VIC run (expected):", {k: vdiff[k] for k in sorted(vdiff)})
VW = {k: w for k, (_, _, w) in m.VIC_REWARDS.items()}
if {k: w.get(k) for k in VW} != VW: raise SystemExit(f"REFUSED: VIC rewards {w}")
if set(VW) & set(cur["stage2_terms"]): raise SystemExit("REFUSED: VIC rewards are not staged")
NOUT = rob.number_of_actions + 2 * len(s["vic_joints"])
FW = {k: SW.get(k, x) for k, x in {"knee_landing_focus": 3.0 if KL3 else 1.0, "head_focus": 1.0, "thorax_focus": 0.6}.items()}                 # e02 focus follow-ups
if FOCUS_RECIPE:
    if {k: w.get(k) for k in FW} != FW or not set(FW) <= set(cur["protected_terms"]) or set(FW) & set(cur["stage2_terms"]): raise SystemExit(f"REFUSED: focus terms {w}")
    if (s["focus_span"], s["focus_linear_mix"]) != (8.0, 0.5): raise SystemExit("REFUSED: focus span / mix")
    for k in FW:
        if env.reward_components[k].dynamic_vars["value"].name != "ht_" + k: raise SystemExit(f"REFUSED: focus term {k} reads {env.reward_components[k].dynamic_vars['value'].name}")
elif set(FW) & set(w) or "focus_span" in s: raise SystemExit("REFUSED: focus terms outside the focus recipes")
if env.action_config.get("ws_arm_shift_scale_schedule") != SHIFT_SCHED: raise SystemExit(f"REFUSED: ws_arm_shift_scale_schedule {env.action_config.get('ws_arm_shift_scale_schedule')}, expected {SHIFT_SCHED}")
U2 = {"upper2_focus": 1.0}                                                                 # 12-22 focus2 recipes
if FOCUS2_RECIPE:
    if {k: w.get(k) for k in U2} != U2 or not set(U2) <= set(cur["protected_terms"]) or set(U2) & set(cur["stage2_terms"]): raise SystemExit(f"REFUSED: upper2_focus {w}")
    if tuple(s.get("focus_extra_terms") or ()) != ("upper2_focus",) or env.reward_components["upper2_focus"].dynamic_vars["value"].name != "ht_upper2_focus": raise SystemExit("REFUSED: upper2_focus steering option / value")
    if sorted(k for k in w if k.endswith("_focus")) != sorted([*FW, *U2, *(("pushoff_focus", "upper3_focus", "impedance_focus") if FOCUS3_RECIPE else ())]): raise SystemExit(f"REFUSED: focus terms {w}")
    from protomotions.envs.control.human_target_focus import FOCUS_EXTRA as _FX
    print("upper2_focus", U2, "| features", _FX["upper2_focus"])
elif "upper2_focus" in w or tuple(s.get("focus_extra_terms") or ()): raise SystemExit("REFUSED: upper2_focus outside the focus2 recipes")
F3W = {k: SW.get(k, x) for k, x in {"pushoff_focus": 1.5, "upper3_focus": 1.5, "impedance_focus": 1.0, "frontal_shape": 1.0}.items()}      # 12-22 focus3 recipes
if FOCUS3_RECIPE:
    if {k: w.get(k) for k in F3W} != F3W or not set(F3W) <= set(cur["protected_terms"]) or set(F3W) & set(cur["stage2_terms"]): raise SystemExit(f"REFUSED: focus3 terms {w}")
    if (s["focus3_span"], s["focus3_linear_mix"], s["focus3_targets_file"], s["focus3_targets_sha256"]) != (8.0, 0.5, E["HC_FOCUS3_TARGETS"], E["HC_FOCUS3_TARGETS_SHA"]): raise SystemExit("REFUSED: focus3 span / mix / target file")
    for k in F3W:
        if env.reward_components[k].dynamic_vars["value"].name != "ht_" + k: raise SystemExit(f"REFUSED: focus3 term {k} reads {env.reward_components[k].dynamic_vars['value'].name}")
    from protomotions.envs.control.human_target_focus3 import FOCUS3 as _F3T
    print("focus3 terms", F3W, "| features", {k: v[1] for k, v in _F3T.items()}, "| targets", E["HC_FOCUS3_TARGETS_SHA"][:16])
elif set(F3W) & set(w) or "focus3_span" in s: raise SystemExit("REFUSED: focus3 terms outside the focus3 recipes")
if KCW:                                                                                   # 12-24 knee curve term
    if {k: w.get(k) for k in KCW} != KCW or {k for k in KCW if k not in cur["protected_terms"]} != {k for k, x in KCW.items() if x == 0} or set(KCW) & set(cur["stage2_terms"]): raise SystemExit(f"REFUSED: knee curve term {w}")
    if (s["knee_curve_span"], s["knee_curve_linear_mix"]) != (8.0, 0.5) or env.reward_components["knee_curve"].dynamic_vars["value"].name != "ht_knee_curve": raise SystemExit("REFUSED: knee curve span / mix / value")
    if "force_curve" in KCW and ((s["force_curve_span"], s["force_curve_linear_mix"]) != (8.0, 0.5) or env.reward_components["force_curve"].dynamic_vars["value"].name != "ht_force_curve"): raise SystemExit("REFUSED: force curve span / mix / value")
    if "thorax_curve" in KCW and ((s["thorax_curve_span"], s["thorax_curve_linear_mix"]) != (8.0, 0.5) or env.reward_components["thorax_curve"].dynamic_vars["value"].name != "ht_thorax_curve"): raise SystemExit("REFUSED: thorax curve span / mix / value")
    if "ankle_curve" in KCW and ((s["ankle_curve_span"], s["ankle_curve_linear_mix"]) != (8.0, 0.5) or env.reward_components["ankle_curve"].dynamic_vars["value"].name != "ht_ankle_curve"): raise SystemExit("REFUSED: ankle curve span / mix / value")
    if "effort_curve" in KCW:                                                              # 12-26: hip moment, hip power, ankle power
        if (s["effort_curve_span"], s["effort_curve_linear_mix"], s["effort_curve_pairing"]) != (8.0, 0.5, "step") or env.reward_components["effort_curve"].dynamic_vars["value"].name != "ht_effort_curve": raise SystemExit("REFUSED: effort curve span / mix / pairing / value")
        if sha(PM / "protomotions" / s["effort_curve_file"]) != s["effort_curve_sha256"]: raise SystemExit("REFUSED: effort curve file SHA")
        print("effort curve: hip moment, hip power, ankle power against people's curves now, hip / knee / ankle work of the last stride | moment and velocity paired as:", s["effort_curve_pairing"], "| targets", s["effort_curve_sha256"][:16])
    print("curve terms", KCW, "| 0.5 K(z) + 0.5 clamp(1 - |z| / 8); knee_curve: knee flexion and net moment, force_curve: fore-aft ground force, thorax_curve: thorax-pelvis rotation and thorax tilt, ankle_curve: ankle angle and net moment, against people's curve now | targets", E["HC_V50_TARGETS_SHA"][:16])
elif "knee_curve" in w or "knee_curve_span" in s: raise SystemExit("REFUSED: knee curve term outside its recipes")
if "force_curve" not in KCW and ("force_curve" in w or "force_curve_span" in s): raise SystemExit("REFUSED: force curve term outside its recipes")
if "thorax_curve" not in KCW and ("thorax_curve" in w or "thorax_curve_span" in s): raise SystemExit("REFUSED: thorax curve term outside its recipes")
if "ankle_curve" not in KCW and ("ankle_curve" in w or "ankle_curve_span" in s): raise SystemExit("REFUSED: ankle curve term outside its recipes")
if "knee_stiffness" in KCW:                                                               # 12-29 total knee stiffness against people's range, posture axes: read by the separate signals only
    if s["knee_stiffness_passive_margin"] != 1.25 or env.reward_components["knee_stiffness"].dynamic_vars["value"].name != "ht_knee_stiffness": raise SystemExit("REFUSED: knee stiffness margin / value")
    print("knee stiffness: active + passive tissue, upper limit max(people's range, 1.25 x the passive tissue at people's knee angle now)")
if "posture_axes" in KCW:
    if (s["posture_axes_span"], s["posture_axes_linear_mix"]) != (16.0, 0.5) or env.reward_components["posture_axes"].dynamic_vars["value"].name != "ht_posture_axes" or sha(PM / "protomotions" / s["posture_axes_file"]) != s["posture_axes_sha256"]: raise SystemExit("REFUSED: posture axes span / mix / value / file SHA")
    _pa = json.loads((PM / "protomotions" / s["posture_axes_file"]).read_text()); print("posture axes (deg, people's mean, SD between people, SD within a stride):", {k: (x, y, z) for k, x, y, z in zip(_pa["axes"], _pa["mean"], _pa["sd_between"], _pa["sd_within"])}, "| targets", s["posture_axes_sha256"][:16])
if "knee_stiffness" not in KCW and ("knee_stiffness" in w or "knee_stiffness_passive_margin" in s): raise SystemExit("REFUSED: knee stiffness term outside its recipes")
if "posture_axes" not in KCW and ("posture_axes" in w or "posture_axes_span" in s): raise SystemExit("REFUSED: posture axes term outside its recipes")
SPLIT = "upper_curve" in KCW                                                              # 12-27: head and arm outputs with their own learning signal
if ("split_stream" in vars(ag)) != SPLIT or (not SPLIT and "upper_curve" in w) or ag._target_ != ("protomotions.agents.amp.upper_style.UpperStyleAMP" if STEP in UA_STEPS else "protomotions.agents.amp.force_stream.ForceStreamAMP" if STEP in STREAM_STEPS | STREAM_TERM_STEPS else "protomotions.agents.amp.split_stream.SplitStreamAMP" if SPLIT else "protomotions.agents.amp.agent.AMP"): raise SystemExit(f"REFUSED: agent {ag._target_} for {NAME}")
if SPLIT:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import resid_spec as _rs
    _ss, _on = ag.split_stream, _rs.output_names(env, rob)
    FS = STEP in STREAM_STEPS | STREAM_TERM_STEPS | set(UA_STEPS); PK = "posture_axes" in KCW; _spec = ("hipkneeankle_upper_rot_hand", "upper_rot_hand", *(("body_hand",) if STEP in UA_STEPS else ())) if PK else ("hipkneeankle_upper_rot",) if FS else ("hipkneeankle_upper",)
    _terms = {"upper_curve": 8.0, "head_focus": 1.0, "head_roll_stability": 0.15, "head_angular_stability": 0.15, "frontal_shape": 1.0, "elbow_flexion": 0.3, "vic_upper_prior": 0.3, "upper3_focus": 1.5}
    if FS: _terms.update(upper_curve=8.0 * 4 / 3, thorax_curve=w["thorax_curve"], upper2_focus=w["upper2_focus"])
    if PK: _terms["posture_axes"] = 12.0
    if dict(_ss.terms) != _terms: raise SystemExit(f"REFUSED: head and arm signal {_ss.terms}, expected {_terms}")
    if sorted(_on[i] for i in _ss.action_idx) != sorted(f"target {j}" for j in _rs.UPPER_JOINTS + (_rs.TRUNK_ROT if FS else ()) + (_rs.HAND_JOINTS if PK else ())) or not set(_ss.terms) <= set(w) or (_ss.gain, _ss.main_mix, _ss.clamp, _ss.warmup_epochs, _ss.value_range) != (1.0, 0.2, 4.0, 25, 4.0) or ag.bounds_loss_coef != 0: raise SystemExit(f"REFUSED: split stream {_ss}")
    if (s["upper_curve_span"], s["upper_curve_linear_mix"]) != (16.0, 0.5) or env.reward_components["upper_curve"].dynamic_vars["value"].name != "ht_upper_curve" or sha(PM / "protomotions" / s["upper_curve_file"]) != s["upper_curve_sha256"]: raise SystemExit("REFUSED: head and arm curve span / mix / value / file SHA")
    if a.resid not in _spec: raise SystemExit(f"REFUSED: this recipe trains the head and arm outputs: only with --resid {' or '.join(_spec)}")
    if s["upper_curve_file"].endswith("_abd.json") != FS or len(json.loads((PM / "protomotions" / s["upper_curve_file"]).read_text())["channels"]) != (4 if FS else 3): raise SystemExit(f"REFUSED: head and arm curves {s['upper_curve_file']}")
    if FS:
        _fs = ag.force_stream
        _ks = "knee_stiffness" in KCW
        if (dict(_fs.terms), _fs.gain, _fs.clamp, _fs.warmup_epochs, _fs.value_range) != ({"effort_curve": 8.0, "force_curve": 4.0, **({"knee_stiffness": 6.0} if _ks else {}), **({"knee_stiffness": 12.0, "frontal_shape": 4.0} if STEP in AMPFIX2 else {}), **({"cadence_tracking": RHO[2]} if RHO else {})}, 1.0 if STEP in AMPFIX2 else 0.75 if _ks else 0.5, 4.0, 25, 4.0): raise SystemExit(f"REFUSED: force stream {_fs}")
        print("force signal of the other outputs:", _fs, *(["| SKIPPED: --resid", a.resid, "freezes every one of them"] if a.resid == "upper_rot_hand" else []))
    print("curve terms: separate head and arm signal: outputs", {i: _on[i] for i in _ss.action_idx}, "learn from", _ss.terms, f"+ {_ss.main_mix} x the main advantage, warm-up {_ss.warmup_epochs} epochs | targets", s["upper_curve_sha256"][:16])
if "effort_curve" not in KCW and ("effort_curve" in w or "effort_curve_span" in s): raise SystemExit("REFUSED: effort curve term outside its recipes")
if (ag.amp_parameters.advantage_stream_balance, ag.amp_parameters.advantage_balance_max_gain) != (AMPBAL_RECIPE or AMP20, 200.0): raise SystemExit(f"REFUSED: advantage_stream_balance {ag.amp_parameters.advantage_stream_balance} (max gain {ag.amp_parameters.advantage_balance_max_gain}) for {NAME}")
_mk = ag.amp_parameters.advantage_mask_key                                              # 12-22 amp20: no AMP advantage while standing
if _mk != ("amp_walk_mask" if AMP20 else None) or ("amp_walk_mask" in env.observation_components) != AMP20 or ("amp_walk_mask" in ag.model.in_keys) != AMP20: raise SystemExit(f"REFUSED: advantage_mask_key {_mk} / observation / model.in_keys for {NAME}")
if AMP20 and (env.observation_components["amp_walk_mask"].dynamic_vars["value"].name != "amp_walk_mask" or any("amp_walk_mask" in x.in_keys for x in (ag.model.actor, ag.model.critic, ag.model.discriminator, ag.model.disc_critic))): raise SystemExit("REFUSED: amp_walk_mask must be the steering mask and feed no network")
print("advantage stream balance", ag.amp_parameters.advantage_stream_balance, "| max gain", ag.amp_parameters.advantage_balance_max_gain, "| mask", _mk)
WD = (ag.amp_parameters.discriminator_mask_key, ag.amp_parameters.expert_min_speed)      # 12-23 walkdisc: the discriminator compares walking with walking
if WD != (("amp_walk_mask", 0.3) if WALKDISC else (None, 0.0)): raise SystemExit(f"REFUSED: discriminator_mask_key / expert_min_speed {WD} for {NAME}")
_cr = ag.reference_obs_components["cadence_cond"].static_params.get("fixed_ratio") if "cadence_cond" in (ag.reference_obs_components or {}) else None   # expert cadence condition
if _cr != (1.0 if WALKDISC else None) or (WALKDISC and s["cadence_ratio_fixed"] != 1.0): raise SystemExit(f"REFUSED: expert cadence condition fixed_ratio {_cr}, commanded {s['cadence_ratio_fixed']} for {NAME}")
if WALKDISC or NOANG or KL3 or MOM15:                                                                   # every config value and recipe constant = amp40's except the recipe's own options
    def _leaves(x, path=""):
        if torch.is_tensor(x) or hasattr(x, "__array_interface__"): yield path, (tuple(x.shape), str(x.dtype), hashlib.sha256(torch.as_tensor(x).detach().cpu().contiguous().numpy().tobytes()).hexdigest())
        elif isinstance(x, dict): yield path + "{}", [str(k) for k in x]; yield from (l for k, v in x.items() for l in _leaves(v, f"{path}.{k}"))
        elif isinstance(x, (list, tuple)): yield path + "[]", (type(x).__name__, len(x)); yield from (l for i, v in enumerate(x) for l in _leaves(v, f"{path}.{i}"))
        elif isinstance(x, (type, type(json), type(_leaves))) or not hasattr(x, "__dict__"): yield path, f"{x.__module__}.{x.__qualname__}" if hasattr(x, "__qualname__") else repr(x)
        else: yield path + "()", f"{type(x).__module__}.{type(x).__qualname__}"; yield from _leaves(dict(vars(x)), path)
    _m40 = importlib.import_module("examples.experiments.steering." + (NAME.replace(f"_{STEP}_r1", f"_{WSTEP[STEP][0]}_r1") if STEP else NAME.replace("_walkdisc_r1", "_r1").replace("_noangvel_r1", "_r1").replace("_kl3_r1", "_r1").replace("_mom15_r1", "_r1")))
    _c40 = build_standard_configs(ca, _m40.terrain_config, _m40.scene_lib_config, _m40.motion_lib_config, _m40.env_config, _m40.configure_robot_and_simulator, _m40.agent_config)
    _const = lambda mod: {k: v for k, v in vars(mod).items() if k.isupper() and k not in ("DISC_MASK_KEY", "EXPERT_MIN_SPEED", "EXPERT_CADENCE_RATIO", "DISC_ROOT_ANG_VEL", "KNEE_LANDING_FOCUS_W", "HUMAN_MOMENTS_W", "REWARD_WEIGHT_STEP", "KNEE_CURVE_W", "KNEE_CURVE_MIX", "KNEE_CURVE_SPAN", "FORCE_CURVE_W", "FORCE_CURVE_MIX", "FORCE_CURVE_SPAN", "THORAX_CURVE_W", "THORAX_CURVE_MIX", "THORAX_CURVE_SPAN", "ANKLE_CURVE_W", "ANKLE_CURVE_MIX", "ANKLE_CURVE_SPAN", "EFFORT_CURVE_W", "EFFORT_CURVE_MIX", "EFFORT_CURVE_SPAN", "EFFORT_CURVE_PAIRING", "EFFORT_CURVE_FILE", "EFFORT_CURVE_SHA", "UPPER_CURVE_W", "UPPER_CURVE_MIX", "UPPER_CURVE_SPAN", "UPPER_CURVE_FILE", "UPPER_CURVE_SHA", "SPLIT_OUTPUTS", "SPLIT_TERMS", "SPLIT_GAIN", "SPLIT_MAIN_MIX", "SPLIT_WARMUP_EPOCHS", "FORCE_TERMS", "FORCE_GAIN", "FORCE_WARMUP_EPOCHS", "KNEE_STIFFNESS_W", "KNEE_STIFFNESS_MARGIN", "POSTURE_AXES_W", "POSTURE_AXES_MIX", "POSTURE_AXES_SPAN", "POSTURE_AXES_FILE", "POSTURE_AXES_SHA", "STAND_START_PROB", "STAND_START_POSE", "THORAX_LAB_FILE", "THORAX_LAB_SHA", "STYLE_KEY", "STYLE_SHARE", "TRUNK_TERMS", "TWIST_SCALE", "MAIN_SHARE", "RHO_NATURAL_FRACTION", "RHO_TOLERANCE_GAIN", "RHO_WEIGHTS", "RESID_GATE")}
    _x, _y = dict(_leaves(dict(cfg, constants=_const(m)))), dict(_leaves(dict(_c40, constants=_const(_m40))))
    _dif = sorted(k for k in _x.keys() | _y.keys() if _x.get(k) != _y.get(k))
    _cc = ".agent.reference_obs_components.cadence_cond.static_params"
    _sp = [f".{c}.disc_local_obs.static_params{x}" for c in ("agent.reference_obs_components", "env.observation_components") for x in (".include_root_ang_vel", "{}")]
    _wt = [f".env.reward_components.{'knee_landing_focus' if KL3 and not KL3MOM15 else 'human_moments'}.static_params.weight"]
    _fsok = lambda k: k in (".agent()", ".agent{}", ".agent._target_", ".env.control_components.steering.upper_curve_file", ".env.control_components.steering.upper_curve_sha256") or k.startswith((".agent.split_stream", ".agent.force_stream"))
    _uaok = lambda k: k in (".agent()", ".agent{}", ".agent._target_", ".env.control_components.steering.reset_heading_from_spawn", ".env.observation_components{}", ".agent.model.in_keys[]") or k.startswith((".agent.upper_style", ".env.observation_components.upper_style_obs")) or (k.startswith(".agent.model.in_keys.") and "upper_style_obs" in str(_x.get(k)))
    if STEP in NEWTERM:                                                                   # a new term: its component, its steering class / options and its protection, nothing else
        _st, _pt = ".env.control_components.steering", ".env.reward_curriculum.protected_terms"; _n = len(_c40["env"].reward_curriculum.protected_terms)
        _new = {_st + "()", _st + "{}", _st + "._target_", ".env.reward_components{}", _pt + "[]", *(f"{_pt}.{_n + i}" for i in range(len(NEWTERM[STEP]))), *(f".env.reward_components.{t}.static_params.weight" for t in WSTEP[STEP][1]), *((".agent()", ".agent{}", ".agent._target_") if STEP in SPLIT_STEPS else ())}   # weights of the same step are checked below
        _add = [k for k in _dif if k.startswith(tuple(f".env.reward_components.{t}" for t in NEWTERM[STEP]) + tuple(f"{_st}.{t}_" for t in NEWTERM[STEP]) + ((".agent.split_stream",) if STEP in SPLIT_STEPS else ()))]
        _str = [k for k in _dif if STEP in STREAM_TERM_STEPS and k.startswith((".agent.split_stream", ".agent.force_stream"))]          # 12-29: values checked above
        _all, _dif = _dif, [k for k in _dif if k not in _str]
        if [k for k in _dif if k in _y and k not in _new] or [k for k in _dif if k not in _new and k not in _add] or [k for k in _add if k in _y]: raise SystemExit(f"REFUSED: {NAME} differs from {_m40.__name__} in {_dif[:30]}")
        print("reward term added:", NEWTERM[STEP], f"| {len(_x)} config values compared with {_m40.__name__.split('gv2t_')[-1]}, differences", _all)
    if STEP in STREAM_STEPS:                                                              # 12-28: agent streams and the curve file, nothing else (their values are checked above)
        if [k for k in _dif if not _fsok(k)] or not any(k.startswith(".agent.force_stream") for k in _dif): raise SystemExit(f"REFUSED: {NAME} differs from {_m40.__name__} in {[k for k in _dif if not _fsok(k)][:30]}")
        print("streams changed:", f"{len(_x)} config values compared with {_m40.__name__.split('gv2t_')[-1]}, differences", _dif)
    _amk = {".agent.task_reward_w", ".agent.amp_parameters.discriminator_reward_w", ".constants.TASK_W", ".constants.AMP_W"}      # 12-30 AMPUP_STEPS: the only values they may change, and the judge's trunk entry
    _trk = lambda k: k.startswith((".agent.upper_style.static.trunk", ".env.observation_components.upper_style_obs.static_params.trunk"))
    _f2ok = lambda k: k in _amk or k.startswith((".agent.force_stream", ".agent.upper_style.", ".env.observation_components.upper_style_obs.static_params")) or k in (".agent.reference_obs_components.disc_local_obs.static_params{}", ".agent.reference_obs_components.disc_local_obs.static_params.chain_twist_scale")
    _rk = {f".env.control_components.steering.{k}" for k in ("cadence_ratio_fixed", "cadence_natural_fraction", "ratio_tolerance_gain")}      # 12-31 RHO_STEPS: values checked above (RHO_WANT)
    _rhok = lambda k: k in _rk or k == ".agent.force_stream.terms.cadence_tracking" or k == ".agent.force_stream.terms{}"
    if RHO:                                                                               # exactly: the ratio's settings, the two weights, and in the residual recipe the force signal's new term
        _first = WSTEP[STEP][0] not in RHO_STEPS
        _need = ({k for k in _rk if not (k.endswith("natural_fraction") and RHO[0] == 0.3)} if _first else set()) | {f".env.reward_components.{t}.static_params.weight" for t in WSTEP[STEP][1]} | ({".agent.force_stream.terms.cadence_tracking", *([".agent.force_stream.terms{}"] if _first else [])} if RHO[1] else set())
        if set(_dif) != _need: raise SystemExit(f"REFUSED: {NAME} differs from {_m40.__name__} in {_dif[:40]}, expected {sorted(_need)}")
        if getattr(m, "RESID_GATE", None) != RHO[1]: raise SystemExit(f"REFUSED: RESID_GATE {getattr(m, 'RESID_GATE', None)}, expected {RHO[1]}")
        print("step-rate ratio as a command:", f"{len(_x)} config values compared with {_m40.__name__.split('gv2t_')[-1]}, differences", {k: (_y.get(k), _x.get(k)) for k in _dif})
    elif STEP in AMPFIX2:                                                                 # 12-30 round 2 (values checked below)
        _w2 = AMPFIX2[STEP]; _bad = [k for k in _dif if not _f2ok(k) or (k in _amk and _w2["ta"] == (0.6, 0.4)) or (".static" in k and "upper_style" in k and not _w2["whole"]) or ("disc_local_obs" in k and _w2["twist"] == 1.0)]
        if _bad or not any(k.startswith(".agent.force_stream") for k in _dif) or not any(k.startswith(".agent.upper_style.") for k in _dif): raise SystemExit(f"REFUSED: {NAME} differs from {_m40.__name__} in {_dif[:40]}")
        print("AMP fix round 2:", f"{len(_x)} config values compared with {_m40.__name__.split('gv2t_')[-1]}, differences", {k: (_y.get(k), _x.get(k)) for k in _dif})
    elif STEP in AMPUP_STEPS:
        _bad = [k for k in _dif if k not in _amk and not (_trk(k) and not AMPUP_STEPS[STEP][2])]
        if _bad or not {".agent.task_reward_w", ".agent.amp_parameters.discriminator_reward_w"} <= set(_dif) or any(map(_trk, _dif)) == AMPUP_STEPS[STEP][2]: raise SystemExit(f"REFUSED: {NAME} differs from {_m40.__name__} in {_dif[:30]}")
        print("more AMP:", f"{len(_x)} config values compared with {_m40.__name__.split('gv2t_')[-1]}, differences", {k: (_y.get(k), _x.get(k)) for k in _dif})
    elif STEP in UA_STEPS:                                                                # 12-29: the judge of neck, head and arms, its observation and the start heading (values checked below), nothing else
        if [k for k in _dif if not _uaok(k)] or not any(k.startswith(".agent.upper_style") for k in _dif): raise SystemExit(f"REFUSED: {NAME} differs from {_m40.__name__} in {[k for k in _dif if not _uaok(k)][:30]}")
        print("arm and neck judge added:", f"{len(_x)} config values compared with {_m40.__name__.split('gv2t_')[-1]}, differences", _dif)
    if STEP: _wt = [f".env.reward_components.{t}.static_params.weight" for t in WSTEP[STEP][1]]
    if STEP and {t: (float(_y[k]), float(_x[k])) for t, k in zip(WSTEP[STEP][1], _wt)} != WSTEP[STEP][1]: raise SystemExit(f"REFUSED: weights {[(_y[k], _x[k]) for k in _wt]} for {NAME}, expected {WSTEP[STEP][1]}")
    if STEP in NEWOPT and ({k: (_y.get(k), _x.get(k)) for k in _dif} != {k: tuple(map(repr, v)) for k, v in NEWOPT[STEP].items()}): raise SystemExit(f"REFUSED: {NAME} differs from {_m40.__name__} in {[(k, _y.get(k), _x.get(k)) for k in _dif[:20]]}, expected {NEWOPT[STEP]}")
    if STEP in NEWTERM or STEP in NEWOPT or STEP in STREAM_STEPS or STEP in UA_STEPS or RHO: pass
    elif _dif != sorted(_sp if NOANG else _wt if KL3 or MOM15 else [".agent.amp_parameters.discriminator_mask_key", ".agent.amp_parameters.expert_min_speed", _cc + ".fixed_ratio", _cc + "{}"]): raise SystemExit(f"REFUSED: {NAME} differs from {_m40.__name__} in {_dif[:20]}")
    if STEP in NEWOPT: print("start options changed:", NEWOPT[STEP], "(control, here)", f"| {len(_x)} config values compared with {_m40.__name__.split('gv2t_')[-1]}, differences", _dif)
    elif STEP in NEWTERM or STEP in STREAM_STEPS or STEP in UA_STEPS: pass
    elif KL3 or MOM15: print("reward weights changed:", {k.split(".")[3]: (_y[k], _x[k]) for k in _wt}, "(control, here)", f"| {len(_x)} config values compared with {_m40.__name__.split('gv2t_')[-1]}, differences", _dif)
    elif NOANG: print("discriminator without the pelvis angular velocity:", f"{len(_x)} config values compared with kneefix_amp40_r1, differences", _dif)
    else: print("walk-only discriminator: mask", WD[0], "| expert min speed (m/s)", WD[1], f"| {len(_x)} config values compared with kneefix_amp40_r1, differences", _dif)
if (STEP in UA_STEPS) != hasattr(ag, "upper_style") or (STEP in UA_STEPS) != ("upper_style_obs" in env.observation_components): raise SystemExit("REFUSED: arm and neck judge outside its recipes, or missing")
if STEP in UA_STEPS:                                                                      # 12-29 judge of neck, head and arms
    _us, _sp_ = ag.upper_style, env.observation_components["upper_style_obs"].static_params
    from protomotions.envs.obs.upper_style import upper_style_ids, upper_style_dim
    if dict(_us.static) != dict(_sp_) or dict(_sp_) != upper_style_ids(rob.kinematic_info.body_names, rob.kinematic_info.dof_names, trunk_twist=AMPUP_STEPS.get(STEP, (0, 0, True))[2], whole_body=STEP in AMPFIX2 and AMPFIX2[STEP]["whole"]): raise SystemExit("REFUSED: arm and neck judge: policy and people are not described the same way")
    if (_us.share, _us.noise, tuple(_us.hidden), _us.lr, _us.grad_penalty, _us.warmup_epochs, _us.expert_min_speed) != (UA_STEPS[STEP], 0.07, (256, 128), 5e-5, 10.0, 25, 0.3) or _us.mask_key not in ag.model.in_keys or _us.obs_key not in ag.model.in_keys or not s["reset_heading_from_spawn"]: raise SystemExit(f"REFUSED: arm and neck judge {_us} / start heading {s['reset_heading_from_spawn']}")
    if (_us.obs_key, _us.mask_key, _us.batch_size, _us.replay_size, _us.value_range, _us.logit_weight_decay) != ("upper_style_obs", "amp_walk_mask", 4096, 200000, 4.0, 0.05): raise SystemExit(f"REFUSED: arm and neck judge {_us}")
    _w2 = AMPFIX2.get(STEP, dict(twist=1.0, whole=False, main=0.0, trunk={}))
    if (_us.twist_scale, _us.main_share, dict(_us.trunk_terms), sorted(_on[i] for i in _us.trunk_idx)) != (_w2["twist"], _w2["main"], _w2["trunk"], sorted(f"target {j}" for j in _rs.TRUNK_ROT) if _w2["trunk"] else []): raise SystemExit(f"REFUSED: judge options {_us}")
    if ag.reference_obs_components["disc_local_obs"].static_params.get("chain_twist_scale", 1.0) != _w2["twist"] or "chain_twist_scale" in env.observation_components["disc_local_obs"].static_params: raise SystemExit("REFUSED: main judge: people's trunk turn")
    _uo = env.observation_components["upper_style_obs"]; _uv = {k: str(v) for k, v in _uo.dynamic_vars.items()}
    if _uo.get_compute_func().__name__ != "compute_upper_style_obs_from_state" or _uv != {**{x: f"current.{x}" for x in ("rigid_body_rot", "dof_pos")}, **{f"historical_{x}": f"historical.{x}" for x in ("rigid_body_rot", "dof_pos")}}: raise SystemExit(f"REFUSED: arm and neck judge: observation {_uo.get_compute_func()} {_uv}")
    if max(_sp_["frame_steps"]) > env.num_state_history_steps: raise SystemExit("REFUSED: arm and neck judge: state history too short")
    print("arm and neck judge:", upper_style_dim(_sp_["chains"], _sp_["frame_steps"], _sp_["trunk"], _sp_.get("tilt", ())), "inputs, WHOLE BODY" if _sp_.get("tilt") else "inputs", "| people's trunk turn x", _us.twist_scale, "| share in the other outputs", _us.main_share, "| own trunk rotation signal", dict(_us.trunk_terms), "| pelvis-chest rotation", "seen" if _sp_["trunk"] else "NOT seen", "| chains", [(rob.kinematic_info.body_names[x], rob.kinematic_info.body_names[y]) for x, y in _sp_["chains"]], "| share", _us.share, "| start: command = direction the body faces")
KPM = (dict(s["v4_kpass_min_angle_deg"]), s["v4_kpass_min_angle_ramp_steps"])            # 12-22 kneefix
if KPM != (({"Knee_y": 5.0}, 3200) if KNEE_RECIPE else ({}, 0)): raise SystemExit(f"REFUSED: v4_kpass_min_angle {KPM} for {NAME}")
if KNEE_RECIPE and not (s["v4_passive"] and s["vic_law"] == "v4"): raise SystemExit("REFUSED: kneefix needs the v4 law with v4_passive")
print("knee passive subtraction at >= (deg), ramp (control steps):", KPM if KNEE_RECIPE else None)
print("focus terms", {k: w.get(k) for k in FW} if FOCUS_RECIPE else None, "| arm-shift schedule (env steps)", SHIFT_SCHED)
_ha = {k: env.reward_components["head_angular_stability"].static_params.get(k) for k in ("linear_mix", "span")}       # F5
F5 = dict(split=(s["split_score_linear_mix"], s["split_score_span"]), head_angular=(_ha["linear_mix"], _ha["span"]))
if F5 != (dict(split=(0.5, 8.0), head_angular=(0.5, 8.0)) if ALL_RECIPE else dict(split=(0.0, 8.0), head_angular=(None, None))): raise SystemExit(f"REFUSED: F5 linear slopes {F5}")
F3 = dict(discriminator_grad_penalty=ag.amp_parameters.discriminator_grad_penalty, discriminator_lr=ag.model.discriminator_optimizer.lr, discriminator_logit_weight_decay=ag.amp_parameters.discriminator_logit_weight_decay)
F3_WANT = (dict(discriminator_grad_penalty=20.0 if NOARM_GP20 else 5.0, discriminator_lr=2.5e-5, discriminator_logit_weight_decay=0.05) if LSGAN_RECIPE else dict(discriminator_grad_penalty=20.0, discriminator_lr=2.5e-5, discriminator_logit_weight_decay=0.05) if AMPFIX_RECIPE else dict(discriminator_grad_penalty=5.0, discriminator_lr=1e-4, discriminator_logit_weight_decay=0.01))
if F3 != F3_WANT: raise SystemExit(f"REFUSED: F3 discriminator settings {F3}, expected {F3_WANT}")
DLOSS = getattr(ag.amp_parameters, "discriminator_loss", "bce")                         # 12-21 LSGAN
if DLOSS != ("lsgan" if LSGAN_RECIPE else "bce"): raise SystemExit(f"REFUSED: discriminator_loss {DLOSS} for {NAME}")
TA_WANT = (0.6, 0.0) if NOAMP_RECIPE else (0.8, 0.2) if AMP20 and not AMP40 else (0.6, 0.4)                                   # 12-22 noamp: style advantage x 0
if STEP in AMPFIX2: TA_WANT = AMPFIX2[STEP]["ta"]
if STEP in AMPUP_STEPS: TA_WANT = AMPUP_STEPS[STEP][1]                                   # 12-30
if (ag.task_reward_w, ag.amp_parameters.discriminator_reward_w) != TA_WANT: raise SystemExit(f"REFUSED: task / AMP weights {ag.task_reward_w} / {ag.amp_parameters.discriminator_reward_w}, expected {TA_WANT}")
_thr, _mcb = ag.amp_parameters.discriminator_reward_threshold, ag.amp_parameters.discriminator_max_cumulative_bad_transitions   # review 12-21
if not (_thr < 0 and _mcb >= 2 ** 20): raise SystemExit(f"REFUSED: style-reward termination must be off (threshold {_thr} < 0, max bad transitions {_mcb} >= 2**20)")
print("discriminator loss", DLOSS, "| task / AMP", ag.task_reward_w, ag.amp_parameters.discriminator_reward_w, "| style-reward termination off: threshold", _thr, "max bad transitions", _mcb)
if CHAIN_RECIPE and (m.MOTION_TAG != "amass_pack_v50_r3_nosoft" or bool(getattr(m, "FRESH_DISCRIMINATOR", False)) != (AMP20 or not FOCUS3_RECIPE)): raise SystemExit("REFUSED: chainamp must use AMASS with a fresh discriminator (focus3 / kneefix: AMASS with the parent's; kneefix_amp20: fresh)")
if NOAMP_RECIPE and (m.MOTION_TAG != "ws_pack_v54" or getattr(m, "FRESH_DISCRIMINATOR", False)): raise SystemExit("REFUSED: noamp keeps focus_r1's pack and discriminator")
if ALL_RECIPE and (m.MOTION_TAG != "amass_pack_v50_r3_nosoft" or not getattr(m, "FRESH_DISCRIMINATOR", False)): raise SystemExit("REFUSED: all / allnoamp must use AMASS with a fresh discriminator")
print("F5 linear slopes", F5, "| F3 discriminator", F3, "| fresh discriminator by recipe", getattr(m, "FRESH_DISCRIMINATOR", False))
if (rob.number_of_actions, ag.model.actor.num_out, ag.model.actor.mu_model.num_out) != (59, 79, 79) or NOUT != 79: raise SystemExit(f"REFUSED: actor outputs {ag.model.actor.num_out}")
if [list(x) for x in (ag.model.actor.logstd_slices or [])] != [[59, 69, m.S_LOGSTD]] or ag.model.actor.actor_logstd != -2.9 or ag.model.actor.learnable_std: raise SystemExit(f"REFUSED: log std {ag.model.actor.logstd_slices} / {ag.model.actor.actor_logstd}")
print("VIC:", {k: s[k] for k in ("vic_law", "v4_band_margin", "tau_res_scale", "tau_ff_lowpass_s", "alpha_init", "beta_init", "alpha_steps", "beta_steps", "v4_prior_substep")}, "| rewards", VW, "| actor outputs", ag.model.actor.num_out, "s log std", m.S_LOGSTD, "| actor lr", ag.model.actor_optimizer.lr)
# ---- e01 ws344 checks
from protomotions.envs import ws344_adapter as _wa
_lay = [l.units for l in ag.model.actor.mu_model.layers]
if _lay != [2048, 1024]: raise SystemExit(f"REFUSED: actor layers {_lay}")
_adapt = True                                                            # e02: both recipes use the adapter
_fn = env.action_config["fn"]; _obsf = {k: env.observation_components[k].compute_func for k in _wa.OBS_FUNCS}
if _adapt and (_fn is not _wa.v36_workshop_pd_action or any(_obsf[k] is not f for k, f in _wa.OBS_FUNCS.items())): raise SystemExit("REFUSED: adapter not installed")
if not _adapt and (_fn is _wa.v36_workshop_pd_action or any(_obsf[k] is f for k, f in _wa.OBS_FUNCS.items())): raise SystemExit("REFUSED: noadapt recipe has the adapter")
_map = m.MAP_FILE; print("ws344 adapter", _adapt, "| map", _map, sha(_map)[:16], "| actor layers", _lay, "| disc obs func", env.observation_components["disc_local_obs" if LOCAL_RECIPE else "disc_coords_obs"].compute_func.__name__)
if list(rob.kinematic_info.dof_names) != _wa.load_map(_map)["new_dof_names"]: raise SystemExit("REFUSED: v5.4 DOF order differs from the map")
print("parent checkpoint", pck, (pman.get("checkpoint_sha256") or "")[:16])
ci = rob.control.control_info; bodies = list(rob.kinematic_info.body_names)
NOTWIST = NAME.endswith("_gv2t_allnotwist_r1")                                     # D: trunk / girdle bodies out of the discriminator
DISC_IN_PARENT = 79 if a.keep_state and AMP20 and not NOANG else 97 if FOCUS3_RECIPE else (15 * 26 - 2) * 2 + 1                       # e02: parent ws344 = whole body (777) too; focus3: a noarm run (97)
if LOCAL_RECIPE:                                                                    # 12-21: compact 2-frame local observation
    from protomotions.envs.obs import amp_local as _al
    _eo, _ro = env.observation_components["disc_local_obs"], ag.reference_obs_components["disc_local_obs"]
    if "disc_coords_obs" in env.observation_components or "disc_coords_obs" in ag.reference_obs_components or "disc_coords_obs" in ag.model.in_keys: raise SystemExit("REFUSED: lsganlocal still has disc_coords_obs")
    if _eo.compute_func is not _al.compute_amp_local_obs_from_state or _ro.compute_func is not _al.compute_amp_local_obs_from_motion_lib: raise SystemExit("REFUSED: disc_local_obs functions")
    _kb = [bodies[i] for i in _eo.static_params["key_body_ids"]]
    if _kb != list(_al.HUMAN_MODEL_V5_KEY_BODIES_NOARM_NOHEAD if AMP20 else _al.HUMAN_MODEL_V5_KEY_BODIES_NOARM if NOARM_RECIPE else _al.HUMAN_MODEL_V5_KEY_BODIES) or _eo.static_params["key_body_ids"] != _ro.static_params["key_body_ids"] or _eo.static_params["num_frames"] != 2 or _ro.static_params["num_frames"] != 2: raise SystemExit(f"REFUSED: disc_local_obs key bodies {_kb} / frames")
    if _eo.static_params.get("include_dof_vel") is not LOCAL_DOF_VEL or _ro.static_params.get("include_dof_vel") is not LOCAL_DOF_VEL: raise SystemExit(f"REFUSED: disc_local_obs include_dof_vel env {_eo.static_params.get('include_dof_vel')} / expert {_ro.static_params.get('include_dof_vel')}, expected {LOCAL_DOF_VEL}")
    _av = tuple(o.static_params.get("include_root_ang_vel", True) for o in (_eo, _ro))      # 12-24 noangvel
    if _av != (not NOANG, not NOANG): raise SystemExit(f"REFUSED: disc_local_obs include_root_ang_vel env / expert {_av} for {NAME}")
    if list(ag.model.discriminator.in_keys) != ["disc_local_obs", "cadence_cond"] or any(list(x.in_keys) != ["disc_local_obs", "cadence_cond"] for x in ag.model.discriminator.models): raise SystemExit(f"REFUSED: discriminator in_keys {ag.model.discriminator.in_keys}")
    _cp, _dd = ((_al.chain_option_ids(bodies, list(rob.kinematic_info.dof_names), _al.HUMAN_MODEL_V5_CHAIN_NOARM_NOHEAD_BODY_PAIRS if AMP20 else _al.HUMAN_MODEL_V5_CHAIN_NOARM_BODY_PAIRS, _al.HUMAN_MODEL_V5_CHAIN_NOARM_DROP_BODIES) if NOARM_RECIPE else _al.chain_option_ids(bodies, list(rob.kinematic_info.dof_names))) if CHAIN_RECIPE else (None, None))   # 12-22 chain option
    for _o in (_eo, _ro):
        _gp, _gd = _o.static_params.get("chain_body_pairs"), _o.static_params.get("drop_dof_ids")
        if ([tuple(x) for x in _gp] if _gp else None) != ([tuple(x) for x in _cp] if _cp else None) or (list(_gd) if _gd else None) != (list(_dd) if _dd else None): raise SystemExit(f"REFUSED: disc_local_obs chain option {_gp} / {_gd}")
    disc = list(_eo.static_params["key_body_ids"]); DISC_IN = 2 * _al.amp_local_frame_dim(len(rob.kinematic_info.dof_names), len(_kb), LOCAL_DOF_VEL, len(_cp or []), len(_dd or []), not NOANG) + 1
    _want_in = 73 if NOANG else 79 if AMP20 else 97 if NOARM_RECIPE else 169 if CHAIN_RECIPE else (293 if LOCAL_DOF_VEL else 175)
    if DISC_IN != _want_in: raise SystemExit(f"REFUSED: local discriminator input {DISC_IN}, expected {_want_in}")
    if NOARM_RECIPE and (len(_dd) != 45 or any(rob.kinematic_info.dof_names[i].split("_")[1] in ("Elbow", "Wrist", "Hand", "Shoulder", "Thorax") for i in range(59) if i not in set(_dd))): raise SystemExit(f"REFUSED: noarm drops {len(_dd)} DOFs or keeps an arm DOF")
    if CHAIN_RECIPE: print("disc_local_obs chain option: pairs", [(bodies[x], bodies[y]) for x, y in _cp], "| dropped DOFs", len(_dd), [rob.kinematic_info.dof_names[i] for i in _dd])
    print("disc_local_obs: key bodies", _kb, "| frames 2 | joint velocities", LOCAL_DOF_VEL, "| pelvis angular velocity", not NOANG, "| input", DISC_IN)
else:
    disc = env.observation_components["disc_coords_obs"].static_params["body_ids"]
    DISC_WANT = [i for i, b in enumerate(bodies) if b not in ("Torso", "Spine", "Chest", "Neck", "L_Thorax", "R_Thorax", "L_Shoulder", "R_Shoulder")] if NOTWIST else list(range(26))
    assert list(disc) == DISC_WANT and len(bodies) == 26 and disc == ag.reference_obs_components["disc_coords_obs"].static_params["body_ids"], (disc, DISC_WANT)
    DISC_IN = (15 * len(disc) - 2) * 2 + 1
FRESH_DISC = pathlib.Path(E["V50_MOTION"]).name != pathlib.Path((pman.get("pins") or {}).get("motion", [""])[0]).name or bool(getattr(m, "FRESH_DISCRIMINATOR", False))   # pack differs or recipe asks
if a.keep_state:                                                                     # 2026-12-26: same discriminator problem as the parent's, so its trained discriminator goes on
    if FRESH_DISC and pathlib.Path(E["V50_MOTION"]).name != pathlib.Path((pman.get("pins") or {}).get("motion", [""])[0]).name: raise SystemExit("REFUSED: --keep-state with another AMP pack than the parent's")
    if (pman.get("pins") or {}).get("motion", ["", ""])[1] != E["V50_MOTION_SHA"] or not AMP20 or PARENT_DISC_IN != DISC_IN: raise SystemExit(f"REFUSED: --keep-state needs the parent's AMP pack and discriminator input {DISC_IN} (parent {PARENT_DISC_IN})")
    if PARENT_KPASS is None or PARENT_KPASS < KPM[1]: raise SystemExit(f"REFUSED: --keep-state: the parent's knee ramp is not finished ({PARENT_KPASS} of {KPM[1]} control steps)")
    _pexp = next((pathlib.Path(y).stem for x, y in zip(pman["command"], pman["command"][1:]) if x == "--experiment-path"), None)
    _rec = lambda k: NAME.replace(f"_{STEP}_r1", f"_{k}_r1"); _chain, _k = [], STEP          # recipe steps from the parent's recipe to this one
    while _k in WSTEP and _rec(_k) != _pexp: _chain, _k = [*_chain, _k], WSTEP[_k][0]
    _same = a.resid_continue and _pexp == NAME                                            # 2026-12-30: the parent's own residual and training state go on with the same recipe; everything but the run size must still be equal (_dif below)
    if not _same and (not _chain or _rec(_k) != _pexp or any(x in NEWOPT for x in _chain)): raise SystemExit(f"REFUSED: --keep-state: parent recipe {_pexp} is not a control of {NAME} through weight steps and new terms only (steps {_chain})")
    print("recipe steps from the parent:", _chain[::-1])
    _pc = torch.load(pck.parent / "resolved_configs.pt", map_location="cpu", weights_only=False)      # the run itself, with its command line, not only its recipe
    _cc_ = {k: cfg[k] for k in ("robot", "terrain", "scene_lib", "motion_lib", "env", "agent")}; _x, _y = dict(_leaves(_cc_)), dict(_leaves({k: _pc[k] for k in _cc_}))
    _over = {".robot.simulation_params.isaaclab.fps": "240", ".robot.simulation_params.isaaclab.decimation": "8"}; _x.update({k: v for k, v in _over.items() if k in _x})            # the training command's overrides (cmd below)
    _x, _y = ({k: v for k, v in z.items() if not k.endswith("._device_ready")} for z in (_x, _y))            # set at run time, not a setting
    def _strip(v):                                                                        # same file in another worktree or under another server's DATA_ROOT (contents: SHA pins below)
        for _s in ("examples/experiments/", "protomotions/", "human-controller/output/", "human-plant-v2/output/") if isinstance(v, str) and v.lstrip("'").startswith("/") else (): v = v.split(_s, 1)[-1]
        return v
    _pp = pman.get("pins") or {}; _pd = [k for k, (_, h) in pins.items() if k in _pp and _pp[k][1] != h]
    if _pd: raise SystemExit(f"REFUSED: --keep-state: input files differ from the parent's: {_pd}")
    _dif = {k: (_y.get(k), _x.get(k)) for k in sorted(_x.keys() | _y.keys()) if _strip(_x.get(k)) != _strip(_y.get(k))}
    _ok, _nt = {".agent.batch_size", ".agent.training_max_steps", ".agent.save_epoch_checkpoint_every"}, {t for x in _chain for t in NEWTERM.get(x, {})}       # run size: launcher arguments; terms new since the parent
    for _t in {t for x in _chain for t in WSTEP[x][1]} - _nt:                                # weights: first old and last new value of the steps
        _p, _v = f".env.reward_components.{_t}.static_params.weight", [WSTEP[x][1][_t] for x in _chain[::-1] if _t in WSTEP[x][1]]
        if (float(_y[_p]), float(_x[_p])) != (_v[0][0], _v[-1][1]): raise SystemExit(f"REFUSED: --keep-state: weight {_t} {_y[_p]} -> {_x[_p]}, the steps say {_v}")
        if any(x[1] != y[0] for x, y in zip(_v, _v[1:])): raise SystemExit(f"REFUSED: --keep-state: the steps of {_t} do not follow each other {_v}")
        _ok.add(_p) if _v[0][0] != _v[-1][1] else None                                       # there and back again (pushoff_focus from A3): must be equal
        print("weight step from the parent:", _t, float(_y[_p]), "->", float(_x[_p]), "| steps", _v)
    if _nt:                                                                               # new terms: component, steering class / options, protection (each step was compared with its control above)
        _st, _pt, _n = ".env.control_components.steering", ".env.reward_curriculum.protected_terms", len(_pc["env"].reward_curriculum.protected_terms)
        _ok |= {_st + "()", _st + "{}", _st + "._target_", ".env.reward_components{}", _pt + "[]", *(f"{_pt}.{_n + i}" for i in range(len(_nt)))}
        _ok |= {k for k in _dif if k not in _y and k.startswith(tuple(f".env.reward_components.{t}" for t in _nt) + tuple(f"{_st}.{t}_" for t in _nt))}
        if tuple(_pc["env"].reward_curriculum.protected_terms) != tuple(cur["protected_terms"])[:_n] or set(cur["protected_terms"][_n:]) != {t for t in _nt if w[t] > 0}: raise SystemExit("REFUSED: --keep-state: protected terms")
    if SPLIT_STEPS & set(_chain): _ok |= {".agent()", ".agent{}", ".agent._target_"} | {k for k in _dif if k not in _y and k.startswith(".agent.split_stream")}
    if set(UA_STEPS) & set(_chain): _ok |= {k for k in _dif if _uaok(k)}
    if set(AMPUP_STEPS) & set(_chain): _ok |= {k for k in _dif if k in _amk}             # values: TA_WANT above
    if set(AMPFIX2) & set(_chain) - set(RHO_STEPS): _ok |= {k for k in _dif if _f2ok(k)}                  # values checked above
    if set(RHO_STEPS) & set(_chain): _ok |= {k for k in _dif if _rhok(k)}                # values checked above
    if (STREAM_STEPS | STREAM_TERM_STEPS) & set(_chain): _ok |= {k for k in _dif if _fsok(k)}
    if ".agent.batch_size" in _dif: _ok.add(".agent.amp_parameters.discriminator_batch_size")       # follows the batch size (smoke: 2048); at the parent's batch size it must be equal
    print("parent run's resolved configs (parent, here):", len(_y), "values, differences", _dif)
    if set(_dif) - _ok: raise SystemExit(f"REFUSED: --keep-state: the parent run differs in {sorted(set(_dif) - _ok)[:20]}")
    FRESH_DISC = False
if RHO and not a.keep_state and a.parent_run and FRESH_DISC and PARENT_DISC_IN == 777: DISC_IN_PARENT = 777      # 12-31: from the ws344 run (whole-body discriminator); nothing of its discriminator is kept
if RHO and bool(a.resid) != bool(RHO[1]): raise SystemExit(f"REFUSED: {NAME} is made for {'--resid body_hand' if RHO[1] else 'a run without --resid'}")
if AMP20 and not a.keep_state and (not FRESH_DISC or not a.parent_run or PARENT_DISC_IN != DISC_IN_PARENT): raise SystemExit(f"REFUSED: kneefix_amp20 starts a fresh discriminator from a parent run with {DISC_IN_PARENT} inputs (fresh {FRESH_DISC}, parent {PARENT_DISC_IN if a.parent_run else None})")
if FOCUS3_RECIPE and not AMP20 and (FRESH_DISC or not a.parent_run or PARENT_DISC_IN != DISC_IN): raise SystemExit(f"REFUSED: focus3 keeps the parent's discriminator: needs a parent run on the same AMP pack with {DISC_IN} discriminator inputs (fresh {FRESH_DISC}, parent {PARENT_DISC_IN if a.parent_run else None})")
print("AMP pack", pathlib.Path(E["V50_MOTION"]).name, "| parent pack", pathlib.Path((pman.get("pins") or {}).get("motion", [""])[0]).name, "| discriminator", "FRESH" if FRESH_DISC else "kept")
out = dict(experiment=EXP, recipe=NAME, parent_run=str(a.parent_run) if a.parent_run else None, parent_ckpt=str(pck) if a.parent_ckpt else None, parent_checkpoint_sha256=pman.get("checkpoint_sha256"), pm_commit=subprocess.check_output(["git", "-C", str(PM), "rev-parse", "HEAD"], text=True).strip(), k10=k10, weights=w, stage2=cur["stage2_terms"], curriculum=cur, steering=s, task_reward_w=ag.task_reward_w, amp=dataclasses.asdict(ag.amp_parameters), desync=ag.desync_initial_timeouts,
           discriminator_bodies=[bodies[i] for i in disc], discriminator_input=DISC_IN, discriminator_loss=DLOSS, discriminator_obs="disc_local_obs" if LOCAL_RECIPE else "disc_coords_obs", disc_local_include_dof_vel=LOCAL_DOF_VEL if LOCAL_RECIPE else None, ws_weight_share=_ws_share, actor_outputs=ag.model.actor.num_out, actor_logstd=ag.model.actor.actor_logstd, actor_logstd_slices=ag.model.actor.logstd_slices, vic_rewards=VW, vic_diff_from_v42=vdiff, steering_class=type(st_cfg).__name__, pins={k: [str(f), h] for k, (f, h) in pins.items()}, ws344=dict(adapter=_adapt, map=str(_map), map_sha256=sha(_map)), human_weight_share=_h_share, motion_tag=m.MOTION_TAG, focus_weights={k: w.get(k) for k in FW} if FOCUS_RECIPE else None, arm_shift_schedule=SHIFT_SCHED, f5=F5, f3=F3, fresh_discriminator=None, thorax_x=[ci["L_Thorax_x"].stiffness, ci["L_Thorax_x"].damping], envs=a.envs, batch=a.batch, steps=a.steps, seed=a.seed, physics_hz=240, solver_iterations=4)
out["fresh_discriminator"] = FRESH_DISC
RESID = None
if a.resid:                                                                          # 2026-12-26: residual on the frozen parent checkpoint; the environment must say exactly what the spec says for THIS config
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import resid_spec as _rs
    if a.resid not in _rs.SPECS: raise SystemExit(f"REFUSED: --resid {a.resid}, known {sorted(_rs.SPECS)}")
    _rows = _rs.table(env, rob, a.resid, ag.model.actor.num_out)
    if a.resid_continue:                                                             # 2026-12-27: base / root / weights of the parent's residual
        if [list(x) for x in _rows] != PARENT_RESID["weights"]: raise SystemExit(f"REFUSED: --resid-continue: weights {_rows}, the parent has {PARENT_RESID['weights']}")
        _base, _bsha, _root = PARENT_RESID["base"], PARENT_RESID["base_sha256"], PARENT_RESID.get("root")
    else: _base, _bsha, _root = str(pck), pman["checkpoint_sha256"], ",".join(f for f, _ in PARENT_CHAIN) if PARENT_RESID else None
    _want = dict(HC_RESID_BASE=_base, HC_RESID_BASE_SHA256=_bsha, HC_RESID_W="0", HC_RESID_WIDX=_rs.widx(_rows), **(dict(HC_RESID_ROOT=_root) if _root else {}), **(dict(HC_RESID_GATE=RHO[1]) if RHO else {}))
    if a.resid_continue and PARENT_RESID.get("gate") != (RHO[1] if RHO else None): raise SystemExit(f"REFUSED: --resid-continue: the parent's gate is {PARENT_RESID.get('gate')}")
    if not a.resid_continue and (PARENT_RESID or {}).get("gate"): raise SystemExit("REFUSED: a gated residual checkpoint cannot be a frozen base")
    _have = {k: v for k, v in E.items() if k.startswith("HC_RESID")}
    if dict(_have, HC_RESID_BASE=str(pathlib.Path(_have.get("HC_RESID_BASE", "")).resolve())) != _want: raise SystemExit(f"REFUSED: HC_RESID_* {_have}, expected {_want}")
    if a.resid_continue: RESID = dict({k: v for k, v in PARENT_RESID.items() if not k.startswith("continued_from")}, env=" ".join(f"{k}={v}" for k, v in _want.items()), continued_from=str(pck), continued_from_sha256=pman["checkpoint_sha256"])
    else:
        RESID = dict(spec=a.resid, base=_want["HC_RESID_BASE"], base_sha256=_want["HC_RESID_BASE_SHA256"], weights=[list(x) for x in _rows], other=0.0, **(dict(gate=RHO[1]) if RHO else {}), **(dict(root=_root, root_sha256=",".join(h for _, h in PARENT_CHAIN), root_spec=PARENT_RESID["spec"], root_weights=PARENT_RESID["weights"]) if PARENT_RESID else {}), env=" ".join(f"{k}={v}" for k, v in _want.items()))
    print("residual", a.resid, "CONTINUED from" if a.resid_continue else "on", pck, pman["checkpoint_sha256"][:16], *(["| same frozen base", _base, _bsha[:16]] if a.resid_continue else []), "| index name weight:", "; ".join(f"{i} {n} {x:g}" for i, n, x in _rows), "| every other output = the", "base's" if a.resid_continue else "parent's", *(["| the base is itself a residual", RESID["root_spec"], "on", _root, " ".join(h[:16] for h in RESID["root_sha256"].split(","))] if _root else []))
print("parent training state", "KEPT (discriminator, optimizers, advantage EMA, motion weights)" if a.keep_state else "restarted (optimizers, advantage EMA)")
out["resid"], out["keep_state"] = RESID, a.keep_state
out["upper2_focus"] = {k: w.get(k) for k in U2} if FOCUS2_RECIPE else None                       # 12-22
if FOCUS3_RECIPE: out["focus3_weights"], out["advantage_stream_balance"] = {k: w.get(k) for k in F3W}, ag.amp_parameters.advantage_stream_balance   # 12-22
if KNEE_RECIPE: out["kpass_min_angle"], out["advantage_mask_key"] = KPM, _mk
out["disc_local_chain"] = dict(pairs=[(bodies[x], bodies[y]) for x, y in _cp], dropped_dofs=[rob.kinematic_info.dof_names[i] for i in _dd]) if CHAIN_RECIPE else None
if a.json: a.json.write_text(json.dumps(out, indent=1, default=str) + "\n")
print("terms (weight, stage):", ", ".join(f"{k} {v:g} s{2 if k in cur['stage2_terms'] else 1}" for k, v in w.items())); print("arm / head ON in both stages:", {k: w[k] for k in cur["protected_terms"]})
print("curriculum", {k: cur[k] for k in ("mode", "min_epoch", "max_epoch", "fail_at_max_epoch", "speed_ratio_min", "stepping_min", "patience", "ramp_epochs")}); print("amp", {k: out["amp"][k] for k in ("discriminator_reward_w", "region_weight_key", "discriminator_replay_fix", "discriminator_reward_threshold")}, "task", ag.task_reward_w, "desync", ag.desync_initial_timeouts, "| disc bodies", len(disc), "| actor outputs", out["actor_outputs"], "| moment source", s["v4_moment_source"], "| commands = v4.2 run except tar_speed_min 0.3, cadence law", (s["cadence_f0_slope"], s["cadence_f0_intercept"]), "ratio fixed", s["cadence_ratio_fixed"], "| body", rob.human_model_profile)
if a.mode == "check": raise SystemExit(0)
run = a.output.resolve(); model = run / "models" / f"{EXP}_{'from-parent' if a.parent_run else 'fresh'}_seed{a.seed}"; (run / "configs").mkdir(parents=True, exist_ok=True); (run / "configs/check.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
extra, pinfo = [], {}
if a.parent_run:                                                        # teacher_followup.fork_checkpoint, learning rates as saved
    init = run / "configs/parent_initialization.ckpt"                     # e02: fork of the parent epoch checkpoint (e13 form)
    if not init.exists():
        st = copy.deepcopy(torch.load(pck, map_location="cpu", weights_only=False))
        st.update(epoch=0, step_count=0, run_start_time=time.time(), best_evaluated_score=None)
        if a.keep_state:                                                  # 2026-12-26
            _miss = [k for k in ("adv_mean_ema", "adv_std_ema", "running_reward_norm", "running_amp_reward_norm", "amp_region_mean", "amp_advantage_gain_ema") if st.get(k) is None] + [k for k in ("actor_optimizer", "critic_optimizer", "discriminator_optimizer", "disc_critic_optimizer") if not st[k]["state"]]
            if _miss: raise SystemExit(f"REFUSED: --keep-state: the parent checkpoint has no {_miss}")
            print("training state kept: advantage EMA", float(st["adv_mean_ema"]), float(st["adv_std_ema"]), "| AMP gain", st["amp_advantage_gain_ema"], "| actor lr", [g["lr"] for g in st["actor_optimizer"]["param_groups"]])
        else:
            for k in ("actor_optimizer", "critic_optimizer", "discriminator_optimizer", "disc_critic_optimizer"): st[k]["state"] = {}
            for k in ("adaptive_lr", "adv_mean_ema", "adv_std_ema"): st.pop(k, None)
        md = st["model"]
        if md["_discriminator.models.0.mlp.0.weight"].shape[1] != DISC_IN_PARENT or (DISC_IN != DISC_IN_PARENT and not FRESH_DISC): raise SystemExit(f"REFUSED: discriminator input parent {md['_discriminator.models.0.mlp.0.weight'].shape[1]} / recipe {DISC_IN}, expected {DISC_IN_PARENT}")
        if FRESH_DISC:                                                        # e02 gv2t_amass: same input, other real data -> fresh discriminator
            g = torch.Generator().manual_seed(a.seed)
            for k in [k for k in md if k.startswith("_discriminator.")]:
                t = md[k]
                if k.endswith("running_obs_norm.mean"): md[k] = torch.zeros(DISC_IN, dtype=t.dtype)
                elif k.endswith("running_obs_norm.var"): md[k] = torch.ones(DISC_IN, dtype=t.dtype)
                elif k.endswith("running_obs_norm.count"): md[k] = torch.ones((), dtype=t.dtype)
                elif k.endswith(".weight") or k.endswith(".bias"):
                    lay = k.rsplit(".", 1)[0]; wk = md[lay + ".weight"] if not k.endswith(".weight") else t
                    fan_in = DISC_IN if lay.endswith("mlp.0") else wk.shape[1]
                    shape = (t.shape[0], fan_in) if k.endswith(".weight") else t.shape
                    bound = 1.0 / fan_in ** 0.5                                     # nn.Linear default (kaiming_uniform a = sqrt 5; bias U(+-1/sqrt fan_in))
                    md[k] = (torch.rand(shape, generator=g, dtype=t.dtype) * 2 - 1) * bound
                else: raise SystemExit(f"REFUSED: unknown discriminator key {k}")
            print("discriminator fresh:", {k: tuple(v.shape) for k, v in md.items() if k.startswith("_discriminator.")})
            if RHO:                                                           # 2026-12-31 review: the old judge's reward scale must not set the new one's; keep mean and var as a first guess worth 25 epochs of samples
                rn = st["running_amp_reward_norm"]; print("AMP reward normaliser restarted:", {k: v.tolist() if torch.is_tensor(v) else v for k, v in rn.items() if "count" in k or "var" in k or "mean" in k})
                rn["count"] = torch.full_like(rn["count"], 25 * 2048 * 32)      # (a count of 1 would start from the tiny spread of the first steps)
        else: print("discriminator kept from the parent (same AMP pack)")
        _dlr = ag.model.discriminator_optimizer.lr; _old = [g["lr"] for g in st["discriminator_optimizer"]["param_groups"]]
        for g_ in st["discriminator_optimizer"]["param_groups"]: g_["lr"] = _dlr
        print(f"discriminator optimizer lr: saved {_old} -> recipe {_dlr}")
        no = md["_actor.mu.mlp.4.weight"].shape[0]
        if no != 79 or md["_actor.logstd"].shape[0] != 79 or md["_actor.mu.mlp.0.weight"].shape[0] != 2048: raise SystemExit(f"REFUSED: parent actor {no} outputs / first layer {md['_actor.mu.mlp.0.weight'].shape}")
        st["gv2t_fork"] = dict(parent_checkpoint=str(pck), parent_checkpoint_sha256=pman.get("checkpoint_sha256"), fresh_discriminator=FRESH_DISC)
        torch.save(st, init)
    model.mkdir(parents=True, exist_ok=True); ev = torch.load(penv[0], map_location="cpu", weights_only=False); rc0 = ev.get("reward_curriculum") or {}
    if rc0.get("stage") != 2: raise SystemExit(f"REFUSED: parent curriculum not at stage 2: {rc0}")
    vs = (ev.get("vic_schedule") or {}).get("steering") or {}
    if (vs.get("alpha"), vs.get("beta")) != (1.0, 0.0): raise SystemExit(f"REFUSED: parent VIC schedule not ended: {vs}")
    ev["reward_curriculum"] = dict(rc0, stage=2, switch_epoch=-1, streak=0, last_epoch=0)    # scale 1 from epoch 0 (ramp 0)
    env_name = f"env_{pathlib.Path(E['V50_MOTION']).name}.ckpt"            # e13: env state file name = env_<motion file name>.ckpt (base_env.get_task_id); the parent's is the AMASS pack's
    if a.keep_state:                                                      # same pack, SHA checked: the weights stay, under this run's file name
        if ev["motion_manager"].get("motion_weights") is None: raise SystemExit("REFUSED: --keep-state: no motion weights in the parent's env state")
        ev["motion_manager"]["motion_file_name"] = E["V50_MOTION"]
    else: ev["motion_manager"] = {}                                                # e13: the parent's motion weights belong to the 175-clip AMASS pack (MotionManager.load_state_dict loads nothing from an empty dict)
    if not (model / env_name).exists(): torch.save(ev, model / env_name)
    extra = ["--checkpoint", str(init)]; pinfo = dict(parent_run=str(a.parent_run), parent_checkpoint=str(pck), parent_checkpoint_sha256=pman.get("checkpoint_sha256"), initialization=str(init), initialization_sha256=sha(init), fresh_discriminator=FRESH_DISC, keep_state=a.keep_state, resid=RESID)
    if RESID: (model / "hc_residual.json").write_text(json.dumps(RESID, indent=1) + "\n")   # read by the evaluation scripts
if a.mode == "init": print("init checkpoint", init, sha(init)); raise SystemExit(0)            # 12-22: fork only, no training
cmd = [sys.executable, "-u", str(PM / "protomotions/train_agent.py"), "--robot-name", "human_model_v5_4", "--simulator", "isaaclab", "--experiment-path", str(PM / f"examples/experiments/steering/{NAME}.py"), "--experiment-name", str(model), "--motion-file", E["V50_MOTION"], "--num-envs", str(a.envs), "--batch-size", str(a.batch), "--seed", str(a.seed), "--training-max-steps", str(a.steps), *extra,
       "--overrides", "simulator.sim.fps=240", "simulator.sim.decimation=8", "simulator.sim.physx.num_position_iterations=4", "simulator.sim.physx.num_velocity_iterations=4", f"agent.save_epoch_checkpoint_every={a.ckpt_every}"]
man = lambda **k: (run / "manifest.json").write_text(json.dumps(dict(experiment=EXP, seed=a.seed, steps=a.steps, model=str(model), pm_commit=out["pm_commit"], pins=out["pins"], command=cmd, **pinfo, **k), indent=1) + "\n"); man(status="running"); (run / "configs/launch.json").write_text(json.dumps(dict(command=cmd), indent=1) + "\n")
env2 = dict(os.environ, HC_HUMAN_IMPLICIT_PD="1", HC_HUMAN_IMPLICIT_CAP_EVERY="control", OMNI_KIT_ACCEPT_EULA="YES", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONPATH=str(PM) + os.pathsep + E.get("PYTHONPATH", ""))
rc = subprocess.run(cmd, cwd=PM, env=env2).returncode; ck = model / "last.ckpt"
if not ck.is_file(): man(status="failed", reason=f"exit {rc}, no checkpoint"); raise SystemExit(1)
st = torch.load(ck, map_location="cpu", weights_only=False); bad = [k for k, v in st["model"].items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]; full = a.steps // (a.envs * 32) * a.envs * 32
ok = rc == 0 and not bad and st["step_count"] >= full
man(status="completed" if ok else "failed", epoch=st["epoch"], transitions=st["step_count"], nonfinite=bad, checkpoint_sha256=sha(ck), reason=None if ok else f"exit {rc}; {st['step_count']} of {full} transitions (time limit or failure)"); print("RUN", "completed" if ok else "failed", "epoch", st["epoch"], "transitions", st["step_count"], "nonfinite", bad); raise SystemExit(0 if ok else 1)
