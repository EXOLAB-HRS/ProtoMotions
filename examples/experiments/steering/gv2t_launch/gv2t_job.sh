#!/bin/bash
# gv2t follow-up fine-tunes (2026-12-21; human-plant-v2 output/261221/e02_teacher_v54_gv2_targets): job body, portable. Submit with
# submit_gv2t.sh (it passes the site's Slurm options); MODE=check runs on CPU with plain bash. No host path here: SITE_ENV (from
# site_env.template) gives PM_ROOT / DATA_ROOT / CKPT_ROOT / OUT_ROOT / PY; data.env gives the SHA-pinned inputs. See README.md.
# 2026-12-29 KIND ...fx16hafspkua (= ...hafspk + a judge that sees only neck, head and arms, 70 % of the head and arm signal; episodes start with the command in the direction the body faces), ...uaonly (100 %).
# 2026-12-31 the step-rate ratio rho as a real command (0.8-1.35): KIND ...fx16rho = a full fine-tune from ws344 epoch 1071 (the default INIT_CKPT; no RESID, no KEEP_STATE);
#   KIND ...hafspkuatsrho = a residual on teacher N (RESID=body_hand KEEP_STATE=1, not RESID_CONTINUE) that is switched off at rho = 1 (HC_RESID_GATE=1:0.1, set here), so N's own walking cannot change. ...rhoc32 = the same with the cadence weights doubled.
# 2026-12-30 KIND ...hafspkuart (trunk rotation outputs learn from people's rotation curves, not from the arm and neck judge), ...hafspkuats (people's pelvis-chest turn x 0.55 for both judges), ...hafspkuatswb (= that, and the second judge sees the whole body and also moves the legs); all three with knee_stiffness 12 and frontal_shape 4 in the force signal.
# 2026-12-30 KIND ...hafspkuaa60 (= ...hafspkua with task / AMP 0.4 / 0.6), ...hafspkuanta60 (= that, and the arm and neck judge does not see the pelvis-chest rotation), ...hafspkuanta80 (= ...uanta60 with 0.2 / 0.8). With RESID_CONTINUE=1 the parent's files are found by SHA-256 on any server.
# 2026-12-30 RESID=body_hand (only with ...hafspkua / ...hafspkuaonly; run name ...residbody): as hipkneeankle_upper_rot_hand + hip side / rotation, subtalar, toe and trunk lean; these learn from the task / AMP + force signal like the legs.
# 2026-12-29 KIND ...trkc8ef8fx16hafspk (= ...fx16hafs + knee_stiffness in the force signal + posture_axes and the ten forearm / hand outputs in the head and arm signal) with RESID=hipkneeankle_upper_rot_hand,
#   or RESID=upper_rot_hand (legs frozen, no force signal; run name ...residarms); ...fx16hafsks (= ...fx16hafs + knee_stiffness in the force signal only) with RESID=hipkneeankle_upper_rot. INIT_CKPT = an ...fx16hafs residual checkpoint.
# 2026-12-28 KIND ...trkc8ef8fx16hafs (= ...fx16ha + mean arm abduction and chest rotation in the head and arm signal + a separate force signal for the hip, knee and ankle outputs,
#   agents/amp/force_stream.py). Only with RESID=hipkneeankle_upper_rot KEEP_STATE=1 (hip, knee, ankle, head and arm outputs + Torso_z, Spine_z, Chest_z) and an ...fx16ha residual checkpoint as INIT_CKPT.
# 2026-12-27 KIND ...trkc8ef8fx16ha (= ...fx16 with a separate learning signal for the head and arm outputs, agents/amp/split_stream.py), ...hafx32ef16, ...hafx8 (its force weights up / down): for RESID=hipkneeankle_upper KEEP_STATE=1
#   from kaR2 last, itself a residual on a residual: HC_RESID_ROOT = "f1,f2", files found by SHA-256 at the recorded path or under CKPT_ROOT (resid_spec.locate).
# 2026-12-27 KIND kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16 (= ...trkc8ef8 with force_curve 16.0 instead of 4.0). RESID_CONTINUE=1 (needs RESID, KEEP_STATE=1 and an INIT_CKPT that is a residual checkpoint): go on training the parent's own residual,
#   HC_RESID_* = the parent's (same frozen base and root), instead of freezing the parent as a new base.
# 2026-12-26 KIND kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8 (= ...tswsx20tr with knee_curve 8.0 instead of 4.0 knee_landing_focus 1.0 instead of 3.0, pushoff_focus 4.5 instead of 1.5)
# 2026-12-26 KIND kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8 (= ...trkc8 with pushoff_focus 1.5 again + the new term effort_curve 8.0: hip moment, hip power, ankle power against people's curves now, hip / knee / ankle work of the last stride). RESID=hipkneeankle
#   (hip, knee and ankle flexion fully open). INIT_CKPT may itself be a residual checkpoint: the file it stands on is read from its hc_residual.json (HC_RESID_ROOT).
# 2026-12-26 run options, both off by default: RESID=kneeankle (residual on the frozen INIT_CKPT, resid_spec.py; run name ...resid) and KEEP_STATE=1 (continue
#   the parent's training state instead of restarting it; required by RESID; run name ...keep without RESID). See README.md.
# 2026-12-26 KIND kneefixamp40m2kc4fx4mom30up30th18tswsx20 (= ...tsw + 20 % quiet standing starts that face the command) | ...tswsx20tr (= ...tswsx20 + the thorax rotation in the lab as third part of thorax_curve)
# 2026-12-26 KIND kneefixamp40m2kc4fx4mom30up30th18tsw (= kneefixamp40m2kc4fx4mom30up30th18 with the same step) | kneefixamp40m2kc4fx4mom30up30th18tswkc6 | kneefixamp40m2kc4fx4mom30up30th18hdtswkc6 (= ...tsw | ...hdtsw with knee_curve 6.0 instead of 4.0 and knee_landing_focus 1.0 instead of 3.0; same weight sum)
# 2026-12-26 KIND kneefixamp40m2kc4fx4mom30up30th18hdtsw | ...hdss20sqtsw (= ...hd | ...hdss20sq with thorax_curve 3.2 instead of thorax_focus (1.8 -> 0.1) and half of upper3_focus; same weight sum)
# 2026-12-26 KIND kneefixamp40m2kc4fx4mom30up30th18hd (C2, start heading option) and ...hdss20 (+ 20 % quiet standing starts) and ...hdss20sq (+ force_curve scores quiet standing under a stand command)
# 2026-12-25 KIND kneefixamp40m2kc4fx4mom30up30th18tc2 (= kneefixamp40m2kc4fx4mom30up30th18tc4 with thorax_curve weight 2.0 instead of 4.0).
# 2026-12-25 KIND kneefixamp40m2kc4fx4mom30up30th18ac4 (= kneefixamp40m2kc4fx4mom30up30th18 + the new term ankle_curve, weight 4.0: ankle angle and net
#   ankle moment against people's curves now) | kneefixamp40m2kc4fx4mom30up30th18tc4ac4 (the same on kneefixamp40m2kc4fx4mom30up30th18tc4).
# 2026-12-25 KIND kneefixamp40m2kc4fx4mom30up30th18tc4 (= kneefixamp40m2kc4fx4mom30up30th18 + the new term thorax_curve, weight 4.0: thorax against
#   pelvis rotation and thorax tilt against people's curves now).
# 2026-12-25 KIND kneefixamp40m2kc4fx4mom30up30th18 (= kneefixamp40m2kc4fx4 with human_moments 3.0 instead of 1.5, thorax_focus 1.8 instead of 0.6,
#   upper3_focus 3.0 instead of 1.5).
# 2026-12-25 KIND kneefixamp40m2po45kc4 (= kneefixamp40m2po45 + knee_curve 4.0) | kneefixamp40m2kc4fx4 (= kneefixamp40m2kc4 + the new term force_curve,
#   weight 4.0: each leg's fore-aft ground force against people's curve now) | kneefixamp40m2po45kc4fx4 (= kneefixamp40m2po45kc4 + force_curve 4.0).
# 2026-12-24 KIND kneefixamp40m2kc4 (gv2t_kneefix_amp40_m2_kc4_r1 = kneefixamp40kl3mom15 + the new term knee_curve, weight 4.0: knee flexion and net moment
#   against people's curve now).
# 2026-12-24 KIND kneefixamp40m2po45 (gv2t_kneefix_amp40_m2_po45_r1 = kneefixamp40kl3mom15 with pushoff_focus 4.5 instead of 1.5) |
#   kneefixamp40m2po45ang30up30 (= kneefixamp40m2po45 with human_angles 3.0 and upper3_focus 3.0 instead of 1.5).
# 2026-12-24 KIND kneefixamp40kl3mom15 (gv2t_kneefix_amp40_kl3_mom15_r1 = kneefixamp40kl3 with human_moments 1.5 instead of 0.5).
# 2026-12-24 KIND kneefixamp40mom15 (gv2t_kneefix_amp40_mom15_r1 = kneefixamp40 with human_moments 1.5 instead of 0.5).
# 2026-12-24 KIND kneefixamp40nav (gv2t_kneefix_amp40_noangvel_r1 = kneefixamp40 whose discriminator does not see the pelvis angular velocity, input 73).
# 2026-12-23 KIND kneefixamp40wd (gv2t_kneefix_amp40_walkdisc_r1 = kneefixamp40 whose discriminator sees walking only: no agent / replay sample under a
#   standing command, expert samples at >= 0.3 m/s).
# 2026-12-23 KIND kneefixamp40 (= kneefixamp20 with task / AMP 0.6 / 0.4) | kneefixamp40kl3 (= kneefixamp40 with knee_landing_focus 3.0).
# 2026-12-22 KIND kneefix (gv2t_kneefix_r1 = focus3 + the VIC subtracts the knee's passive stiffness at >= 5 deg flexion, 3200-step ramp; parent's
#   97-input discriminator kept) | kneefixamp20 (gv2t_kneefix_amp20_r1 = kneefix + balanced AMP 0.8 / 0.2, no AMP while standing, fresh head-less
#   79-input discriminator). INIT_CKPT as for focus3.
# 2026-12-22 KIND focus3 (gv2t_focus3_r1, AMASS: noarm gp20 + pushoff / upper3 / impedance focus + frontal_shape) | focus3ampbal (= focus3 with the
#   AMP advantage scaled to the task advantage). Both KEEP the parent's discriminator: INIT_CKPT must be a noarm (97-input) run's checkpoint;
#   MODE=smoke needs INIT_CKPT / INIT_SHA too (the ws344 default has 777 inputs and is refused).
# 2026-12-22 KIND focus2chainampnoarmgp20 (gv2t_focus2_chainamp_noarm_gp20_r1, AMASS; = noarm with discriminator grad penalty 20).
# 2026-12-22 KIND focus2chainampnoarm (gv2t_focus2_chainamp_noarm_r1, AMASS; discriminator sees no arm, input 97).
# 2026-12-22 KIND focus2chainamp (gv2t_focus2_chainamp_r1, AMASS) | focus2noamp (gv2t_focus2_noamp_r1, ws pack): use via MODE=multi / main.
# KIND: all (A, gv2t_all_r1) | allnoamp (B) | focus (C, + VARIANT ws|amass) | focusns (+ VARIANT) | allnotwist (D). E = all + SEED 3203.
#       lsgan (gv2t_all_lsgan_r1: A + LSGAN discriminator) | lsganlocal (gv2t_all_lsganlocal_r1: + compact 2-frame local disc obs) | lsganlocalnv (same without joint velocities); AMASS.
# MODE=check   CPU launcher check of every recipe / pack combo.
# MODE=smoke   check + smokes (256 env, 0.5M) of SMOKE_KINDS in sequence (default "all allnoamp focus allnotwist"; focus = ws pack),
#              then (FOOTPRINT=1, default) the main-size footprint: one gv2t_all_r1 process (2048 env, batch 8192, FP_EPOCHS1 = 20
#              epochs) alone, then FP_N (2) such processes at once (FP_EPOCHS2 = 15 epochs); peak VRAM / RSS, epochs/h, env-steps/s.
# MODE=main    ONE run: KIND, VARIANT, PTAG, INIT_CKPT, INIT_SHA, SEED; STEPS 60M (~915 epochs of 2048 x 32), ckpt every 50 epochs.
# MODE=multi   several runs as separate processes on the ONE GPU of this job: RUNS="kind[:variant[:seed]] ..." (e.g.
#              RUNS="all allnoamp focus:ws allnotwist all:amass:3203"), same INIT_CKPT / INIT_SHA / PTAG / STEPS; each run has its own
#              OUT dir, seed, MASTER_PORT (a port the OS reports free), cache dirs incl. XDG_DATA_HOME (MULTI_ISOLATE_DATA, default 1) and logs (OUT_ROOT/<run>/runtime, OUT_ROOT/<run>/logs); starts are staggered by
#              MULTI_STAGGER_S (30 s); the job waits for all and fails if any failed.
# INIT_CKPT = <run>/models/<model>/epoch_NNN.ckpt (absolute or relative to CKPT_ROOT); the parent run dir is derived from it
#   (needs <run>/manifest.json and exactly one <run>/models/<model>/env_*.ckpt). Smoke default: the ws344 epoch_1071 checkpoint.
set -uo pipefail
: "${SITE_ENV:?SITE_ENV=<site env file>}"; source "$SITE_ENV"
: "${PM_ROOT:?}" "${DATA_ROOT:?}" "${CKPT_ROOT:?}" "${OUT_ROOT:?}" "${PY:?}"
K=$PM_ROOT/examples/experiments/steering/gv2t_launch; V=$OUT_ROOT/logs; mkdir -p $V
SEED=${SEED:-3202}; MODE=${MODE:-smoke}; STEPS=${STEPS:-60000000}; J=${SLURM_JOB_ID:-0}
die() { echo "REFUSED / FAILED: $*"; exit 3; }
INIT_GIVEN=${INIT_CKPT:+1}${INIT_SHA:+1}
INIT_CKPT=${INIT_CKPT:-e01_workshop_policy_v54_ft/ft-ws344armsym1-to-v54-r1-s3202/models/ft-ws344armsym1-to-v54-r1_from-parent_seed3202/epoch_1071.ckpt}
INIT_SHA=${INIT_SHA:-27df51a9639a75e81ecfdefa932ca65d724863cc6e4b643e716e8acd75f63840}
[[ $INIT_CKPT == /* ]] || INIT_CKPT=$CKPT_ROOT/$INIT_CKPT
[[ -f $INIT_CKPT ]] || die "INIT_CKPT $INIT_CKPT"
[[ $(sha256sum $INIT_CKPT | cut -d' ' -f1) == $INIT_SHA ]] || die "INIT_CKPT SHA differs from INIT_SHA"
PR=$(dirname $(dirname $(dirname $INIT_CKPT))); [[ -f $PR/manifest.json ]] || die "no manifest.json in the parent run $PR"
echo "init $INIT_CKPT ${INIT_SHA:0:16} | parent run $PR"
for v in $(compgen -e | grep -E '^HC_(TRAIN_ARM|ARM_FIX|RESID|V42|RB1|V40|SMOKE|FF_DISTILL|VIC)'); do unset $v; done       # old-body switches
export PROTOMOTIONS_HUMAN_MODEL_CUDA_GRAPH=1 PROTOMOTIONS_DISABLE_CUDNN=1
[[ -n ${EXTRA_LD_LIBRARY_PATH:-} ]] && export LD_LIBRARY_PATH=$EXTRA_LD_LIBRARY_PATH:${LD_LIBRARY_PATH:-}
[[ -n ${EXTRA_PATH:-} ]] && export PATH=$EXTRA_PATH:$PATH
HEAD=$(git -C $PM_ROOT rev-parse HEAD) || die "PM_ROOT is not a git checkout"
[[ -z ${PM_COMMIT:-} || $HEAD == $PM_COMMIT ]] || die "PM_ROOT HEAD ${HEAD:0:7} != PM_COMMIT ${PM_COMMIT:0:7}"
[[ -z $(git -C $PM_ROOT status --porcelain | grep -v '^??') ]] || die "ProtoMotions has uncommitted changes"
RUN_ARGS=(); NSUF=""; export RESID=${RESID:-} KEEP_STATE=${KEEP_STATE:-0}                  # 2026-12-26 opt-in run options (HC_RESID_* of the caller was unset above)
[[ $KEEP_STATE == 1 ]] && { RUN_ARGS+=(--keep-state); NSUF=keep; }
if [[ -n $RESID ]]; then
  [[ $INIT_GIVEN == 11 && $KEEP_STATE == 1 ]] || die "RESID needs INIT_CKPT, INIT_SHA and KEEP_STATE=1"
  W=$(CUDA_VISIBLE_DEVICES= $PY $K/resid_spec.py --resolved $(dirname $INIT_CKPT)/resolved_configs.pt --spec $RESID 2> $V/resid_spec_$J.log) || { tail -5 $V/resid_spec_$J.log; die "RESID $RESID"; }
  grep "^.resid_spec" $V/resid_spec_$J.log
  export HC_RESID_BASE=$(readlink -f $INIT_CKPT) HC_RESID_BASE_SHA256=$INIT_SHA HC_RESID_W=0 HC_RESID_WIDX=${W##*$'\n'}
  HJ=$(dirname $INIT_CKPT)/hc_residual.json; [[ -f $HJ ]] && { RT_=$(CKPT_ROOT=$CKPT_ROOT $PY $K/resid_spec.py --roots $HJ) || die "files the parent stands on"; export HC_RESID_ROOT=$RT_; }      # parent = a residual run; 2026-12-27 "f1,f2" when f1 is one too
  if [[ ${RESID_CONTINUE:-0} == 1 ]]; then                                    # 2026-12-27: base, SHA and root of the parent's own residual (the launcher checks files, marks and weights)
    [[ -f $HJ ]] || die "RESID_CONTINUE needs a parent with hc_residual.json"
    unset HC_RESID_ROOT; for kv in $($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['env'])" $HJ); do [[ $kv == HC_RESID_* ]] || die "hc_residual.json env $kv"; export "$kv"; done
    RT_=$(CKPT_ROOT=$CKPT_ROOT $PY $K/resid_spec.py --roots $HJ) || die "files the parent stands on"; export HC_RESID_BASE=${RT_%%,*}; [[ -z ${HC_RESID_ROOT:-} ]] || export HC_RESID_ROOT=${RT_#*,}      # 12-30: where they are on this server
    [[ $HC_RESID_WIDX == "${W##*$'\n'}" ]] || die "RESID $RESID: weights ${W##*$'\n'}, the parent has $HC_RESID_WIDX"; RUN_ARGS+=(--resid-continue)
  fi
  case " ${KIND:-} ${CHECK_KINDS:-} ${SMOKE_KINDS:-} " in *"hafspkuatsrho "*|*"hafspkuatsrhoc32 "*) export HC_RESID_GATE=1:0.1; echo "residual x clamp(|rho - 1| / 0.1, 0, 1): HC_RESID_GATE=$HC_RESID_GATE";; esac      # 2026-12-31
  RUN_ARGS+=(--resid $RESID); NSUF=resid; [[ $RESID == upper_rot_hand ]] && NSUF=residarms; [[ $RESID == body_hand ]] && NSUF=residbody; echo "residual $RESID on $HC_RESID_BASE: HC_RESID_WIDX=$HC_RESID_WIDX${HC_RESID_ROOT:+ | the parent is a residual on HC_RESID_ROOT=$HC_RESID_ROOT}"
fi
PORT0=$(( 20000 + (J % 500) * 64 + RANDOM % 32 ))                          # fallback base of the per-process MASTER_PORT (job id + random)
free_port() {   # $1 index: a port the OS reports free now (node-independent), else the fallback PORT0 + index
  local p; p=$($PY -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])" 2>/dev/null); echo ${p:-$(( PORT0 + $1 ))}; }
res() { free -h | head -3; swapon --show --noheadings; [[ -n ${SLURM_JOB_ID:-} ]] && nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader; true; }
recipe_of() { local r=mlp_human_model_v5_tc_walk33_v54_ft_gv2t; case $1 in all|allnoamp|allnotwist) echo ${r}_$1_r1;; lsgan|lsganlocal|lsganlocalnv) echo ${r}_all_$1_r1;; focus2chainamp) echo ${r}_focus2_chainamp_r1;; focus2chainampnoarm) echo ${r}_focus2_chainamp_noarm_r1;; focus2chainampnoarmgp20) echo ${r}_focus2_chainamp_noarm_gp20_r1;; focus2noamp) echo ${r}_focus2_noamp_r1;; focus3) echo ${r}_focus3_r1;; focus3ampbal) echo ${r}_focus3_ampbal_r1;; kneefix) echo ${r}_kneefix_r1;; kneefixamp20) echo ${r}_kneefix_amp20_r1;; kneefixamp40) echo ${r}_kneefix_amp40_r1;; kneefixamp40kl3) echo ${r}_kneefix_amp40_kl3_r1;; kneefixamp40wd) echo ${r}_kneefix_amp40_walkdisc_r1;; kneefixamp40nav) echo ${r}_kneefix_amp40_noangvel_r1;; kneefixamp40mom15) echo ${r}_kneefix_amp40_mom15_r1;; kneefixamp40kl3mom15) echo ${r}_kneefix_amp40_kl3_mom15_r1;; kneefixamp40m2po45) echo ${r}_kneefix_amp40_m2_po45_r1;; kneefixamp40m2po45ang30up30) echo ${r}_kneefix_amp40_m2_po45_ang30_up30_r1;; kneefixamp40m2kc4) echo ${r}_kneefix_amp40_m2_kc4_r1;; kneefixamp40m2po45kc4) echo ${r}_kneefix_amp40_m2_po45_kc4_r1;; kneefixamp40m2kc4fx4) echo ${r}_kneefix_amp40_m2_kc4_fx4_r1;; kneefixamp40m2po45kc4fx4) echo ${r}_kneefix_amp40_m2_po45_kc4_fx4_r1;; kneefixamp40m2kc4fx4mom30up30th18) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_r1;; kneefixamp40m2kc4fx4mom30up30th18tc4) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_r1;; kneefixamp40m2kc4fx4mom30up30th18tc2) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc2_r1;; kneefixamp40m2kc4fx4mom30up30th18hd) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_r1;; kneefixamp40m2kc4fx4mom30up30th18hdss20) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_r1;; kneefixamp40m2kc4fx4mom30up30th18hdtsw) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_tsw_r1;; kneefixamp40m2kc4fx4mom30up30th18hdss20sqtsw) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq_tsw_r1;; kneefixamp40m2kc4fx4mom30up30th18tsw) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_r1;; kneefixamp40m2kc4fx4mom30up30th18tswkc6) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_kc6_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16ha) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafx32ef16) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fx32_ef16_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafx8) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fx8_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafs) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspk) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkua) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuaa60) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_a60_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuanta60) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_nt_a60_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuanta80) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_nt_a80_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuart) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_rt_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuats) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuatsrho) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_rho_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuatsrhoc32) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_rho_c32_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16rho) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_rho_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuatswb) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_ua_ts_wb_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafspkuaonly) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_pk_uaonly_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafsks) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_kc8_ef8_fx16_ha_fs_ks_r1;; kneefixamp40m2kc4fx4mom30up30th18tswsx20tr) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tsw_sx20_tr_r1;; kneefixamp40m2kc4fx4mom30up30th18hdtswkc6) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_tsw_kc6_r1;; kneefixamp40m2kc4fx4mom30up30th18hdss20sq) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_hd_ss20_sq_r1;; kneefixamp40m2kc4fx4mom30up30th18ac4) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_ac4_r1;; kneefixamp40m2kc4fx4mom30up30th18tc4ac4) echo ${r}_kneefix_amp40_m2_kc4_fx4_mom30_up30_th18_tc4_ac4_r1;;
  focus|focusns) r=${r}_focus; [[ $1 == focusns ]] && r=${r}_noshift; [[ $2 == amass ]] && r=${r}_amass; echo ${r}_r1;; *) echo "BAD_KIND_$1";; esac; }
pack_of() { case $1 in all|allnoamp|allnotwist|lsgan|lsganlocal|lsganlocalnv|focus2chainamp|focus2chainampnoarm|focus2chainampnoarmgp20|focus3|focus3ampbal|kneefix|kneefixamp20|kneefixamp40|kneefixamp40kl3|kneefixamp40wd|kneefixamp40nav|kneefixamp40mom15|kneefixamp40kl3mom15|kneefixamp40m2*) echo amass;; focus2noamp) echo ws;; *) echo $2;; esac; }
tag_of() { case $1 in all|allnoamp|allnotwist|lsgan|lsganlocal|lsganlocalnv|focus2chainamp|focus2chainampnoarm|focus2chainampnoarmgp20|focus2noamp|focus3|focus3ampbal|kneefix|kneefixamp20|kneefixamp40|kneefixamp40kl3|kneefixamp40wd|kneefixamp40nav|kneefixamp40mom15|kneefixamp40kl3mom15|kneefixamp40m2*) echo gv2t$1$NSUF;; focus|focusns) echo gv2t$1$([[ $2 == amass ]] && echo amass)$NSUF;; esac; }

isolate() {   # $1 = run dir, $2 = process index: private caches and port so concurrent processes do not collide
  local RT=$1/runtime; mkdir -p $RT/xdg_cache $RT/inductor $RT/triton $RT/cuda_cache $RT/tmp $1/logs
  export XDG_CACHE_HOME=$RT/xdg_cache TORCHINDUCTOR_CACHE_DIR=$RT/inductor TRITON_CACHE_DIR=$RT/triton CUDA_CACHE_PATH=$RT/cuda_cache TMPDIR=$RT/tmp
  export MASTER_ADDR=127.0.0.1 MASTER_PORT=${3:-$(( PORT0 + $2 ))}        # Lightning DDP (1 device) binds MASTER_PORT; default = f(job id)
  if [[ ${MULTI_ISOLATE_DATA:-0} == 1 ]]; then mkdir -p $RT/xdg_data; export XDG_DATA_HOME=$RT/xdg_data; fi
  true
}

check_one() {   # $1 kind, $2 pack, $3 run name, $4 log dir [, $5 seed] -> CPU check json / log
  local RECIPE; RECIPE=$(recipe_of $1 $2)
  ( export AMP_PACK=$2; source $K/data.env
    CUDA_VISIBLE_DEVICES= $PY $K/launch_gv2t.py check --recipe $RECIPE --seed ${5:-$SEED} --experiment ${3%-s*} --parent-run $PR --parent-ckpt $INIT_CKPT "${RUN_ARGS[@]}" --steps $STEPS --json $4/check_$3.json > $4/check_$3.log 2>&1 \
      || { tail -5 $4/check_$3.log; die "CPU check $1 $2"; }
    echo "pm ${HEAD:0:7} $1 $2 check $RECIPE $(date -u +%FT%TZ)"
    grep -vE "Overriding|GLFW|warnings.warn" $4/check_$3.log | grep -E "focus terms|focus3 terms|advantage stream balance|walk-only discriminator|reward weights changed|start options changed|reward term added|effort curve|recipe steps|weight step from|curve terms|discriminator without|knee passive subtraction|F5 linear|discriminator loss|disc_local_obs|AMP pack|arm / head|disc bodies|^residual |parent training state|parent run.s resolved|^knee stiffness:|^posture axes|^force signal|^arm and neck judge" | cut -c1-900 )
}

train_one() {   # $1 kind, $2 pack, $3 run name, $4 out dir, $5 seed, $6 steps, $7 envs, $8 batch, $9 log file, ${10} process index
  local RECIPE; RECIPE=$(recipe_of $1 $2)                                  # optional: TMO (timeout), GAINLOG, CKPT_EVERY
  ( export AMP_PACK=$2; source $K/data.env; export RECIPE
    isolate $4 ${10:-0} ${PORT:-}
    HC_VIC_STATE_FILE=$4/logs/vicstate.json HC_VIC_GAIN_LOG=${GAINLOG:-} ${TMO:+timeout -k 30 $TMO} $PY $K/launch_gv2t.py train --recipe $RECIPE \
      --seed $5 --experiment ${3%-s*} --parent-run $PR --parent-ckpt $INIT_CKPT "${RUN_ARGS[@]}" --steps $6 --envs $7 --batch $8 --ckpt-every ${CKPT_EVERY:-50} --output $4 > $9 2>&1 )
}

proc_tree() { local p=$1; echo $p; for c in $(pgrep -P $p); do proc_tree $c; done; }
sampler() {   # $1 tsv, then label=pid=log ...: every 5 s per label: pid-tree RSS (kB), its VRAM (MiB), epochs seen; + whole GPU
  local out=$1; shift; echo -e "t\tlabel\trss_kb\tvram_mib\tepochs\tgpu_used_mib\tgpu_util" > $out
  while sleep 5; do
    local t apps g; t=$(date +%s.%N); apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
    g=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    for spec in "$@"; do
      IFS='=' read -r lab pid log <<< "$spec"; kill -0 $pid 2>/dev/null || continue
      local rss=0 vr=0 q r m
      for q in $(proc_tree $pid); do r=$(ps -o rss= -p $q 2>/dev/null | tr -d ' '); rss=$(( rss + ${r:-0} )); m=$(echo "$apps" | awk -F', *' -v q=$q '$1==q{print $2}'); vr=$(( vr + ${m:-0} )); done
      echo -e "$t\t$lab\t$rss\t$vr\t$(grep -c '\[reward_curriculum\] epoch' $log 2>/dev/null)\t${g%,*}\t${g#*,}" >> $out
    done
  done
}

multi() {   # $1 out root, $2 steps, $3 envs, $4 batch, $5 tsv (sampler) or "", then specs kind[:variant[:seed]]
  local root=$1 steps=$2 envs=$3 batch=$4 tsv=$5; shift 5; local n=$# i=0 pids=() specs=() names=() spec kd va sd pk RUN OUT
  for spec in "$@"; do
    IFS=':' read -r kd va sd <<< "$spec"; va=${va:-ws}; sd=${sd:-$SEED}; pk=$(pack_of $kd $va)
    RUN=ft-${PTAG:-ws344e1071}-to-$(tag_of $kd $pk)-r1-s$sd; OUT=$root/$RUN
    [[ -e $OUT/manifest.json ]] && die "run exists: $OUT"; mkdir -p $OUT/logs
    check_one $kd $pk $RUN $OUT/logs $sd || return 3
    local port; port=$(free_port $i)
    echo "start $RUN (process $i, MASTER_PORT $port, private XDG_DATA_HOME ${MULTI_ISOLATE_DATA:-0}) $(date -u +%T)"
    PORT=$port train_one $kd $pk $RUN $OUT $sd $steps $envs $batch $OUT/logs/train.log $i & pids+=($!); names+=($RUN); specs+=("$RUN=$!=$OUT/logs/train.log")
    i=$(( i + 1 )); if [[ $i -lt $n ]]; then sleep ${MULTI_STAGGER_S:-30}; fi
  done
  local SP=""; if [[ -n $tsv ]]; then sampler $tsv "${specs[@]}" & SP=$!; fi
  local bad=0 k rc ST
  for k in "${!pids[@]}"; do wait ${pids[$k]}; rc=$?; echo "end ${names[$k]} rc $rc $(date -u +%T)"; [[ $rc == 0 ]] || bad=1
    ST=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['status'], d.get('epoch'), d.get('reason'))" $root/${names[$k]}/manifest.json 2>/dev/null); echo "  status $ST"; done
  if [[ -n $SP ]]; then kill $SP 2>/dev/null; fi
  return $bad
}

echo "resources before"; res
PT=${PTAG:-ws344e1071}
COMBOS=("all amass" "allnoamp amass" "allnotwist amass" "lsgan amass" "lsganlocal amass" "lsganlocalnv amass" "focus ws" "focus amass" "focusns ws" "focusns amass" "focus2chainamp amass" "focus2chainampnoarm amass" "focus2chainampnoarmgp20 amass" "focus2noamp ws")
# focus3 kinds keep the parent's 97-input discriminator, so they are checked only on a parent that has one (the launcher refuses others);
# CHECK_KINDS="kind ..." checks only those kinds.
if [[ -n ${CHECK_KINDS:-} ]]; then COMBOS=(); for k in $CHECK_KINDS; do COMBOS+=("$k $(pack_of $k ws)"); done
elif [[ $PR == *chainampnoarm* || $PR == *gv2tfocus3* || $PR == *gv2tkneefix-* ]]; then COMBOS+=("focus3 amass" "focus3ampbal amass" "kneefix amass" "kneefixamp20 amass" "kneefixamp40 amass" "kneefixamp40kl3 amass" "kneefixamp40wd amass" "kneefixamp40nav amass" "kneefixamp40mom15 amass" "kneefixamp40kl3mom15 amass" "kneefixamp40m2po45 amass" "kneefixamp40m2po45ang30up30 amass" "kneefixamp40m2kc4 amass" "kneefixamp40m2po45kc4 amass" "kneefixamp40m2kc4fx4 amass" "kneefixamp40m2po45kc4fx4 amass"); else echo "focus3 / focus3ampbal / kneefix / kneefixamp20 not checked: parent run without the 97-input discriminator"; fi
if [[ $MODE == check || $MODE == smoke ]]; then
  for kv in "${COMBOS[@]}"; do set -- $kv; check_one $1 $2 ft-$PT-to-$(tag_of $1 $2)-r1-s$SEED $V || exit 3; done
  if [[ $MODE == smoke ]]; then
    for k in ${SMOKE_KINDS:-all allnoamp focus allnotwist}; do
      pk=$(pack_of $k ws); RUN=ft-$PT-to-$(tag_of $k $pk)-r1-s$SEED; S=$V/smoke_${RUN}_$J; SL=$S.log; mkdir -p $S
      echo "pm ${HEAD:0:7} $k $pk smoke $(recipe_of $k $pk) $(date -u +%FT%TZ)"
      TMO=40m GAINLOG=$V/smoke_gainlog_${RUN}_$J.npz CKPT_EVERY=20 train_one $k $pk $RUN $S $SEED ${SMOKE_STEPS:-500000} 256 2048 $SL 0 \
        || { grep -nE "Error|error:|RuntimeError" $SL | grep -v "omni\.\|GLFW" | tail -8 | cut -c1-300; die "smoke $k"; }
      ( export RECIPE=$(recipe_of $k $pk); $PY $K/smoke_check_gv2t.py $S $SL $V/smoke_gainlog_${RUN}_$J.npz ) || die "smoke check $k"
      echo "smoke $k ok job $J $(date -u +%T)"
    done
    if [[ ${FOOTPRINT:-1} == 1 ]]; then
      FR=$OUT_ROOT/footprint_$J; E1=${FP_EPOCHS1:-20}; E2=${FP_EPOCHS2:-15}; N2=${FP_N:-2}
      echo "footprint 1 x gv2t_all_r1, 2048 env, batch 8192, $E1 epochs $(date -u +%T)"
      multi $FR/one $(( E1 * 2048 * 32 )) 2048 8192 $FR/one.tsv all || echo "footprint single run failed (see $FR/one)"
      echo "footprint $N2 x gv2t_all_r1 at once, $E2 epochs $(date -u +%T)"
      SPECS=(); for x in $(seq 1 $N2); do SPECS+=("all:amass:$(( 3300 + x ))"); done
      MULTI_ISOLATE_DATA=${MULTI_ISOLATE_DATA:-1} MULTI_STAGGER_S=${FP_STAGGER_S:-5} multi $FR/n$N2 $(( E2 * 2048 * 32 )) 2048 8192 $FR/n$N2.tsv "${SPECS[@]}" || echo "footprint concurrent runs failed (see $FR/n$N2)"
      $PY $K/footprint.py $FR/one.tsv $FR/n$N2.tsv --envs 2048 --json $FR/footprint.json
    fi
  fi
elif [[ $MODE == main ]]; then
  [[ $INIT_GIVEN == 11 ]] || die "MODE=main needs INIT_CKPT and INIT_SHA (the chosen checkpoint)"
  KD=${KIND:?KIND all | allnoamp | allnotwist | lsgan | lsganlocal | lsganlocalnv | focus | focusns}; VA=${VARIANT:-ws}
  multi $OUT_ROOT $STEPS 2048 8192 "" "$KD:$VA:$SEED" || exit 3
elif [[ $MODE == multi ]]; then
  [[ $INIT_GIVEN == 11 ]] || die "MODE=multi needs INIT_CKPT and INIT_SHA (the chosen checkpoint)"
  MULTI_ISOLATE_DATA=${MULTI_ISOLATE_DATA:-1} multi $OUT_ROOT $STEPS 2048 8192 $OUT_ROOT/logs/multi_$J.tsv ${RUNS:?RUNS=\"kind[:variant[:seed]] ...\"} || exit 3
else die "MODE $MODE"; fi
echo "resources after"; res
