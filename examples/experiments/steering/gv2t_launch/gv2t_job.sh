#!/bin/bash
# gv2t follow-up fine-tunes (2026-12-21; human-plant-v2 output/261221/e02_teacher_v54_gv2_targets): job body, portable. Submit with
# submit_gv2t.sh (it passes the site's Slurm options); MODE=check runs on CPU with plain bash. No host path here: SITE_ENV (from
# site_env.template) gives PM_ROOT / DATA_ROOT / CKPT_ROOT / OUT_ROOT / PY; data.env gives the SHA-pinned inputs.
# Recipes (KIND): all = gv2t_all_r1 (F1 focus + F2 arm-shift ramp + F5 linear slopes + F3 ampfix, AMASS) | allnoamp = gv2t_allnoamp_r1
#   (F1 + F2 + F5, AMASS, default discriminator settings) | focus = gv2t_focus_r1 (F1) | focusns = gv2t_focus_noshift_r1 (F1 + F2);
#   focus / focusns take VARIANT=ws|amass (AMP pack), all / allnoamp are AMASS only.
# MODE=check: CPU launcher check of the six recipe / pack combos.  MODE=smoke: check + smokes (256 env, 0.5M) of SMOKE_KINDS in sequence
#   (default "all focus allnoamp"; focus with the ws pack).  MODE=main: KIND, VARIANT, PTAG, INIT_CKPT, INIT_SHA required; 60M
#   transitions (~915 epochs of 2048 x 32), checkpoint every 50 epochs.
# INIT_CKPT = <run>/models/<model>/epoch_NNN.ckpt (absolute or relative to CKPT_ROOT); the parent run dir is derived from it
#   (needs <run>/manifest.json and exactly one <run>/models/<model>/env_*.ckpt). Smoke default: the ws344 epoch_1071 checkpoint.
set -uo pipefail
: "${SITE_ENV:?SITE_ENV=<site env file>}"; source "$SITE_ENV"
: "${PM_ROOT:?}" "${DATA_ROOT:?}" "${CKPT_ROOT:?}" "${OUT_ROOT:?}" "${PY:?}"
K=$PM_ROOT/examples/experiments/steering/gv2t_launch; V=$OUT_ROOT/logs; mkdir -p $V
SEED=${SEED:-3202}; MODE=${MODE:-smoke}; STEPS=${STEPS:-60000000}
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
res() { free -h | head -3; swapon --show --noheadings; [[ -n ${SLURM_JOB_ID:-} ]] && nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader; true; }
recipe_of() { case $1 in all) echo mlp_human_model_v5_tc_walk33_v54_ft_gv2t_all_r1;; allnoamp) echo mlp_human_model_v5_tc_walk33_v54_ft_gv2t_allnoamp_r1;;
  focus|focusns) local r=mlp_human_model_v5_tc_walk33_v54_ft_gv2t_focus; [[ $1 == focusns ]] && r=${r}_noshift; [[ $2 == amass ]] && r=${r}_amass; echo ${r}_r1;; *) die "KIND $1";; esac; }
pack_of() { case $1 in all|allnoamp) echo amass;; *) echo $2;; esac; }
tag_of() { case $1 in all) echo gv2tall;; allnoamp) echo gv2tallnoamp;; focus) echo gv2tfocus$([[ $2 == amass ]] && echo amass);; focusns) echo gv2tfocusns$([[ $2 == amass ]] && echo amass);; esac; }

run_one() {   # $1 = kind, $2 = ws | amass, $3 = run name, $4 = check | smoke | main
  local KIND=$1 PACK RUN=$3 WHAT=$4 RECIPE; PACK=$(pack_of $1 $2); RECIPE=$(recipe_of $KIND $PACK)
  ( export AMP_PACK=$PACK; source $K/data.env; export RECIPE
    echo "pm ${HEAD:0:7} $KIND $PACK $WHAT $RECIPE $(date -u +%FT%TZ)"
    ARGS=(--seed $SEED --experiment ${RUN%-s$SEED} --parent-run $PR --parent-ckpt $INIT_CKPT)
    CUDA_VISIBLE_DEVICES= $PY $K/launch_gv2t.py check --recipe $RECIPE "${ARGS[@]}" --steps $STEPS --json $V/check_$RUN.json > $V/check_$RUN.log 2>&1 || { tail -5 $V/check_$RUN.log; die "CPU check $KIND $PACK"; }
    grep -vE "Overriding|GLFW|warnings.warn" $V/check_$RUN.log | grep -E "focus terms|F5 linear|AMP pack|arm / head" | cut -c1-600
    if [[ $WHAT == smoke ]]; then
      J=${SLURM_JOB_ID:-0}; S=$V/smoke_${RUN}_$J; SL=$S.log
      env HC_VIC_GAIN_LOG=$V/smoke_gainlog_${RUN}_$J.npz HC_VIC_STATE_FILE=$V/smoke_vicstate_${RUN}_$J.json timeout -k 30 40m $PY $K/launch_gv2t.py train --recipe $RECIPE "${ARGS[@]}" --envs 256 --batch 2048 --steps ${SMOKE_STEPS:-500000} --ckpt-every 20 --output $S > $SL 2>&1; rc=$?
      [[ $rc == 0 ]] || { grep -nE "Error|error:|RuntimeError" $SL | grep -v "omni\.\|GLFW" | tail -8 | cut -c1-300; die "smoke $KIND rc $rc"; }
      $PY $K/smoke_check_gv2t.py $S $SL $V/smoke_gainlog_${RUN}_$J.npz || die "smoke check $KIND"
      echo "smoke $KIND ok job $J $(date -u +%T)"
    elif [[ $WHAT == main ]]; then
      OUT=$OUT_ROOT/$RUN; [[ -e $OUT/manifest.json ]] && die "run exists: $OUT"
      HC_VIC_STATE_FILE=$V/vicstate_$RUN.json $PY $K/launch_gv2t.py train --recipe $RECIPE "${ARGS[@]}" --steps $STEPS --output $OUT > $V/train_$RUN.log 2>&1; echo "TRAIN_EXIT $? $(date -u +%FT%TZ)"
      ST=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['status'], d.get('reason'))" $OUT/manifest.json); echo "status $ST"
    fi )
}

echo "resources before"; res
PT=${PTAG:-ws344e1071}
if [[ $MODE == check || $MODE == smoke ]]; then
  for kv in "all amass" "allnoamp amass" "focus ws" "focus amass" "focusns ws" "focusns amass"; do set -- $kv; run_one $1 $2 ft-$PT-to-$(tag_of $1 $2)-r1-s$SEED check || exit 3; done
  if [[ $MODE == smoke ]]; then
    for k in ${SMOKE_KINDS:-all focus allnoamp}; do run_one $k ws ft-$PT-to-$(tag_of $k ws)-r1-s$SEED smoke || exit 3; done
  fi
elif [[ $MODE == main ]]; then
  [[ $INIT_GIVEN == 11 ]] || die "MODE=main needs INIT_CKPT and INIT_SHA (the chosen checkpoint)"
  KD=${KIND:?KIND all | allnoamp | focus | focusns}; VA=${VARIANT:-ws}; PT=${PTAG:?PTAG parent tag for the run name}
  run_one $KD $VA ${RUN:-ft-$PT-to-$(tag_of $KD $(pack_of $KD $VA))-r1-s$SEED} main || exit 3
else die "MODE $MODE"; fi
echo "resources after"; res
