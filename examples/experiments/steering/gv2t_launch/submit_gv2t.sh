#!/bin/bash
# Submit the gv2t follow-up job (gv2t_job.sh) with the site's Slurm options; nothing site-specific is hard-coded here. See README.md.
#   SITE_ENV=~/gv2t_site.env MODE=check bash submit_gv2t.sh                       # CPU checks of every recipe / pack combo, no Slurm
#   SITE_ENV=~/gv2t_site.env MODE=smoke bash submit_gv2t.sh                       # smokes all / allnoamp / focus / allnotwist + footprint
#   SITE_ENV=~/gv2t_site.env MODE=main KIND=all PTAG=<tag> INIT_CKPT=<ckpt> INIT_SHA=<sha256> [SEED=3203] bash submit_gv2t.sh
#   SITE_ENV=~/gv2t_site.env MODE=multi RUNS="all allnoamp focus:ws allnotwist all:amass:3203" PTAG=<tag> INIT_CKPT=<ckpt> INIT_SHA=<sha256> bash submit_gv2t.sh
# Slurm options from SITE_ENV: SLURM_PARTITION, SLURM_GRES, SLURM_EXTRA (word-split, e.g. --comment="field=robotics;appl=pytorch"),
# SLURM_TIME_<MODE> (SMOKE / MAIN / MULTI); SLURM_CPUS and SLURM_MEM are passed only when non-empty.
set -euo pipefail
: "${SITE_ENV:?SITE_ENV=<site env file>}"; SITE_ENV=$(readlink -f "$SITE_ENV"); source "$SITE_ENV"
JOB=$PM_ROOT/examples/experiments/steering/gv2t_launch/gv2t_job.sh; mkdir -p "$OUT_ROOT/logs"; M=${MODE:-smoke}
if [[ $M == check ]]; then SITE_ENV=$SITE_ENV bash "$JOB"; exit; fi
case $M in smoke) T=${SLURM_TIME_SMOKE:-}; ;; main) T=${SLURM_TIME_MAIN:-}; ;; multi) T=${SLURM_TIME_MULTI:-${SLURM_TIME_MAIN:-}}; ;; *) echo "MODE $M"; exit 3;; esac
OPT=(-p "${SLURM_PARTITION:?}" --gres="${SLURM_GRES:?}" -J "gv2t-${KIND:-$M}" -o "$OUT_ROOT/logs/slurm_%j.log")
[[ -n $T ]] && OPT+=(-t "$T")
[[ -n ${SLURM_CPUS:-} ]] && OPT+=(-c "$SLURM_CPUS")
[[ -n ${SLURM_MEM:-} ]] && OPT+=(--mem="$SLURM_MEM")
eval "EXTRA=(${SLURM_EXTRA:-})"                                             # keeps quoted values such as --comment="a;b"
echo sbatch "${OPT[@]}" "${EXTRA[@]}" --export=ALL,SITE_ENV=$SITE_ENV "$JOB"
sbatch "${OPT[@]}" "${EXTRA[@]}" --export=ALL,SITE_ENV=$SITE_ENV "$JOB"
