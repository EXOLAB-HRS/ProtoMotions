#!/bin/bash
# Submit the gv2t follow-up job (gv2t_job.sh) with the site's Slurm options. Usage (all settings as environment variables):
#   SITE_ENV=~/gv2t_site.env MODE=check bash submit_gv2t.sh                       # CPU checks of the six combos, no Slurm
#   SITE_ENV=~/gv2t_site.env MODE=smoke [SMOKE_KINDS="all focus allnoamp"] bash submit_gv2t.sh
#   SITE_ENV=~/gv2t_site.env MODE=main KIND=all PTAG=<parent tag> INIT_CKPT=<run>/models/<model>/epoch_NNN.ckpt INIT_SHA=<sha256> bash submit_gv2t.sh
#     KIND all | allnoamp (AMASS) | focus | focusns (+ VARIANT=ws|amass, default ws). Run name ft-<PTAG>-to-gv2t<kind>-r1-s3202.
set -euo pipefail
: "${SITE_ENV:?SITE_ENV=<site env file>}"; SITE_ENV=$(readlink -f "$SITE_ENV"); source "$SITE_ENV"
JOB=$PM_ROOT/examples/experiments/steering/gv2t_launch/gv2t_job.sh; mkdir -p $OUT_ROOT/logs
if [[ ${MODE:-smoke} == check ]]; then SITE_ENV=$SITE_ENV bash $JOB; exit; fi
T=$SLURM_TIME_SMOKE; [[ ${MODE:-smoke} == main ]] && T=$SLURM_TIME_MAIN
sbatch -p "$SLURM_PARTITION" --gres="$SLURM_GRES" -c "$SLURM_CPUS" --mem="$SLURM_MEM" -t "$T" -J "gv2t-${KIND:-${MODE:-smoke}}" \
  -o "$OUT_ROOT/logs/slurm_%j.log" ${SLURM_EXTRA:-} --export=ALL,SITE_ENV=$SITE_ENV "$JOB"
