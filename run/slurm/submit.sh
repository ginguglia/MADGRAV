#!/usr/bin/env bash
# Submit one stage to Slurm. The job runs run/stage.sh with the same arguments; for an array stage the
# array index becomes --task. Prints the job id on standard output, so that jobs can be chained:
#
#   a=$(run/slurm/submit.sh scan --run o4a)
#   b=$(run/slurm/submit.sh fit --after "$a")
#
#   run/slurm/submit.sh <stage> [stage options] [--ntask N] [--after ID[:ID...]] [--afterany ID[:ID...]]
#                       [--time T] [--mem M] [--cpus C] [--print]
#
# --ntask N   size of the array (default: the size listed by "run/stage.sh --resources <stage>";
#             the network fit always has 5 tasks, one per fold); --ntask 1 submits a single task
# --after     start after these jobs ended successfully; --afterany: after they ended in any state
# --print     show the sbatch command and submit nothing
#
# Settings (config/madgrav4.env or environment):
#   MADGRAV_SLURM_ACCOUNT        account (optional)
#   MADGRAV_SLURM_PARTITION_CPU  partition of the CPU stages
#   MADGRAV_SLURM_PARTITION_GPU  partition of the GPU stages (one GPU per task)
#   MADGRAV_SLURM_QOS            quality of service (optional); MADGRAV_SLURM_QOS_GPU for the GPU stages
#                                where it differs (optional)
#   MADGRAV_LOGDIR               directory of the job logs (default <MADGRAV_WORK>/logs)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../lib.sh"
[ $# -ge 1 ] || { sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
case $1 in -h|--help) sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
STAGE=$1; shift
RES=$("$RUN_DIR/stage.sh" --resources "$STAGE") || die "unknown stage '$STAGE'"
kind=""; cpus=""; mem=""; time=""; array=""; per=""
eval "$RES"

NTASK=""; AFTER=""; AFTERANY=""; PRINT=0; ARGS=(); LABEL=""
while [ $# -gt 0 ]; do
  case $1 in
    --ntask) NTASK=$2; shift 2 ;;
    --task) die "--task is set from the array index; use --ntask" ;;
    --threads) die "--threads is set from the cores of the job; use --cpus" ;;
    --after) AFTER=$2; shift 2 ;;
    --afterany) AFTERANY=$2; shift 2 ;;
    --time) time=$2; shift 2 ;;
    --mem) mem=$2; shift 2 ;;
    --cpus) cpus=$2; shift 2 ;;
    --print) PRINT=1; shift ;;
    --run|--search|--seed|--part) LABEL="$LABEL-${2//,/+}"; ARGS+=("$1" "$2"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
[ "$STAGE" = train ] && NTASK=5
[ -n "$NTASK" ] || NTASK=$array
[[ $NTASK =~ ^[0-9]+$ ]] || die "--ntask must be an integer"

load_settings; need MADGRAV_WORK
if [ "$kind" = gpu ]; then
  PART=${MADGRAV_SLURM_PARTITION_GPU:-}; QOS=${MADGRAV_SLURM_QOS_GPU:-${MADGRAV_SLURM_QOS:-}}
  [ -n "$PART" ] || die "MADGRAV_SLURM_PARTITION_GPU is not set"
else
  PART=${MADGRAV_SLURM_PARTITION_CPU:-}; QOS=${MADGRAV_SLURM_QOS:-}
  [ -n "$PART" ] || die "MADGRAV_SLURM_PARTITION_CPU is not set"
fi
LOGDIR=${MADGRAV_LOGDIR:-${MADGRAV_WORK%/}/logs}

CMD=(sbatch --parsable --export=ALL --partition="$PART" --cpus-per-task="$cpus" --time="$time" --job-name="mg4-$STAGE$LABEL")
[ -z "${MADGRAV_SLURM_ACCOUNT:-}" ] || CMD+=(--account="$MADGRAV_SLURM_ACCOUNT")
[ -z "$QOS" ] || CMD+=(--qos="$QOS")
[ -z "$mem" ] || CMD+=(--mem="$mem")
[ "$kind" != gpu ] || CMD+=(--gres=gpu:1)
DEP=""
[ -z "$AFTER" ] || DEP="afterok:$AFTER"
[ -z "$AFTERANY" ] || DEP="${DEP:+$DEP,}afterany:$AFTERANY"
[ -z "$DEP" ] || CMD+=(--dependency="$DEP" --kill-on-invalid-dep=yes)
export MADGRAV_RUN_DIR=$RUN_DIR MADGRAV_JOB_NTASK=""
if [ "$NTASK" -gt 1 ]; then
  CMD+=(--array="0-$((NTASK - 1))" --output="$LOGDIR/%x_%A_%a.log"); MADGRAV_JOB_NTASK=$NTASK
else
  CMD+=(--output="$LOGDIR/%x_%j.log")
fi
CMD+=("$HERE/job.sh" "$STAGE" "${ARGS[@]}")

if [ $PRINT = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$LOGDIR"
OUT=$("${CMD[@]}") || die "submission failed: ${CMD[*]}"
ID=${OUT%%;*}
[[ $ID =~ ^[0-9]+$ ]] || die "unexpected answer of sbatch: $OUT"
echo "$ID"
