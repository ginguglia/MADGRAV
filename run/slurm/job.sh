#!/usr/bin/env bash
# Batch job body: runs one stage with the array index as the task. Submitted by run/slurm/submit.sh.
set -euo pipefail
: "${MADGRAV_RUN_DIR:?set by run/slurm/submit.sh}"
ARGS=("$@")
if [ -n "${MADGRAV_JOB_NTASK:-}" ]; then
  T=${SLURM_ARRAY_TASK_ID:-0}
  ARGS+=(--task "$T" --ntask "$MADGRAV_JOB_NTASK")
fi
echo "[job] $(date '+%F %T') host=$(hostname) job=${SLURM_JOB_ID:-} cpus=${SLURM_CPUS_PER_TASK:-1}"
exec "$MADGRAV_RUN_DIR/stage.sh" "${ARGS[@]}" --threads "${SLURM_CPUS_PER_TASK:-1}"
