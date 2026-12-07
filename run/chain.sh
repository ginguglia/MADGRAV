#!/usr/bin/env bash
# The two orderings of the stages. Called through run/apply.sh and run/train.sh.
#
#   run/apply.sh [options]    (A) apply the stored models to the runs
#   run/train.sh [options]    (B) fit everything from the banks on, then (A) from the selection on
#
#   --search binary|burst   which search (default binary)
#   --runs a,b,...          runs to process (default MADGRAV_RUNS)
#   --mode print|local|slurm
#        print (default)    list the stage commands in order, run nothing
#        local              run every stage in the foreground, one after the other
#        slurm              submit every stage with run/slurm/submit.sh, chained by job id
#   --from STAGE --to STAGE restrict to a range of the ordering
#   --ntask N               local mode: split array stages in N tasks run one after the other (default 1)
#   --threads N             local mode: threads or worker processes per stage (default: all cores)
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
WHAT=${1:?apply or train}; shift
SEARCH=binary; RUNS=""; MODE=print; FROM=""; TO=""; NTASK=1; THREADS=""
while [ $# -gt 0 ]; do
  case $1 in
    --search) SEARCH=$2; shift 2 ;; --runs) RUNS=$2; shift 2 ;; --mode) MODE=$2; shift 2 ;;
    --from) FROM=$2; shift 2 ;; --to) TO=$2; shift 2 ;; --ntask) NTASK=$2; shift 2 ;; --threads) THREADS=$2; shift 2 ;;
    -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option '$1'" ;;
  esac
done
case $MODE in print|local|slurm) ;; *) die "--mode must be print, local or slurm" ;; esac
case $SEARCH in binary|burst) ;; *) die "--search must be binary or burst" ;; esac
load_settings; need MADGRAV_RUNS MADGRAV_CNN_SEEDS
[ -n "$RUNS" ] || RUNS=$MADGRAV_RUNS
RUNLIST=${RUNS//,/ }; SEEDLIST=${MADGRAV_CNN_SEEDS//,/ }
for s in "$FROM" "$TO"; do [ -z "$s" ] || "$RUN_DIR/stage.sh" --resources "$s" > /dev/null || die "unknown stage '$s'"; done

declare -A JID                      # step key -> job ids (slurm mode)
STARTED=0; ENDED=0; [ -n "$FROM" ] || STARTED=1
want() {                            # is this stage inside --from .. --to
  if [ $STARTED = 0 ]; then [ "$1" = "$FROM" ] || return 1; STARTED=1; fi
  if [ $ENDED = 1 ] && [ "$1" != "$TO" ]; then return 1; fi
  [ "$1" != "$TO" ] || ENDED=1
  return 0
}
array_of() { local kind cpus mem time array per; eval "$("$RUN_DIR/stage.sh" --resources "$1")"; echo "$array"; }

# step KEY "DEP KEYS" STAGE [stage options]
step() {
  local key=$1 deps=$2 stage=$3; shift 3
  want "$stage" || return 0
  local n t d after="" id
  case $MODE in
    print|local)
      n=1; [ "$(array_of "$stage")" = 0 ] || n=$NTASK; [ "$stage" != train ] || n=5
      for ((t = 0; t < n; t++)); do
        local a=("$stage" "$@"); [ $n = 1 ] || a+=(--task "$t" --ntask "$n")
        if [ $MODE = print ]; then echo "run/stage.sh ${a[*]}"
        else "$RUN_DIR/stage.sh" "${a[@]}" ${THREADS:+--threads "$THREADS"}; fi
      done ;;
    slurm)
      for d in $deps; do [ -z "${JID[$d]:-}" ] || after="$after:${JID[$d]}"; done
      id=$("$RUN_DIR/slurm/submit.sh" "$stage" "$@" ${after:+--after "${after#:}"})
      JID[$key]="${JID[$key]:+${JID[$key]}:}$id"; echo "$key $id" ;;
  esac
}
keys() { local p=$1 r o=""; for r in $RUNLIST; do o="$o $p:$r"; done; echo "$o"; }

S=(--search "$SEARCH")
tail_steps() {                      # (A) from the selection on; $1 = keys the selection waits for
  local r
  for r in $RUNLIST; do step "select-ext:$r" "scan-ext:$r $1" select-ext --run "$r" "${S[@]}"; done
  for r in $RUNLIST; do step "maps-ext:$r" "select-ext:$r" maps-ext --run "$r" "${S[@]}"; done
  for r in $RUNLIST; do step "collect-ext:$r" "maps-ext:$r" collect-ext --run "$r" "${S[@]}"; done
  step score-ext "$(keys collect-ext) $1" score-ext "${S[@]}" --run "$RUNS"
  step thresholds "score-ext" thresholds "${S[@]}" --run "$RUNS"
  step far "thresholds" far "${S[@]}" --run "$RUNS"
  if [ "$SEARCH" = binary ]; then
    step anomaly-fit "thresholds" anomaly-fit
    step anomaly-flag "anomaly-fit" anomaly-flag
  fi
}

case $WHAT in
  apply)
    step install-models "" install-models
    for r in $RUNLIST; do step "scan:$r" "" scan --run "$r"; done
    for r in $RUNLIST; do step "scan-ext:$r" "" scan-ext --run "$r"; done
    for r in $RUNLIST; do step "select:$r" "scan:$r install-models" select --run "$r" "${S[@]}"; done
    for r in $RUNLIST; do step "maps:$r" "select:$r" maps --run "$r" "${S[@]}"; done
    for r in $RUNLIST; do step "collect-rows:$r" "maps:$r" collect-rows --run "$r" "${S[@]}"; done
    step links "$(keys collect-rows)" links "${S[@]}" --run "$RUNS"
    for r in $RUNLIST; do step "score:$r" "links" score --run "$r" "${S[@]}"; done
    step pack "$(keys score)" pack "${S[@]}" --run "$RUNS"
    tail_steps "pack" ;;
  train)
    step bank-main "" bank --part main
    if [ "$SEARCH" = binary ]; then
      step bank-low "" bank --part low
      step bank-link "bank-main bank-low" bank-link
    fi
    for r in $RUNLIST; do step "inject-first:$r" "bank-main" inject --run "$r" --search burst; done
    step inject-check-first "$(keys inject-first)" inject-check --search burst --run "$RUNS"
    if [ "$SEARCH" = binary ]; then
      for r in $RUNLIST; do step "inject:$r" "bank-link" inject --run "$r" --search binary; done
      step inject-check "$(keys inject)" inject-check --search binary --run "$RUNS"
    fi
    for r in $RUNLIST; do step "scan:$r" "" scan --run "$r"; done
    step fit "$(keys scan) inject-check-first" fit
    if [ "$SEARCH" = burst ]; then
      for r in $RUNLIST; do step "base-injmaps:$r" "fit" base-injmaps --run "$r"; done
      for r in $RUNLIST; do step "base-collectinj:$r" "base-injmaps:$r" base-collectinj --run "$r"; done
    fi
    step trees "fit inject-check $(keys base-collectinj)" trees "${S[@]}"
    for r in $RUNLIST; do step "maps:$r" "trees" maps --run "$r" "${S[@]}"; done
    for r in $RUNLIST; do step "injmaps:$r" "trees" injmaps --run "$r" "${S[@]}"; done
    for r in $RUNLIST; do step "collect:$r" "maps:$r injmaps:$r" collect --run "$r" "${S[@]}"; done
    step links "$(keys collect)" links "${S[@]}"
    for s in $SEEDLIST; do step "train:$s" "links" train --seed "$s" "${S[@]}"; done
    for s in $SEEDLIST; do step "merge" "train:$s" merge --seed "$s" "${S[@]}"; done
    step pack "merge" pack "${S[@]}" --run "$RUNS"
    for r in $RUNLIST; do step "scan-ext:$r" "" scan-ext --run "$r"; done
    tail_steps "pack" ;;
  *) die "first argument must be apply or train" ;;
esac
