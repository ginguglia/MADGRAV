#!/usr/bin/env bash
# Run one stage of MADGRAV 4 in the foreground. No batch system is used; an array stage is split with
# --task T --ntask N (task T handles the chunks, files or folds with index % N == T).
#
#   run/stage.sh <stage> [--run R] [--search binary|burst] [--task T --ntask N] [--seed S]
#                        [--threads N] [--dry-run] [--allow-env]
#   run/stage.sh --list              stage names
#   run/stage.sh --resources <stage> resources and array size a batch wrapper should request
#
# Settings come from config/madgrav4.env (or the file named by MADGRAV_CONFIG); a variable already in the
# environment wins. The stage unsets every variable it owns, exports the set listed for it in
# SETTINGS_PER_STAGE.md and runs "$MADGRAV_PYTHON <module>.py ..." from the code directory.
# --dry-run prints the exported variables and the commands and runs nothing.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

STAGES="install-models bank bank-link scan scan-ext inject inject-check fit base-injmaps base-collectinj
trees maps injmaps collect links train merge pack select collect-rows score select-ext maps-ext collect-ext score-ext thresholds far
compare anomaly-fit anomaly-flag"

# kind (cpu|gpu), cores, memory, time limit, default array size (0 = single task), unit of one call
resources() {
  case $1 in
    install-models)  echo "kind=cpu cpus=1 mem=4G time=00:10:00 array=0 per=once" ;;
    bank)            echo "kind=cpu cpus=1 mem=16G time=03:00:00 array=25 per=part" ;;
    bank-link)       echo "kind=cpu cpus=1 mem=4G time=00:10:00 array=0 per=once" ;;
    scan)            echo "kind=cpu cpus=6 mem=64G time=06:00:00 array=120 per=run" ;;
    scan-ext)        echo "kind=cpu cpus=6 mem=96G time=08:00:00 array=120 per=run" ;;
    inject)          echo "kind=cpu cpus=6 mem=64G time=03:00:00 array=10 per=run" ;;
    inject-check)    echo "kind=cpu cpus=6 mem=160G time=06:00:00 array=0 per=search" ;;
    fit)             echo "kind=cpu cpus=16 mem=400G time=10:00:00 array=0 per=once" ;;
    base-injmaps)    echo "kind=cpu cpus=1 mem=12G time=06:00:00 array=40 per=run" ;;
    base-collectinj) echo "kind=cpu cpus=16 mem=160G time=03:00:00 array=0 per=run" ;;
    trees)           echo "kind=cpu cpus=16 mem=400G time=04:00:00 array=0 per=search" ;;
    maps)            echo "kind=cpu cpus=1 mem=12G time=06:00:00 array=40 per=run" ;;
    injmaps)         echo "kind=cpu cpus=1 mem=12G time=06:00:00 array=40 per=run" ;;
    collect)         echo "kind=cpu cpus=16 mem=160G time=03:00:00 array=0 per=run" ;;
    links)           echo "kind=cpu cpus=16 mem=160G time=01:00:00 array=0 per=search" ;;
    train)           echo "kind=gpu cpus=1 mem= time=01:00:00 array=5 per=seed" ;;
    merge)           echo "kind=cpu cpus=16 mem=160G time=00:20:00 array=0 per=seed" ;;
    pack)            echo "kind=cpu cpus=16 mem=160G time=02:00:00 array=0 per=search" ;;
    select)          echo "kind=cpu cpus=16 mem=160G time=01:00:00 array=0 per=run" ;;
    collect-rows)    echo "kind=cpu cpus=16 mem=160G time=03:00:00 array=0 per=run" ;;
    score)           echo "kind=gpu cpus=1 mem= time=01:00:00 array=0 per=run" ;;
    select-ext)      echo "kind=cpu cpus=16 mem=400G time=06:00:00 array=0 per=run" ;;
    maps-ext)        echo "kind=cpu cpus=1 mem=12G time=10:00:00 array=160 per=run" ;;
    collect-ext)     echo "kind=cpu cpus=16 mem=160G time=03:00:00 array=0 per=run" ;;
    score-ext)       echo "kind=gpu cpus=1 mem= time=02:00:00 array=0 per=search" ;;
    thresholds)      echo "kind=cpu cpus=16 mem=24G time=02:00:00 array=0 per=search" ;;
    far)             echo "kind=cpu cpus=16 mem=24G time=02:00:00 array=0 per=search" ;;
    compare)         echo "kind=cpu cpus=16 mem=24G time=02:00:00 array=0 per=once" ;;
    anomaly-fit)     echo "kind=gpu cpus=1 mem=160G time=02:00:00 array=0 per=once" ;;
    anomaly-flag)    echo "kind=cpu cpus=16 mem=24G time=00:30:00 array=0 per=once" ;;
    *) return 1 ;;
  esac
}

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; echo; echo "stages: $(echo $STAGES)"; }

[ $# -ge 1 ] || { usage; exit 2; }
case $1 in
  -h|--help) usage; exit 0 ;;
  --list) echo $STAGES | tr ' ' '\n'; exit 0 ;;
  --resources) resources "${2:-}" || die "unknown stage '${2:-}'"; exit 0 ;;
esac
STAGE=$1; shift
resources "$STAGE" > /dev/null || die "unknown stage '$STAGE' (run/stage.sh --list)"

RUN=""; SEARCH=binary; TASK=0; NTASK=1; SEED=0; PART=main; THREADS=""; DRY=0; ALLOW=0; ALLCAND=0; STAT_A=""; STAT_B=""; PASS=()
while [ $# -gt 0 ]; do
  case $1 in
    --run) RUN=$2; shift 2 ;;
    --search) SEARCH=$2; shift 2 ;;
    --task) TASK=$2; shift 2 ;;
    --ntask) NTASK=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    --part) PART=$2; shift 2 ;;
    --threads) THREADS=$2; shift 2 ;;
    --a) STAT_A=$2; shift 2 ;;
    --b) STAT_B=$2; shift 2 ;;
    --all-candidates) ALLCAND=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --allow-env) ALLOW=1; shift ;;
    --copy|--link|--force) PASS+=("$1"); shift ;;
    *) die "unknown option '$1'" ;;
  esac
done
case $SEARCH in binary|burst) ;; *) die "--search must be binary or burst" ;; esac
[[ $TASK =~ ^[0-9]+$ && $NTASK =~ ^[1-9][0-9]*$ ]] || die "--task and --ntask must be integers"
[ -n "$THREADS" ] || THREADS=$(nproc)

if [ "$STAGE" = install-models ]; then
  [ $DRY = 1 ] && PASS+=(--dry-run)
  exec "$RUN_DIR/install_models.sh" "${PASS[@]}"
fi

load_settings
need MADGRAV_DATA MADGRAV_WORK MADGRAV_EVENTS MADGRAV_RUNS MADGRAV_NSLIDES MADGRAV_CNN_SEEDS \
     COH_NXE_FLOOR CMX_NXE_REC CMX_FAST COH_P_BANK COHPOOL_TRAIN COHPOOL_NOCAT \
     BINARY_TAG BINARY_BANK_DIR BINARY_INJ_PASS BINARY_BANK_FRAC BINARY_BANK_MASS \
     BURST_TAG BURST_BANK_DIR BURST_INJ_PASS BURST_BANK_FRAC SIGAE_TAG
PY=${MADGRAV_PYTHON:-python}
PY_BANK=${MADGRAV_PYTHON_BANK:-$PY}          # interpreter with PyCBC, for the waveform banks
WORK=${MADGRAV_WORK%/}

# Variables that no stage of the released configuration sets. One of them left in the shell (or written in
# the settings file) would change a result without any message from the code.
FOREIGN="COH_GLITCH COH_INJ_SEED COH_ASD_TAG COH_SNR_GRID COH_NXE_MIN COH_PHYS COH_TCORR COH_MARGIN NT_SUBNET
CMX_STRIDE CMX_INJ_STRIDE CMX_LAG COHPOOL_DRAW COHPOOL_DROP_KIND COHPOOL_DROP_BANK COHPOOL_KIND_DIR COHPOOL_XNEG
COHPOOL_XPOS COHPOOL_XNEG_W COHPOOL_XPOS_DROP XS_RUNS XS_OUT"
if [ $ALLOW = 0 ]; then
  for v in $FOREIGN; do [ -z "${!v:-}" ] || die "$v is set; it is not part of the released configuration (unset it, or pass --allow-env)"; done
fi

# Released values, read before the stage-owned variables are cleared.
FLOOR=$COH_NXE_FLOOR; REC=$CMX_NXE_REC; FAST=$CMX_FAST; PBANK=$COH_P_BANK; TRAIN=$COHPOOL_TRAIN; NOCAT=$COHPOOL_NOCAT
AE_TAG=$SIGAE_TAG; NSLIDES=$MADGRAV_NSLIDES; RUNS_CSV=$MADGRAV_RUNS
FIRST_TAG=${MADGRAV_FIRST_TAG:-cml}          # tag of the seed scan (zero lag + slides 1-30) and of the first fit
FIRST_PASS=${MADGRAV_FIRST_INJ_PASS:-$BURST_INJ_PASS}   # injection pass of the first fit
FIRST_BANK=${MADGRAV_FIRST_BANK_DIR:-$BURST_BANK_DIR}   # its binary bank, under MADGRAV_WORK
RATE_FROM=${MADGRAV_RATE_FROM:-p4n}          # trees file that gives the prefilter rate of the first fit
EXT_TAG=${MADGRAV_EXT_TAG:-cl320}            # tag of the seed scan of slides 31-<MADGRAV_NSLIDES>
NFIRST=30                                    # slides of the first scan (fixed in xs320.py)
AE_BS=${MADGRAV_SIGAE_BS:-bsf}; AE_LOUD=${MADGRAV_SIGAE_LOUD:-ldf}
if [ "$SEARCH" = binary ]; then
  S_TAG=$BINARY_TAG; S_PASS=$BINARY_INJ_PASS; S_BANK=$WORK/$BINARY_BANK_DIR; S_BF=$BINARY_BANK_FRAC; S_BM=$BINARY_BANK_MASS
else
  S_TAG=$BURST_TAG; S_PASS=$BURST_INJ_PASS; S_BANK=$WORK/$BURST_BANK_DIR; S_BF=$BURST_BANK_FRAC; S_BM=""
fi
IFS=, read -ra SEEDS <<< "$MADGRAV_CNN_SEEDS"
seedtag() { if [ "$1" = 0 ]; then echo "$S_TAG"; else echo "$S_TAG$1"; fi; }
MODELS=""; for s in "${SEEDS[@]}"; do MODELS="$MODELS,$(seedtag "$s")"; done; MODELS=${MODELS#,}
S_STAT="${S_TAG}m${#SEEDS[@]}"               # statistic = mean of the networks of the seeds
S_XTAG="$EXT_TAG${S_TAG: -1}"                # rows of slides 31-<NSLIDES> selected by the trees of the search
[[ $S_PASS == *_inj && $FIRST_PASS == *_inj ]] || die "an injection pass must be named <name>_inj"

OWNED="COHPOOL_TAG COHPOOL_TRAIN COHPOOL_NOCAT COHPOOL_INJ COHPOOL_RATE_FROM COHPOOL_SEED COHPOOL_BANK_FRAC COHPOOL_BANK_MASS
COHPOOL_BIN_SHARE COH_NXE_FLOOR CMX_NXE_REC CMX_EXT_ZL CMX_FAST CMX_INJ_TAG CMX_INJ_NOIDENT COH_P_BANK COH_BANK_CBC
TS_TAG TS_BF TS_BM TS_BASE TS_INJ XS_TAG XS_TREES XS_STAT XS_SCAN XS_NMAX XS_ALLCAND
SIGAE_STAT SIGAE_BASE SIGAE_BS SIGAE_LOUD SIGAE_TAG SIGAE_THR_JSON BANK_EDGES BANK_PBIN
OMP_NUM_THREADS MKL_NUM_THREADS"
unset $OWNED

ENVV=(); CMDS=()
E() { export "$1=$2"; ENVV+=("$1=$2"); }
C() { CMDS+=("$(printf '%q ' "$@")"); }
need_run() { [ -n "$RUN" ] || die "stage $STAGE needs --run"; }
threads_one() { E OMP_NUM_THREADS 1; E MKL_NUM_THREADS 1; }
threads_all() { E OMP_NUM_THREADS "$THREADS"; E MKL_NUM_THREADS "$THREADS"; }
lt_arg() { LT=(); [ -f "$WORK/nettrig/lt_$RUN/chunks.json" ] || LT=(--lt "$WORK/cohchan/$RUN"); }

env_first() {      # seed scan of slides 0-30, first fit and its injection tables
  E COHPOOL_TAG "$FIRST_TAG"; E COHPOOL_TRAIN "$TRAIN"; E COHPOOL_NOCAT "$NOCAT"; E COHPOOL_INJ "$FIRST_PASS"
  E COHPOOL_RATE_FROM "$RATE_FROM"; E COH_NXE_FLOOR "$FLOOR"; E CMX_NXE_REC "$REC"; E CMX_EXT_ZL 1
  E COH_P_BANK "$PBANK"; E COH_BANK_CBC "$WORK/$FIRST_BANK"
}
env_search() {     # final trees, maps, networks of one search
  E COHPOOL_TRAIN "$TRAIN"; E COHPOOL_NOCAT "$NOCAT"; E COHPOOL_INJ "$S_PASS"; E TS_INJ "$S_PASS"
  E COH_P_BANK "$PBANK"; E COH_BANK_CBC "$S_BANK"; E COH_NXE_FLOOR "$FLOOR"
}
env_train() {
  E COHPOOL_TAG "$(seedtag "$SEED")"; E COHPOOL_SEED "$SEED"; E COHPOOL_BANK_FRAC "$S_BF"
  [ -z "$S_BM" ] || E COHPOOL_BANK_MASS "$S_BM"
  E COHPOOL_BIN_SHARE 0
}
env_ext() { E XS_SCAN "$EXT_TAG"; E XS_NMAX "$NSLIDES"; }
env_read() { env_ext; E XS_TAG "$S_XTAG"; E XS_TREES "$S_TAG"; E XS_STAT "$S_STAT"; }
env_anomaly() {
  [ "$SEARCH" = binary ] || die "the anomaly flag is defined for the binary search"
  E SIGAE_STAT "$S_STAT"; E SIGAE_BASE "$S_TAG"; E SIGAE_BS "$AE_BS"; E SIGAE_LOUD "$AE_LOUD"; E SIGAE_TAG "$AE_TAG"
  E SIGAE_THR_JSON "${MADGRAV_SIGAE_THR_JSON:-$WORK/readout/xs320_$S_STAT.json}"    # written by the stage thresholds
}

E MADGRAV_ROOT "$MADGRAV_DATA"
E MADGRAV_RUNS "${RUN:-$RUNS_CSV}"; E MADGRAV_FIRST_TAG "$FIRST_TAG"
case $STAGE in
  bank)            # waveform files k with k % NTASK == TASK; main = 20-700 Msun, low = 10-20 Msun
    case $PART in
      main) NFILE=100; OUT=$WORK/$FIRST_BANK; BSEED=20261202 ;;
      low)  NFILE=8; OUT=$WORK/$BINARY_BANK_DIR/bank10; BSEED=20261206; E BANK_EDGES 10,20; E BANK_PBIN 1 ;;
      *) die "--part must be main or low" ;;
    esac
    threads_one
    for ((k = 0; k < NFILE; k++)); do
      [ $((k % NTASK)) = "$TASK" ] && C "$PY_BANK" gen_bank.py --out "$OUT" --file "$k" --n 1024 --seed "$BSEED"
    done ;;
  bank-link)       # the binary bank of the binary search = main bank + low-mass files
    C mkdir -p "$WORK/$BINARY_BANK_DIR"
    [ -e "$WORK/$BINARY_BANK_DIR/$FIRST_BANK" ] || C ln -s "$WORK/$FIRST_BANK" "$WORK/$BINARY_BANK_DIR/$FIRST_BANK" ;;
  scan)            # zero lag and slides 1-30
    need_run; env_first; E CMX_FAST 0; threads_one
    C "$PY" cmx_scan.py ext --run "$RUN" --task "$TASK" --ntask "$NTASK" --nproc "$THREADS" --j0 1 --j1 "$NFIRST" --xtag "$FIRST_TAG" ;;
  scan-ext)        # slides 31-<MADGRAV_NSLIDES>, no zero lag
    need_run; E COH_NXE_FLOOR "$FLOOR"; E CMX_NXE_REC "$REC"; E CMX_FAST "$FAST"; threads_one
    C "$PY" cmx_scan.py ext --run "$RUN" --task "$TASK" --ntask "$NTASK" --nproc "$THREADS" --j0 $((NFIRST + 1)) --j1 "$NSLIDES" --xtag "$EXT_TAG" ;;
  inject)          # injection pass of the search through the seed stage
    need_run; E CMX_INJ_TAG "${S_PASS%_inj}"; E CMX_INJ_NOIDENT 1; E COH_P_BANK "$PBANK"; E COH_BANK_CBC "$S_BANK"; threads_one
    C "$PY" cmx_scan.py inj --run "$RUN" --task "$TASK" --ntask "$NTASK" --nproc "$THREADS" ;;
  inject-check)
    E CMX_INJ_TAG "${S_PASS%_inj}"; E CMX_INJ_NOIDENT 1; E COH_P_BANK "$PBANK"; E COH_BANK_CBC "$S_BANK"; threads_one
    C "$PY" cmx_scan.py check --run "${RUN:-$RUNS_CSV}" ;;
  fit)             # first trees and prefilter on the rows of the seed scan
    env_first; threads_all
    C "$PY" pool.py fit ;;
  base-injmaps)    # injection maps under the first trees (burst search: its trees read their injection table)
    need_run; env_first; threads_one
    C "$PY" pool.py injmaps --run "$RUN" --task "$TASK" --ntask "$NTASK" ;;
  base-collectinj)
    need_run; env_first; threads_all
    C "$PY" pool.py collectinj --run "$RUN" ;;
  trees)           # final trees of the search and the selected rows of slides 0-30
    env_search; E TS_TAG "$S_TAG"; E TS_BF "$S_BF"; [ -z "$S_BM" ] || E TS_BM "$S_BM"; E TS_BASE "$FIRST_TAG"; threads_all
    C "$PY" treesel.py ;;
  maps)
    need_run; env_search; threads_one; lt_arg
    C "$PY" coh_maps.py --run "$RUN" --kind slides --task "$TASK" --ntask "$NTASK" --dir "$S_TAG/feats" --sel "sel_$S_TAG.npz" --out "$S_TAG/maps" "${LT[@]}" ;;
  injmaps)
    need_run; env_search; E COHPOOL_TAG "$S_TAG"; threads_one
    C "$PY" pool.py injmaps --run "$RUN" --task "$TASK" --ntask "$NTASK" ;;
  collect)
    need_run; env_search; E COHPOOL_TAG "$S_TAG"; threads_all
    C "$PY" coh_apply.py collect --run "$RUN" --tag "$S_TAG"
    C "$PY" pool.py collectinj --run "$RUN" ;;
  links)           # the other network seeds share the rows of the first
    env_search; threads_all
    for s in "${SEEDS[@]}"; do [ "$s" = 0 ] || C "$PY" seed_mean.py --out "$(seedtag "$s")" --base "$S_TAG"; done ;;
  train)           # one fold (--task 0..4) of the network of one seed (--seed)
    [ "$TASK" -lt 5 ] || die "train: --task is the fold, 0..4"
    env_search; env_train
    C "$PY" pool.py train --fold "$TASK" ;;
  merge)
    env_search; env_train; threads_all
    C "$PY" pool.py merge ;;
  pack)            # mean of the seeds, score files of every tag
    env_search; threads_all
    C "$PY" seed_mean.py --out "$S_STAT" --of "$MODELS" --base "$S_TAG"
    for t in ${MODELS//,/ } "$S_STAT"; do for r in $(echo "${RUN:-$RUNS_CSV}" | tr , " "); do C "$PY" coh_apply.py pack --run "$r" --tag "$t"; done; done ;;
  select)          # zero lag and slides 1-30 through the stored trees
    need_run; E COH_NXE_FLOOR "$FLOOR"; threads_all
    C "$PY" apply_models.py sel --run "$RUN" --scan "$FIRST_TAG" --trees "$S_TAG" ;;
  collect-rows)    # rows and maps of zero lag and slides 1-30 in one table (no injections)
    need_run; E COH_NXE_FLOOR "$FLOOR"; threads_all
    C "$PY" coh_apply.py collect --run "$RUN" --tag "$S_TAG" ;;
  score)           # stored fold models on the rows of zero lag and slides 1-30
    need_run; E COH_NXE_FLOOR "$FLOOR"; E OMP_NUM_THREADS "$THREADS"
    C "$PY" apply_models.py score --run "$RUN" --tag "$S_TAG" --models "$MODELS" ;;
  select-ext)      # slides 31-<NSLIDES> through the stored trees
    need_run; env_ext; E COH_NXE_FLOOR "$FLOOR"; E XS_TAG "$S_XTAG"; E XS_TREES "$S_TAG"; threads_all
    C "$PY" xs320.py sel --run "$RUN" ;;
  maps-ext)
    need_run; env_ext; E COH_NXE_FLOOR "$FLOOR"; threads_one; lt_arg
    C "$PY" coh_maps.py --run "$RUN" --kind slides --task "$TASK" --ntask "$NTASK" --dir "$EXT_TAG/feats" --sel "sel_$S_XTAG.npz" --out "$S_XTAG/maps" "${LT[@]}" ;;
  collect-ext)
    need_run; env_ext; E COH_NXE_FLOOR "$FLOOR"; E XS_TAG "$S_XTAG"; threads_all
    C "$PY" coh_apply.py collect --run "$RUN" --tag "$S_XTAG"
    C "$PY" xs320.py link --run "$RUN" ;;
  score-ext)       # stored fold models on the rows of slides 31-<NSLIDES>
    env_ext; E OMP_NUM_THREADS "$THREADS"
    C "$PY" gscore.py --field "$S_XTAG" --models "$MODELS" --name "$S_STAT" --runs "${RUN:-$RUNS_CSV}" ;;
  thresholds)      # thresholds at 1 per year and detections, slides 1-30 against 1-<NSLIDES>
    env_read; threads_all
    C "$PY" xs320.py read ;;
  far)             # false-alarm rate of every detection
    env_read; [ $ALLCAND = 0 ] || E XS_ALLCAND 1; threads_all
    C "$PY" xs320_far.py ;;
  compare)         # detections of two statistics by name (slides 1-30)
    threads_all
    C "$PY" lowcat_names.py "${STAT_A:-${BINARY_TAG}m${#SEEDS[@]}}" "${STAT_B:-${BURST_TAG}m${#SEEDS[@]}}" ;;
  anomaly-fit)     # autoencoders of the anomaly flag and the scores of the detections
    env_anomaly
    C "$PY" sigae.py --cat ;;
  anomaly-flag)
    env_anomaly; threads_all; need MADGRAV_EVENT_TABLE      # JSON table of the known events (network SNR, mass)
    C "$PY" sigae_cat.py ;;
esac

echo "[stage] $STAGE search=$SEARCH run=${RUN:--} task=$TASK/$NTASK seed=$SEED threads=$THREADS code=$CODE_DIR"
echo "[stage] settings file: $MADGRAV_CONFIG"
for e in "${ENVV[@]}"; do echo "[stage] export $e"; done
[ ${#CMDS[@]} -gt 0 ] || { echo "[stage] nothing to do for task $TASK of $NTASK"; exit 0; }
cd "$CODE_DIR"
T0=$(date +%s)
for c in "${CMDS[@]}"; do
  echo "[stage] run: $c"
  [ $DRY = 1 ] || eval "$c"
done
[ $DRY = 1 ] || echo "[stage] $STAGE done in $(( $(date +%s) - T0 )) s"
