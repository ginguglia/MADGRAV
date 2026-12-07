#!/usr/bin/env bash
# Install the trained models shipped in models/ into the products tree, where the code reads them:
#   models/binary/*, models/burst/*  ->  <MADGRAV_WORK>/madgrav4/cohpool/   (trees_<tag>.joblib, cnn_<tag>_fold<k>.pt)
#   models/anomaly_flag/*            ->  <MADGRAV_WORK>/madgrav4/sigae/     (ae_cat<tag>_seed<s>.pt)
#
#   run/install_models.sh [--link|--copy] [--force] [--dry-run]
#
# --link (default) makes symbolic links, --copy copies. A file already present is left alone unless
# --force is given. Do not install the models before training from scratch: the stage that fits the
# trees refuses to overwrite trees_<tag>.joblib.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
MODE=link; FORCE=0; DRY=0
for a in "$@"; do
  case $a in
    --link) MODE=link ;; --copy) MODE=copy ;; --force) FORCE=1 ;; --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option '$a'" ;;
  esac
done
load_settings; need MADGRAV_WORK
WORK=${MADGRAV_WORK%/}; SRC=$REPO_DIR/models; n=0; kept=0
install_dir() {   # source directory, destination directory
  local f b
  [ -d "$1" ] || die "missing $1"
  [ $DRY = 1 ] || mkdir -p "$2"
  for f in "$1"/*; do
    [ -f "$f" ] || continue
    b=$2/$(basename "$f")
    if [ -e "$b" ] || [ -L "$b" ]; then
      if [ $FORCE = 0 ]; then echo "[models] kept $b"; kept=$((kept + 1)); continue; fi
      [ $DRY = 1 ] || rm -f "$b"
    fi
    echo "[models] $MODE $f -> $b"
    if [ $DRY = 0 ]; then if [ $MODE = link ]; then ln -s "$f" "$b"; else cp -p "$f" "$b"; fi; fi
    n=$((n + 1))
  done
}
install_dir "$SRC/binary" "$WORK/madgrav4/cohpool"
install_dir "$SRC/burst" "$WORK/madgrav4/cohpool"
install_dir "$SRC/anomaly_flag" "$WORK/madgrav4/sigae"
echo "[models] installed $n files, left $kept in place"
