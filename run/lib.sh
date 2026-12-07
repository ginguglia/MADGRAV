# Shared helpers of the run scripts. Sourced, not executed.
#
# load_settings reads the settings file with the rule the Python modules use: a value already present
# in the environment wins, an empty value in the file is ignored, text after '#' is a comment.

RUN_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(dirname "$RUN_DIR")
CODE_DIR=$REPO_DIR/madgrav4
MADGRAV_CONFIG=${MADGRAV_CONFIG:-$REPO_DIR/config/madgrav4.env}
export MADGRAV_CONFIG

die() { echo "error: $*" >&2; exit 2; }

load_settings() {
  [ -f "$MADGRAV_CONFIG" ] || die "settings file not found: $MADGRAV_CONFIG (set MADGRAV_CONFIG)"
  local line key value
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%%#*}
    case $line in *=*) ;; *) continue ;; esac
    key=${line%%=*}; value=${line#*=}
    key=$(printf '%s' "$key" | tr -d '[:space:]')
    value=$(printf '%s' "$value" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
    [[ $key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [ -n "$value" ] || continue
    [ -n "${!key+x}" ] || printf -v "$key" '%s' "$value"
    export "$key"
  done < "$MADGRAV_CONFIG"
}

need() { local v; for v in "$@"; do [ -n "${!v:-}" ] || die "$v is not set: edit $MADGRAV_CONFIG or export it"; done; }
