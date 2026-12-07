#!/usr/bin/env bash
# (A) Apply the stored models to the runs. Options: run/chain.sh --help.
exec "$(dirname "${BASH_SOURCE[0]}")/chain.sh" apply "$@"
