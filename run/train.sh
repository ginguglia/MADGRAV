#!/usr/bin/env bash
# (B) Fit the search from the waveform banks on, then read it out. Options: run/chain.sh --help.
exec "$(dirname "${BASH_SOURCE[0]}")/chain.sh" train "$@"
