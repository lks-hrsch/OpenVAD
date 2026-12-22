#!/usr/bin/env bash
# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# Predict and score the 13 checkpoints of hypothesis 1, one dataset after the other (branch exp/h1):
#
#   OPENVAD_DATA_DIR=<the share> nix develop -c bash experiments/h1/run.sh [dataset]...
#
# Without a dataset: Simsamu, openvad-medium and both `tel`. A dataset starts only if it should end before $STOP (default
# 22:10 today); at $STOP a running one is stopped. The same command goes on where the last one ended: finished runs stay,
# a stopped run keeps its finished parts, and the audio cache, which a reboot empties, is filled again.
set -euo pipefail
cd "$(dirname "$0")/../.."

share=${OPENVAD_DATA_DIR:?set it to the share, as for just bench}
stop=$(date -d "today ${STOP:-22:10}" +%s)
python=.venv/bin/python # not `uv run`: the signal at $STOP has to reach the harness itself
if [ $# = 0 ]; then
    set -- simsamu openvad-medium openvad-medium-tel librivad-medium-tel
fi

if [ -n "$(git status --porcelain)" ]; then
    echo "commit first: the rows and thresholds are fixed before the first prediction" >&2
    exit 1
fi

say() { echo "[$(date +%T)] $*"; }

# minutes, then what for: ends the script when the time until $STOP is shorter
need() {
    if (($(date +%s) + $1 * 60 > stop)); then
        say "stopped before $2: it may take $1 min, and $(date -d "@$stop" +%R) is the limit"
        exit 0
    fi
}

declare -A prepared=()
prepare() {
    [ -z "${prepared[$1]:-}" ] || return 0
    say "prepare $1"
    OPENVAD_DATA_DIR=$share "$python" -m openvad_bench prepare "$1"
    prepared[$1]=1
}

# the datasets, `--`, then the systems
bench() {
    local flags=()
    while [ "$1" != -- ]; do flags+=(--dataset "$1") && shift; done
    shift
    for name in "$@"; do flags+=(--system "$name"); done
    say "bench ${flags[*]}"
    OPENVAD_DATA_DIR=$share/experiments/h1 timeout --foreground $((stop - $(date +%s))) \
        "$python" -m openvad_bench run --chunk-ms 32 --thresholds experiments/h1/thresholds.toml "${flags[@]}"
}

# 13 jobs on 12 cores take two rounds, so one checkpoint of the arm that decides nothing waits for the end
first=(small-logmel-gru-{noline,loss}-s{0,1,2,3,4} small-logmel-gru-s{0,1})
last=small-logmel-gru-s2
later=()
for dataset in "$@"; do
    base=${dataset%-tel*}
    if [ "$dataset" = simsamu ]; then
        need 10 "$dataset"
        prepare "$dataset"
        bench "$dataset" -- "${first[@]}" "$last"
        continue
    fi
    need 60 "$dataset"
    prepare "$base"
    prepare "$dataset"
    bench "$dataset" -- "${first[@]}"
    later+=("$dataset")
done
if [ ${#later[@]} -gt 0 ]; then
    need 50 "$last on ${later[*]}"
    bench "${later[@]}" -- "$last"
fi
say "all done: $*"
