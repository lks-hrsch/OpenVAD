#!/usr/bin/env bash
# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# Predict and score the ten checkpoints of the second test of hypothesis 1 (branch exp/h1-repeat, rule.md):
#
#   OPENVAD_DATA_DIR=<the share> nix develop -c bash experiments/h1-repeat/run.sh
#
# One command for all datasets keeps every core busy; the scores come at the end. The same command goes on where the
# last one ended: finished runs stay.
set -euo pipefail
cd "$(dirname "$0")/../.."

share=${OPENVAD_DATA_DIR:?set it to the share, as for just bench}
python=.venv/bin/python
if [ -n "$(git status --porcelain)" ]; then
    echo "commit first: the rows and thresholds are fixed before the first prediction" >&2
    exit 1
fi

datasets=(simsamu openvad-medium openvad-medium-tel librivad-medium-tel openvad-medium-tel5 librivad-medium-tel5)
flags=()
for dataset in librivad-medium "${datasets[@]}"; do # the base of two of them, not benched itself
    echo "[$(date +%T)] prepare $dataset"
    OPENVAD_DATA_DIR=$share "$python" -m openvad_bench prepare "$dataset"
done
for dataset in "${datasets[@]}"; do flags+=(--dataset "$dataset"); done
for name in medium-50k-{noline,loss}-s{0,1,2,3,4}; do flags+=(--system "$name"); done
echo "[$(date +%T)] bench ${flags[*]}"
OPENVAD_DATA_DIR=$share/experiments/h1-repeat "$python" -m openvad_bench run --chunk-ms 32 \
    --thresholds experiments/h1-repeat/thresholds.toml "${flags[@]}"
echo "[$(date +%T)] all done"
