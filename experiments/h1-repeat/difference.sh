#!/usr/bin/env bash
# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# Hypothesis 1, second test (branch exp/h1-repeat, rule.md): codec and packet loss against no phone line, five seeds. It
# holds if the row "F1 at the threshold" has its interval above 0 in BOTH groups. It reads finished runs only and names
# the missing ones:
#
#   OPENVAD_DATA_DIR=<the share> nix develop -c bash experiments/h1-repeat/difference.sh real|simulated
set -euo pipefail
cd "$(dirname "$0")/../.."

case ${1:-} in
    real) group=(simsamu openvad-medium:callhome) ;;
    simulated)
        group=(openvad-medium-tel:-callhome openvad-medium-tel5:-callhome librivad-medium-tel librivad-medium-tel5)
        ;;
    *) echo "usage: difference.sh real|simulated" >&2 && exit 2 ;;
esac
flags=()
for seed in 0 1 2 3 4; do flags+=(--pair "medium-50k-loss-s$seed" "medium-50k-noline-s$seed"); done
for benchmark in "${group[@]}"; do flags+=(--benchmark "$benchmark"); done
OPENVAD_DATA_DIR=${OPENVAD_DATA_DIR:?set it to the share, as for just bench}/experiments/h1-repeat \
    .venv/bin/python -m openvad_bench difference --thresholds experiments/h1-repeat/thresholds.toml "${flags[@]}"
