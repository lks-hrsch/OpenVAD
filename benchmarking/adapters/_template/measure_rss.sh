#!/usr/bin/env bash
# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Peak resident memory of one adapter row, from the driver's own streaming `predict` run on about 10 librivad-small files
# (ten spread over the sorted manifest plus the longest), at each chunk size given.
# Usage, from the repository root:  benchmarking/adapters/_template/measure_rss.sh <adapter dir> <row> <chunk>...
#   <chunk>: samples per push (512 and 320 for a causal row), or "none" for a non-causal row (whole file in one push).
# Prints one line per chunk and the value to put in system.toml: the largest peak plus 20 percent, rounded up to 10 MB.
set -euo pipefail
dir=${1:?adapter directory}
row=${2:?row name}
shift 2
[ "$#" -ge 1 ] || { echo "give at least one chunk size, or none" >&2; exit 2; }
data=${OPENVAD_DATA_DIR:-data}
cache=${OPENVAD_BENCH_CACHE:-/tmp/openvad-bench}
module=openvad_adapter_${dir//-/_}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
run() { uv run --locked --project "benchmarking/adapters/$dir" "$@"; }
run python - "$data/benchmarks/prepared/librivad-small/manifest.parquet" "$work/subset.parquet" <<'PY'
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq

table = pq.read_table(sys.argv[1])  # sorted by file_id; the paths stay relative to the cache
picked = {round(i * (table.num_rows - 1) / 9) for i in range(10)}
picked.add(pc.index(table["n_samples"], pc.max(table["n_samples"])).as_py())
pq.write_table(table.take(sorted(picked)), sys.argv[2])
print(f"subset: {len(picked)} files")
PY
peak=0
for chunk in "$@"; do
  run python -m openvad_bench_driver predict --adapter "$module" --system "$row" --manifest "$work/subset.parquet" \
    --cache "$cache" --out "$work/run-$chunk" --chunk-samples "$chunk" --weights-dir "$data/models/$dir" >/dev/null
  mb=$(run python -c 'import json, sys; print(json.load(open(sys.argv[1]))["peak_rss_mb"])' "$work/run-$chunk/meta.json")
  echo "$row chunk=$chunk peak_rss_mb=$mb"
  peak=$(run python -c "import sys; print(max(float(sys.argv[1]), float(sys.argv[2])))" "$peak" "$mb")
done
run python -c "import math, sys; print('system.toml: peak_rss_mb =', math.ceil(float(sys.argv[1]) * 1.2 / 10) * 10)" "$peak"
