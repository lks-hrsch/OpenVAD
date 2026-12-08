Reference VAD adapters of the benchmark harness, one uv project per system and not a workspace member (see docs/project/spec/benchmark-harness.md).

## Adding an adapter

Each adapter is its own uv project (ADR 0003) and is not a workspace member. Create one from the template:

```sh
benchmarking/adapters/_template/new.sh <directory>      # layout, pyproject, system.toml, README, standard tests
uv lock --project benchmarking/adapters/<directory>
uv sync --project benchmarking/adapters/<directory> --locked
benchmarking/adapters/_template/measure_rss.sh <directory> <row> 512 320   # peak_rss_mb for system.toml (causal row)
benchmarking/adapters/_template/measure_rss.sh <directory> <row> none      # the same for a non-causal row
```

The standard tests stay red until `peak_rss_mb` is measured.

An adapter module offers `SYSTEMS` (row name to keyword arguments), `make_detector(weights_dir, **variant)` and
`fetch(weights_dir)`. Weights live in `$OPENVAD_DATA_DIR/models/<directory>/`, are fetched from a pinned revision, and are
hash-checked before they are loaded. `system.toml` is the record of the pin, the licences, the default threshold and the
look-ahead, each with its upstream source.
