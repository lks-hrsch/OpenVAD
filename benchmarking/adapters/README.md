Reference VAD adapters of the benchmark harness, one uv project per adapter (an adapter may serve several rows) and not a workspace member (see docs/project/spec/benchmark-harness.md).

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

## Checking all adapters

`just check-adapters` runs, for every adapter, the byte comparison of its standard test with the template, `uv lock --check`,
`ruff check`, `ruff format --check` and `pytest`, each in the adapter's own environment with the single-thread variables
set. It needs the fetched weights and is not part of `just check`. It sets `OPENVAD_ADAPTER_REQUIRE_WEIGHTS`, which turns the
standard tests' skip for a missing weights directory into a failure (not for an adapter whose pin in `system.toml` is still all zeros: there is nothing to require yet); the end-sample and cut-file tests of the non-causal
adapters are the only skips left.

A system whose output is constant declares `constant_output: True` in `meta()`; the distinct-probability check of the
standard test accepts exactly that. `just bench-verify` still runs the chunk-invariance check for such a row, switches the
poison checks off and requires exactly one distinct probability per file; a file with any other count fails, printed once
as `FAIL <system> declares constant_output but emitted <n> distinct probabilities`.

## Bundled runtime libraries

uv fetches each adapter's packages into its own environment and nothing is redistributed. Several wheels bundle native
libraries under their own licences: `soundfile` (a dependency of the driver) bundles `libsndfile` (LGPL-2.1); the `numpy`
wheel bundles OpenBLAS (BSD-3-Clause) with `libgfortran`, and the `scipy` wheel bundles OpenBLAS, `libgfortran` and
`libquadmath` (LGPL-2.1-or-later); `libgfortran` is GPL-3.0 with the GCC Runtime Library Exception, as is `libgomp`, which the
`torch` and `scikit-learn` wheels ship; `pillow` bundles libjpeg-turbo, libpng and libwebp under permissive licences. An
adapter's README lists a package of its locked set only where its licence needed a ruling.
