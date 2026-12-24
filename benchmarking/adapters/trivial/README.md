# trivial

Two reference systems with no model: `all-speech` (every 10 ms is speech) and `rms-energy` (the level of the last 20 ms).
They are the floor of the benchmark table: a detector that does worse than a level meter has learned nothing.
Both rows are `binary = false`, so the threshold-free metrics are computed for them (for `all-speech` they are the degenerate values).

## Upstream

| | |
|---|---|
| Project | none: written for this benchmark |
| Pin | none |
| Code licence | MPL-2.0 |
| Weights | none: there is no model |
| Weights licence | none |

## What a pair means

Both rows emit one pair per 10 ms on a fixed grid: `end_sample = 160 * k`, whatever the chunk size, so the pairs do not
depend on the chunking. A pair is computed from the samples up to its `end_sample` only, so `lookahead_ms` is 0. A tail
shorter than 10 ms is dropped; the causal hold carries the last value over it.

- `all-speech`: the probability is a constant 1.0. At chunk 512 the first pairs, ends 160, 320 and 480, are emitted
  together at sample 512, so the causal hold gives frames 0 to 2 of a file 0.0 and every later frame 1.0 (at chunk 320 and
  97 only frame 0 is 0.0). A speech label that starts after frame 2 therefore misses nothing: P_miss is near 0, not exactly
  0, P_FA is near 1 and the AUC is about 0.5.
- `rms-energy`: the probability of the pair ending at `160 * k` is the level of the last 320 samples (20 ms; the partial
  window at the start of a file), `L = 20 * log10(max(rms, EPS))` in dBFS, mapped to `clip((L - FLOOR_DB) / SPAN_DB, 0, 1)`.
  The constants live in `_rms.py`: `WINDOW = 320`, `HOP = 160`, `FLOOR_DB = -60.0` (mapped to 0.0), `SPAN_DB = 40.0` (so
  -20 dBFS and louder are 1.0) and `EPS = 1e-9` (the floor of the RMS before the logarithm). The mean square is taken in
  float64. The mapping is monotone but clips: levels below -60 dBFS tie at 0 and levels above -20 dBFS at 1, so the
  threshold-free metrics depend on the two ends of the range too.

Both rows are causal, so `--speed` times them at both chunk sizes like every causal row. They cost almost nothing and
give a floor beside the driver's empty detector.

## Default threshold

None documented: 0.5. It lies below the constant 1.0 of `all-speech` and is -40 dBFS on the RMS mapping of `rms-energy`.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/trivial --locked
uv run --project benchmarking/adapters/trivial pytest benchmarking/adapters/trivial   # the path matters: without it the root configuration is used
uv run --project benchmarking/adapters/trivial ruff check benchmarking/adapters/trivial
uv run --project benchmarking/adapters/trivial ruff format --check benchmarking/adapters/trivial
```

`just bench-verify rms-energy` runs the driver's end-sample test (chunk sizes 512, 320 and 97). `all-speech` declares
`constant_output`, so `just bench-verify all-speech` still runs the chunk-invariance check, switches the poison checks off
(no pair can change when the output is constant) and requires exactly one distinct probability per file. A file with any
other count fails, printed once as `FAIL all-speech declares constant_output but emitted <n> distinct probabilities`.

## Measured

Peak resident memory (`measure_rss.sh` on `librivad-small`, chunks 512 and 320): `all-speech` 90.5 MB, `rms-energy` 90.7 MB.
`peak_rss_mb` is 400 MB: the baseline runs on phobos (`docs/project/notes/baseline-results.md`) peak at 374/304/375 MB
(`all-speech`) and 393/338/396 MB (`rms-energy`) on `librivad-medium` / `openvad-medium` / the 8 kHz and telephone
conditions, rounded up to 10 MB.

## Notes

`RmsEnergy` holds at most 320 samples plus one chunk, not the file. Neither row downloads anything, so `fetch` does nothing.
