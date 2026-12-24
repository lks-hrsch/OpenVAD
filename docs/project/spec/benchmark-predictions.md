# Benchmark prediction spec

Every system except the non-causal upper bounds runs causally through one common streaming interface: the harness pushes the same fixed chunk into every adapter, each adapter buffers internally to its model's native call size, and outputs are mapped onto the 10 ms frame grid by causal hold.
Systems exchange data through files only.

pyannote, LibriVAD ViT and NeMo MarbleNet are non-causal: they get the whole file.
They are labelled as such everywhere they appear, serve as upper bounds only and have no speed figure.
NeMo MarbleNet is among them because it has no streaming mode (owner, 2026-12-08).
Look-ahead does not make a system non-causal: it is allowed and counts as algorithmic latency (owner, 2026-12-04).

The [benchmark harness spec](benchmark-harness.md) says how the harness writes and reads these files.

## Input

- `manifest.parquet`, one row per audio file, sorted by `file_id`: `file_id` (string), `path` (string, relative to the audio cache), `n_samples` (int64), `n_frames` (int32), `sha256` (string), `unit` (string, the bootstrap unit as `<source>:<id>`), `source` (string), `condition` (string), `noise` (string or null), `snr_db` (int32 or null) and `concat` (bool or null).
  `sha256` is the SHA-256 of the file's float32 little-endian samples, never of the file bytes, because libsndfile writes a timestamped PEAK chunk into float WAV files.
  The manifest of a condition dataset adds the column `law` (`A`, `mu` or `none`), for a `tel5` dataset also `lost_share` (float64, the share of the file's packets that are lost), and the key-value metadata `upsampling` and `resampler_delay_ms`, as the [harness spec](benchmark-harness.md#condition-datasets) says; the manifest of `simsamu` carries both keys too ([Other benchmarks](benchmark-harness.md#other-benchmarks)).
  A manifest may carry the key-value metadata `sample_rate`, the rate of its audio in Hz as text: 8000 or 16000, and 16000 when the key is absent; any other value is an error (`manifest_rate` in the driver's `run.py`, [Driver](benchmark-harness.md#driver)). The manifests of the [native 8 kHz datasets](benchmark-harness.md#native-8-khz-datasets) carry it, with `n_samples` counted at 8 kHz, the column `law` and no `upsampling`.
- The cached audio: one float32 mono WAV per file (RF64 above 4 GiB) at `<cache>/<path>`, where the cache is `$OPENVAD_BENCH_CACHE` (default `/tmp/openvad-bench`), at the manifest's `sample_rate` (16 kHz without the key); the driver refuses a file at another rate.
- The chunk size, a driver argument (`--chunk-samples N|none`) in samples of the manifest's rate: `none` is for a non-causal system, which gets the whole file in one push.

## Output

One directory per run, `benchmarks/runs/<system>/<run_id>/` under `$OPENVAD_DATA_DIR`; `run_id` is defined in the harness spec.

- `predictions/part-NNNN.parquet`: the rows of a few hundred files per part, with the columns `file_id` (string), `frame` (int32, the 10 ms frame index) and `speech_prob` (float32).
- `events/part-NNNN.parquet`: the pairs the system emitted, with the columns `file_id` (string), `emit_sample` (int64, the number of samples pushed when the pair was returned), `end_sample` (int64, one past the last input sample the probability depends on; for a non-causal system a placement key, chosen so that the driver's hold gives each 10 ms frame the output that upstream itself assigns to that time, with no latency meaning, as the [harness spec](benchmark-harness.md#driver) states with the three keys) and `prob` (float32).
- `predict.log`: the job's output, appended across resumes.
- `meta.json`, written last; it marks a finished run.

A part is written under a temporary name and renamed, so a stopped run resumes at the first missing part.

`meta.json` has the keys `system` (the row name, such as `webrtc-m2`), `version`, `weights_sha256`, `runtime`, `threads`, `cpu_model`, `sample_rate` (the manifest's, in Hz), `chunk_samples` (null for a non-causal system; in samples at `sample_rate`), `causal`, `lookahead_ms`, `buffering_delay_ms` and `algorithmic_latency_ms` (both null for a non-causal system), `default_threshold`, `chunk_sha256`, `manifest_sha256`, `n_files` and `peak_rss_mb`, plus the machine record: `machine`, `kernel` (the operating system kernel release), `python`, `flags`, `governor`, `boost`, `commit`, `pinning` and `load_average`.
`cpu_model` and `threads` belong to the machine record too, with the same values.
Each adapter adds `native_window_samples`, the system's native call size in samples of its own rate (512 for Silero, 480 for WebRTC), and may add descriptive keys (`hop_samples`, `step_samples`, `binary`, `mode`, `checkpoint`, `constant_output`). The driver requires none of them: `REQUIRED_META` in the driver's `run.py` lists only `system`, `version`, `weights_sha256`, `runtime`, `causal`, `lookahead_ms` and `default_threshold`.
The front adds `upstream`, `pin`, `runtime_versions` and `upsampling` when a run is finished (owner, 2026-12-11), and `resampler_delay_ms` when `upsampling` is `interpolate_2x`; a key present in `meta.json` is never overwritten. `upstream` (the upstream link) and `pin` come from the row's `system.toml`. `runtime_versions` maps every package named directly in the adapter's `pyproject.toml` dependencies (the driver excepted), plus numpy, by its normalised name to its version in the adapter's `uv.lock`; a package locked at several versions lists them sorted and joined by ` | `. `upsampling` (`none` or `interpolate_2x`) and `resampler_delay_ms` (a number in milliseconds) are read from the key-value metadata that `prepare` writes into the dataset's manifest ([harness spec](benchmark-harness.md#condition-datasets), and for `simsamu` [Other benchmarks](benchmark-harness.md#other-benchmarks)), never derived from the dataset name; a manifest without the key reads as `none`. `just bench` adds the keys to every finished run of its selection, after its jobs and before scoring; `just bench-meta` adds them to every finished run whose directory name equals the run id recomputed from the current sources, so that the fields describe the files that produce the run, skips every other directory with a message and refuses while a bench command runs. There is no `kernel_tier` key: no row has kernel tiers, as the `openvad` adapter runs PyTorch and the Rust engine has no adapter yet; `kernel` is the operating-system release.
For a non-causal run, `chunk_sha256` takes one chunk per file.
`buffering_delay_ms` and `algorithmic_latency_ms` here, and `algorithmic_latency_ms` in `timing.json`, cover every pair of every push. The results do not use them: the scorer computes the reported latency from the events ([harness spec](benchmark-harness.md#driver)).
`buffering_delay_ms` and `chunk_sha256` are computed from the events and the manifest on disk once the last part is done, so a resumed run gives the same values as an uninterrupted one.

## Timing

The speed campaign writes `benchmarks/timing/<system>/<chunk_samples>/<run_id>/timing.json` under `$OPENVAD_DATA_DIR`, one per system and chunk size, when the unit ends.
Beside it lies `time.log` (the driver's output). Until the front has added `co_running`, `lane` and `load_average_at_start` and written `timing.json`, the driver's own result lies there as `timing.raw.json`; the front removes it afterwards.
Keys: `runs` (one `{core, seconds, wall_seconds, cpu_seconds, rtf, push_ns_p50, push_ns_p99, push_ns_max}` per timed run), `rtf_mean`, `rtf_std`, `push_ns_p50`, `push_ns_p99`, `push_ns_max`, `audio_seconds`, `warmup_core`, `outputs_identical`, `empty_detector_rtf_mean` (the driver's own overhead), `weights_bytes` (the size of every file under `--weights-dir`, stray files included; null when the directory holds none, as for a row that needs no weights), `algorithmic_latency_ms`, `co_running` (the unit the other timing process was running at the start, or null), `lane`, `load_average_at_start`, the detector's `meta()` and the machine record.
`wall_seconds` is the wall time of the whole pass.
`seconds` is the time of the timed `push` and `flush` calls, and RTF uses it.
A run fails when its `cpu_seconds` exceed 1.05 times its `wall_seconds` or 1.05 times the CPU time of the calling thread alone: both mean a second thread worked.
