# Benchmark harness spec

The harness that runs the reference VADs, and later OpenVAD, on the evaluation benchmarks, times them and scores them.
It is week 3 of the work plan (evaluation framework with a common streaming interface and metrics) and gives the first baseline table, before any OpenVAD model exists.

## Intent

- One command runs any system on any prepared dataset, scores it and prints a results table (owner, 2026-12-04).
- The first baseline runs every reference system on LibriVAD `medium` test and on the OpenVAD Medium test split, and times every causal system on LibriVAD `small` test (owner, 2026-12-04). It shows where current VADs stand on the data OpenVAD is built around.
- Accuracy and speed are measured by the same harness, under the rules of [ADR 0004](../adr/0004-project-scope.md), [ADR 0015](../adr/0015-gpu-training-cpu-timing.md) and the [build and hardware notes](../notes/build-and-hardware.md).

## Goals

- Every causal system sees the same fixed chunks, buffers to its own call size, and is mapped onto the 10 ms grid by causal hold, as `benchmarking/CLAUDE.md` and the [benchmark prediction spec](benchmark-predictions.md) state.
- Adding a system is adding one adapter directory; adding a dataset is adding one prepare step.
- A rerun of an unchanged system on an unchanged dataset reuses its predictions, and an interrupted run resumes.

## Non-goals

- 8 kHz and telephone conditions, the other benchmarks, dev-tuned thresholds, breakdowns of the OpenVAD dataset and OpenVAD adapters: listed under [Deferred](#deferred), built when they have a user.
- Post-processing (hangover, smoothing) of any system: every system is scored on its raw `speech_prob` ([ADR 0020](../adr/0020-evaluation-benchmarks.md#scoring)).
- A leaderboard or web report.

## Anti-goals

- A system labelled causal that needs the whole file, or whose declared look-ahead is wrong. Both are tested, not assumed.
- Speed numbers that include file I/O, Python start-up or another job's load.
- Third-party weights, data or predictions in the repository ([ADR 0024](../adr/0024-training-data-licence-policy.md)).

## Constraints

- Each adapter is its own uv project under `benchmarking/adapters/<adapter>/`, with its own lock, not a workspace member ([ADR 0003](../adr/0003-isolated-benchmark-adapters.md)). pyannote and onnxruntime conflict, and TEN VAD's Agora non-compete keeps it isolated.
- ONNX Runtime is allowed in `benchmarking/` only. PyTorch comes as CPU wheels pinned in the adapter's `uv.lock`.
- Adapters never import `openvad-rs`. The first run is 16 kHz only and needs no resampling.
- Everything runs on CPU, never on a GPU (owner, 2026-12-04). Timing follows the [build and hardware notes](../notes/build-and-hardware.md): one thread per stream, pinned, on the reference CPU (the workstation, Ryzen 9 7900X), and every report records the fields listed there.
- Datasets and anything rendered from them stay on the share; the workstation may hold temporary copies ([ADR 0024](../adr/0024-training-data-licence-policy.md)). The share is limited by its operations per second: few, large files there.
- The workstation shuts down at night, so long runs must resume.
- The repo works without Nix: every step runs with standalone uv.

## Approaches

1. **One CLI that drives isolated adapters (chosen, owner, 2026-12-04).** A small front package runs each system in its adapter's own environment (`uv run --project benchmarking/adapters/<adapter>`); inside, a shared driver library pushes the chunks, applies causal hold and writes predictions; the front then scores. One command for the user, conflicts stay contained, one chunk loop for every system. Cost: adapters import the shared driver ([ADR 0003](../adr/0003-isolated-benchmark-adapters.md) records the dependency).
2. **One script, one environment for all systems.** Literally one file, but it overturns accepted ADR 0003: conflicting dependencies and the TEN non-compete share one lock, and one version bump breaks every system. Rejected.
3. **One CLI that streams audio to adapter subprocesses over a pipe.** One chunk loop by construction and an easy later plug-in for the Rust engine, but the pipe overhead sits inside the timed path and it breaks "files only". Rejected.

## Layout

```
benchmarking/
  CLAUDE.md
  bench/                     the front: CLI, dataset preparation, scheduling, scoring (uv workspace member, package openvad_bench)
  driver/                    shared driver: Detector protocol, chunk loop, causal hold, timer, writer (uv workspace member, package openvad_bench_driver; numpy, soundfile, pyarrow)
  adapters/README.md         adding an adapter, just check-adapters, the bundled runtime libraries
  adapters/_template/        what new.sh copies into a new adapter (pyproject, system.toml, README, adapter module, standard tests) and measure_rss.sh
  adapters/<adapter>/        one uv project per adapter (an adapter may serve several rows): pyproject.toml, uv.lock, system.toml, README.md, the adapter module under src/ and its tests under tests/
```

`bench` and `driver` join `[tool.uv.workspace].members`, the ruff paths and the pytest `testpaths`, so that their tests run in `just check`; `bench` depends on `openvad_train` for the dataset readers.
`driver` is a plain package that each adapter also depends on by path (`[tool.uv.sources]`, editable, so that an adapter's environment never holds a stale driver); its dependency ranges are loose so that it resolves in every adapter's lock.
The adapters are not workspace members, and the root ruff and basedpyright runs skip them.

## Command line

```
just bench [--system <name>]... [--dataset <name>]... [--chunk-ms 32|20]... [--speed [--runs N]] [--force] [--jobs N]
just bench-prepare <dataset> [--workers N]
just bench-fetch <system>
just bench-verify <system> [--files N] [--dataset <name>]
```

- `just bench` with no `--system` runs every system, with no `--dataset` every accuracy dataset, with no `--chunk-ms` both chunk sizes. It predicts what is not cached, scores, writes the results and prints the table.
- `--chunk-ms` is the harness chunk. 32 ms (512 samples at 16 kHz, Silero's call size) is the standard; 20 ms (320 samples, a typical RTP packet) is the second size; every causal system runs at both, for accuracy and for speed (owner, 2026-12-04).
- `--speed` runs the timing of [Speed](#speed) instead of predictions; it takes `--system`, `--chunk-ms` and `--runs`, and `--dataset`, `--force` and `--jobs` are errors with it.
  `--runs N` sets the number of timed runs per unit (default 10) and needs `--speed`.
- `--force` predicts the selection again: as each job starts, it drops the job's rows from the results files and discards the run directory by renaming it before removing it, so that a stop never leaves old parts to resume; a job that never starts keeps its run.
- `--jobs N` runs at most that many prediction jobs at once (default: one per physical core).
- `just bench-prepare <dataset>` writes the dataset's manifest and labels to the share once, and fills the local audio cache ([Datasets](#datasets)).
- `just bench-fetch <system>` downloads the system's pinned weights into `$OPENVAD_DATA_DIR/models/<adapter>/` (one directory per adapter, which may serve several rows) and checks them against a SHA-256 written in the adapter.
- `just bench-verify <system>` runs the causality tests of [Tests](#tests) on real audio with the real weights.
- `--workers N` sets how many processes `bench-prepare` uses (default 4); `--files N` sets how many files `bench-verify` checks (default 10), spread evenly over the sorted manifest, whose head is a single condition, and `--dataset` the prepared dataset it takes them from (default `librivad-small`).

## Datasets

Three datasets, all 16 kHz mono (owner, 2026-12-04):

| Name | Use | Content | Size |
|---|---|---|---|
| `librivad-medium` | accuracy | LibriVAD `medium` test as generated: the rows of the published `librivad-test.parquet` | 20,844 files, 64.47 h, 9 noises x 6 SNRs, plain and concatenated |
| `openvad-medium` | accuracy | the OpenVAD Medium test split: the rows with `in_medium` of every `<source>-test.parquet` in `processed/openvad-v1/` | 17,953 rows, 57.33 h, 7 sources, 46 languages |
| `librivad-small` | timing only | LibriVAD `small` test: the `test-clean` folders under `raw/librivad-small/generated/` | 2,160 files, 6.727 h; 54 concatenated mixtures that fail the label-length check are left out (owner, 2026-12-08) |

`bench-prepare` reuses the training package's readers: the published rows and `openvad_train.dataset.audio.load_audio` for the two accuracy datasets (`load_audio` needs ffmpeg for the `file` rows of VoxPopuli and LibriVAD), and `openvad_train.sources.librivad.adapter_small.clips` for `librivad-small`.
It writes, under `$OPENVAD_DATA_DIR/benchmarks/prepared/<dataset>/` on the share:

- `manifest.parquet`, one row per file, sorted by `file_id` (all columns with their types are in the [benchmark prediction spec](benchmark-predictions.md#input)): `file_id` (the row's `sample_id`; for `librivad-small` the clip id of `adapter_small.clips`), `path` (relative to the cache), `n_samples`, `n_frames`, `sha256` of the cached float32 samples (never of the file bytes: libsndfile writes a timestamped PEAK chunk into float WAV files), `unit` (the bootstrap unit, below), and the strata the scoring uses (`source`, `condition`, `noise`, `snr_db`, `concat`). For LibriVAD rows the published `snr_db` is null and `condition` is `as_is`, so noise type, SNR and plain or concatenated come from the `sample_id` path (`librivad/<LibriSpeech|LibriSpeechConcat>/test-clean/<Noise>_noise/<snr>/<utt>`); published rows have no clip column, so a clip is the `sample_id` without its `@` suffix;
- `labels.parquet` (accuracy datasets only): `file_id`, `frame`, `label` (0 non-speech, 1 speech, 2 masked, as published) and `competing` (true where the frame lies inside a segment of a mixed competing talker, from the row's `segments`, which are positions before the codec leg and are shifted by the row's `codec_delay_ms` like its labels).

`n_frames` is the length of the row's published `labels`, which the driver's frame count follows.
For `librivad-small`, `n_frames` is `round(n_samples / 160)`, with Python's `round`, which takes a half frame to the even count (166,960 samples give 1,044 frames, 39,760 give 248).

The audio goes to a local cache, never to the share: `$OPENVAD_BENCH_CACHE`, default `/tmp/openvad-bench` (owner, 2026-12-04), as one float32 WAV per file, the samples `load_audio` returns. All three datasets take about 30 GB (float32 at 16 kHz is 230 MB per hour, 128.5 h). The cache is a temporary local copy in the sense of [ADR 0024](../adr/0024-training-data-licence-policy.md); `OPENVAD_BENCH_CACHE` moves it to another local temporary directory. `/tmp` is wiped at every boot, so `bench-prepare` refills only the files that are missing or whose samples have a SHA-256 that differs from the manifest.
After any rebuild of `openvad-v1`, `$OPENVAD_DATA_DIR/benchmarks/prepared/<dataset>/` and `$OPENVAD_BENCH_CACHE/<dataset>/` of both accuracy datasets must be deleted by hand before the next `bench-prepare`, which never deletes: once a manifest exists it rewrites neither that nor `labels.parquet`, and it refuses a manifest or cache whose source digest differs from the current one (one SHA-256 over the published `*-test.parquet` files it reads, for `librivad-small` the tree digest its fetch recorded, never the raw audio the rows point to; kept in the manifest's key-value metadata and in `$OPENVAD_BENCH_CACHE/<dataset>/.source-digest`), naming the two directories to delete; a manifest without the digest is accepted with a notice and is not checked against the sources, and a cache with audio and no `.source-digest` is accepted only next to a manifest and otherwise refused, naming the cache directory.

`bench-prepare` groups rows by their source file, so that each multi-hour VoxPopuli recording (1,273 rows from 480 files) is decoded once per worker.

Bootstrap units (`unit`): the speaker where the row has one; the call for CallHome; the clip for FLEURS, which has no speaker ids; the clean utterance for LibriVAD (the last segment of `sample_id`, as `content_unit` in `dataset/tiers.py`), whose mixtures share their speech (owner, 2026-12-04). A `unit` is stored as `<source>:<id>`; the call of a CallHome row is its `sample_id` before the `@`.

## Driver

An adapter implements one protocol:

```python
class Detector(Protocol):
    def reset(self, sample_rate: int) -> None: ...          # new file, fresh state
    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]: ...   # float32 mono; returns (end_sample, prob) pairs
    def flush(self) -> list[tuple[int, float]]: ...          # end of file; may emit what is still buffered
    def meta(self) -> dict: ...                              # system, version, weights_sha256, runtime, native window, lookahead_ms, causal, default_threshold
```

For a causal system `end_sample` is the index one past the last input sample the probability depends on. The adapter declares `lookahead_ms`: how far `end_sample` lies past the end of the audio the probability describes.

For a non-causal system `end_sample` is a placement key, chosen by the adapter so that the driver's hold (below) gives each 10 ms frame the output that upstream itself assigns to that time: upstream's own frame-to-time conversion where it has one, otherwise the output whose frame middle or label window is nearest the frame's centre. The keys are `320 (i + 1)` for marblenet (the hop `[320 i, 320 (i + 1))` that NeMo's own timestamps give output frame `i`), `270 i + 710` for pyannote (the middle `270 i + 495.5` of the receptive field, where pyannote stamps frame `i`) and `160 i + 400` for librivad-vit (the end of the MFCC window `[160 i, 160 i + 400)` that frame `i`'s label covers), each clipped to the file length. A non-causal `end_sample` carries no latency meaning.

**Causal** means the system uses only audio it has already received when it emits a probability. Look-ahead is allowed and counts as algorithmic latency (owner, 2026-12-04): a model that describes a frame using the next 30 ms is causal, with 30 ms more latency. A system that needs the whole file is non-causal.

The driver owns everything else:

- **Chunks.** It reads each cached file once and pushes consecutive chunks of `chunk_samples`; the last chunk may be shorter. The sequence of `(offset, length)` and the file's manifest `sha256` go into `chunk_sha256` in `meta.json`, so "identical chunks" is checkable across systems.
- **Emission time.** Each returned pair is stamped with `emit_sample`, the number of samples pushed when it was returned; pairs from `flush` get `n_samples`.
- **Causal hold.** Frame `f` (0 to `n_frames - 1`) ends at `e_f = min((f + 1) * 160, n_samples)` and takes the probability of the most recent pair with `emit_sample <= e_f`; before the first pair it takes 0.0 (proposal: what a real-time caller sees). A pair is never used for a frame that ends before it was emitted.
- **Latency.** For a causal system the driver records one value per run, the largest `emit_sample - end_sample` over all pairs of all files (buffering delay). Algorithmic latency per system and chunk size is that buffering delay plus `lookahead_ms`, in ms.
- **Threads.** Every adapter process uses one thread (OMP, MKL, PyTorch and ONNX Runtime set to one), for predictions as for timing.
- **Non-causal systems.** A system with `causal = false` (pyannote, LibriVAD ViT, NeMo MarbleNet) gets the whole file in one `push`. Frame `f` takes the probability of the first pair with `end_sample >= e_f`, and frames past the last `end_sample` take the last pair's (owner, 2026-12-08); a file without pairs gives 0.0. It runs once per dataset whatever the chunk size, is labelled non-causal in every table, and gets no speed figure.

## Systems

| Name | Upstream | Pin | Causal | Score | Default threshold |
|---|---|---|---|---|---|
| `webrtc-m0` to `webrtc-m3` | `wiseman/py-webrtcvad` | 2.0.10 | yes | binary per mode, 30 ms frames | 0.5 on the 0/1 output |
| `silero` | `snakers4/silero-vad` | 6.3, ONNX on ONNX Runtime | yes | probability, 512 samples | 0.5 |
| `ten` | `TEN-framework/ten-vad` | 1.0.6.10 | yes | probability, hop 256 | upstream default |
| `firered` | `FireRedTeam/FireRedVAD` Stream-VAD | `fireredvad` 0.0.2 | yes | raw probability, 10 ms | upstream default |
| `marblenet` | `nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0` | NeMo 2.3.0 | no | probability, 20 ms | upstream default |
| `pyannote` | `pyannote/segmentation-3.0` | pyannote.audio 4.2.0 | no | 1 minus P(non-speech) | upstream default |
| `librivad-vit` | `zhenghuatan/librivad`, ViT-MFCC weights from `LibriVAD/LibriVAD` | pinned HF revision | no | softmax probability | 0.5 |

- The systems are the seven of ADR 0003, with Silero pinned at 6.3 (owner, 2026-12-04).
- WebRTC gives no probability, so its four aggressiveness modes are four rows with no AUC, AP, EER or minDCF (proposal).
- Each adapter's `system.toml` records the upstream link, the code and weights licences, the pin, the default threshold and where upstream documents it (0.5 where it documents none, and the table says so), and the look-ahead with the upstream source (paper, model card or code) that shows it.
- `ten` and `firered` declare 0 ms look-ahead, the documented upstream behaviour; readings of their source code are not used for latency (owner, 2026-12-08).
- `marblenet` runs on the whole file, is labelled non-causal and has no speed figure: it has no streaming mode (owner, 2026-12-08).
- `pyannote` needs a Hugging Face login for the gated model (the owner accepts the model's conditions): `bench-fetch` takes the token that `huggingface_hub` finds, `HF_TOKEN` in the environment (`just` loads it from `.env`) or else the token `hf auth login` stored. `librivad-vit` is one row, the ViT-MFCC `medium` checkpoint trained on LibriSpeech (owner, 2026-12-08), downloaded by `bench-fetch` from the pinned `LibriVAD/LibriVAD` revision (the dataset fetcher leaves `Eval-ViT-MFCC/` out); its weights are CC BY-NC-SA 4.0 and used for benchmarking only. Neither is redistributed. TEN's `system.toml` and README state the Agora conditions.
- A system whose weights are not fetched is skipped with a message naming `just bench-fetch <system>`; the other systems still run.
- The table summarises each adapter's `system.toml`, which is the record of the pin, the licences and their upstream sources.

## Predictions

- The front runs prediction jobs (one system, dataset and chunk size each) in parallel, one process per physical core, each pinned to one hardware thread of its core with `sched_setaffinity` (owner, 2026-12-04). The topology comes from sysfs; on the workstation that is 12 processes on logical CPUs 0 to 11, with the SMT siblings 12 to 23 idle. Memory bounds the parallelism too: each adapter's `system.toml` declares its measured peak RSS per process, and the front starts a job only while the declared RSS of the running jobs stays below the available memory minus 2 GB (the workstation has 30 GB, of which about 14 GB is usually free).
- Every bench command (`just bench`, with or without `--speed`, `bench-prepare`, `bench-fetch` and `bench-verify`) holds the exclusive lock `$OPENVAD_DATA_DIR/benchmarks/runs/.bench.lock` while it works, so that two never share the machine; a second one stops at once and names the holder. `just bench` and `just bench --speed` also refuse to start while a driver process of an earlier run is alive, which a killed front leaves behind, and name its pids.
- A job writes its predictions in parts of a few hundred files; a part is written under a temporary name and renamed, so a job stopped at night resumes at the first missing part.
- `run_id` is the SHA-256 of: the manifest's SHA-256, chunk samples (left out for non-causal systems), sample rate, system name, version, weights SHA-256, the SHA-256 of the adapter's `uv.lock`, the adapter's source digest and the driver's source digest. Commit, machine and governor are recorded, not hashed.
- A run lives in `$OPENVAD_DATA_DIR/benchmarks/runs/<system>/<run_id>/` with `predictions/part-NNNN.parquet` (`file_id`, `frame`, `speech_prob`), `events/part-NNNN.parquet` (`file_id`, `emit_sample`, `end_sample`, `prob`), `predict.log` (the job's output, appended across resumes) and `meta.json`, written last, which marks a finished run. A finished run is reused unless `--force`.

## Scoring

The front scores each finished run against `labels.parquet`. Masked frames (label 2: CallHome around turn changes, 35.6% of its frames; SWC, 11.5%; 1.28% of `openvad-medium`) are left out of every metric (owner, 2026-12-04).
For the boundary statistics they stay in the frame sequence, as **Boundaries** below states.

Every system is scored at its default threshold, never tuned, for the first baseline (owner, 2026-12-04). The threshold chosen on our own dev split ([ADR 0020](../adr/0020-evaluation-benchmarks.md#scoring)) stays the rule for the thesis results and is added once the dev split is exported.

Per system, chunk size and dataset:

- **Threshold-free:** frame AUC, AP, EER, and minDCF as in the LibriVAD paper: the smallest `C_miss P_target P_miss + C_FA (1 - P_target) P_FA` over all thresholds, unnormalised, with P_target 0.01, C_miss 10 and C_FA 1, over the pooled frames of the stratum.
- **At the default threshold:** P_miss, P_FA and F1, with the speech prior beside F1.
- **Boundaries** (proposal; a scoring rule on the raw probability, not post-processing): a detected onset is the first frame of a run of at least 5 frames (50 ms) at or above the threshold that ends after the reference onset (a run that ends before it is a false alarm, not a detection; owner, 2026-12-08); onset delay is its distance from the reference onset, searched from 200 ms before the reference onset to the end of the reference segment, and negative when early; a reference segment without one has a missed onset.
  Offset delay is measured the same way with runs below the threshold, from 200 ms before the reference offset up to the next reference onset; a drop that starts earlier and is not ended by a detected run (at least 5 frames at or above the threshold) before the reference offset is premature and left out of the delays (owner, 2026-12-08); runs at or above the threshold shorter than 5 frames end neither an onset search nor an early drop, and start no new drop; a drop itself needs 5 consecutive frames below the threshold.
  A reference segment is a maximal run of label 1, so a masked frame ends it; the detector's runs and drops are found over every frame, masked ones included (owner, 2026-12-08).
  An onset or offset is scored only where the frame just outside the segment is label 0 (so never at the file start or end) and at least 5 frames follow the boundary up to the file end.
  The first detected run that ends after the reference onset and starts before the reference offset settles the onset.
  The onset search never starts before the previous reference segment's end, and a run that starts before the search is a merged onset.
  An offset is scored only where the segment was detected, that is where such a run exists (a found or merged onset, whether or not that onset is scored).
  The offset search never starts before the segment start or the end of that detecting run, an early drop counts only from that run's end on, and after the last segment the search runs to the file end.
  Unless the offset is premature, the delay is measured from the first drop in the search that no detected run starting before the reference offset ends, that is, from where the detector turns off for good; without one the offset is missed (owner, 2026-12-08).
  Reported: median and 90th percentile of both, the shares of missed onsets and missed offsets (over the scored onsets and offsets), and the counts of merged onsets (the detector was on before the search window and stayed on) and premature offsets.
- **Confidence intervals:** 95% bootstrap intervals, 1,000 resamples with a fixed seed, resampling the `unit`s of the manifest; the boundary statistics get none.

Per dataset:

- `openvad-medium` is reported as one pooled number over all its rows, competing talkers left in (owner, 2026-12-04). Its rows with a mixed competing talker (2,360, 13%) also report BG-FAR ([ADR 0022](../adr/0022-frame-labels.md)): the share of `competing` frames labelled 0 (the background talker speaks, the dominant speaker is silent) that a system calls speech; and P_miss on the dominant speaker over the `competing` frames labelled 1, where both talk (owner, 2026-12-04). The 6 dB margin variant of ADR 0022, which needs each mix rendered again without the talker, is deferred (owner, 2026-12-04). The labels mark only the dominant speaker as speech while the reference VADs detect any speech; the results note states this task difference beside the numbers. Babble rows have no talker segments and stay in the pooled number only.
- `librivad-medium` also reports every threshold-free metric and P_miss per noise type, per SNR and per `concat`, as the LibriVAD paper does.

Results go to `$OPENVAD_DATA_DIR/benchmarks/results/<dataset>.parquet` (one row per system, chunk size and stratum, each with the `run_id` it was scored from and the SHA-256 of the `labels.parquet` it was scored against) and a Markdown table beside it, which the command prints.
A finished run is scored when this command produced it or when its `run_id` is not yet in the results, and its rows are written as soon as it is scored, so a stop keeps what is done.
The run id covers the manifest and not the labels, so the rows scored against other labels are dropped, whole runs at a time, before scoring, and come back with the next command that selects them.

## Speed

`--speed` times every causal system at both chunk sizes on the whole of `librivad-small` (owner, 2026-12-04).

- Two timing processes run at once, one on each CCD of the reference CPU, so they never share an L3 cache (owner, 2026-12-04). Nothing else runs meanwhile.
- Each process does its timed runs (10 by default) in a row and moves to another physical core of its own CCD before each run (owner, 2026-12-04). On the workstation the cores are 1 to 5 and 7 to 11, one hardware thread each, with the SMT siblings idle; cores 0 and 6 take most interrupts and are left out (proposal). The CCD grouping comes from the L3 ids in sysfs.
- Each run pins itself with `sched_setaffinity`, checks it, and sets one thread as in [Driver](#driver).
- Timing runs under the CPU governor `performance`, which the owner sets after each boot on timing evenings (owner, 2026-12-08). A campaign started under another governor prints a warning; the units it times then record that governor and count as finished.
- All audio is loaded and cut into chunks before the clock starts; only `push` and `flush` are timed; nothing is written until the end. One warm-up pass precedes the runs (10 by default).
- Reported per system and chunk size: mean RTF over the runs with its standard deviation (owner, 2026-12-04), per-push time p50, p99 and max, peak RSS (the largest of the current prediction runs of that system and chunk size; n/a without one), the bytes of every file under the weights directory (stray files included; n/a for a row that needs no weights; in bytes in `speed.parquet` and in KiB in `speed.md`), and algorithmic latency. An empty detector measures the driver's own overhead, reported beside.
- The runs (10 by default) must give identical outputs.
- The unit of timing is one system at one chunk size: its warm-up and runs (10 by default) happen in one go, and its `timing.json` is written as soon as it ends (owner, 2026-12-04). A campaign that does not fit one evening resumes the next evening at the first unit without a `timing.json`; governor and boost are recorded per unit, so one table may mix evenings but one unit never does. The first unit prints its wall time; where the campaign would take more than two evenings, the owner decides from that measured time whether the slow systems drop to 5 runs, and the report says so (owner, 2026-12-08).
  A unit that fails is reported when it ends and does not stop the other lane; the command prints the table of the finished units and exits 1.
- A unit's directory `$OPENVAD_DATA_DIR/benchmarks/timing/<system>/<chunk_samples>/<run_id>/` holds `time.log` (the driver's output), `timing.raw.json` (what the driver wrote, until the front added `co_running`, `lane` and `load_average_at_start` and wrote `timing.json`, which marks the unit done) and `timing.json`.
- `timing.json` per system and chunk size records the build-and-hardware fields (machine, CPU, flags, versions, commit, governor and boost, threads, pinning) and the core of every run. Headline numbers come only from the reference CPU.
- The speed table goes to `$OPENVAD_DATA_DIR/benchmarks/results/speed.parquet` with `speed.md` beside it.

## Output

- The first baseline's results go into a numbers-only note, `docs/project/notes/baseline-results.md` (no audio, predictions or per-file data), committed and tagged `v0.1` (proposal, accepted by the owner, 2026-12-04). Thesis figures come later through `openvad_train.export_docs`.

## Tests

- In `just check`, with synthetic audio and fake detectors, no weights: the chunk sequence (offsets, lengths, short last chunk, `chunk_sha256`); causal hold against hand-computed events (a 512-sample buffer, a 15 ms stride, a declared look-ahead, the initial value, the frame count from `n_frames`); reset per file and independence of file order; resuming from parts; the cache key; every metric against hand-computed values, masked frames and BG-FAR included; the bootstrap's seed and unit; the core-rotation plan from a fake sysfs topology.
- `just bench-verify <system>`, with the real weights, outside `just check`: two checks at chunk sizes 512, 320 and 97 samples. Chunk invariance: the `(end_sample, prob)` sequence of a file is identical at all three sizes. End-sample test: for a sample of emitted pairs, it reruns the file with every sample from the pair's `end_sample` on replaced by loud noise and requires every pair up to that `end_sample` to be unchanged, exactly. A noise rerun after which no pair at all changed proves nothing, so it is counted as inconclusive and not as a check; a run in which no end-sample check ran fails, whether none was possible or none was conclusive. A chunk-invariance failure means the output depends on how the audio is chunked; an end-sample failure means the adapter understates `end_sample` (or its look-ahead), so its latency would be reported too low. A non-causal system gets neither check: `bench-verify` says there is nothing to verify. The end-sample test cannot see `lookahead_ms`, how far `end_sample` lies past the audio the probability describes, so the declared look-ahead in `system.toml` and its upstream source are reviewed with each adapter.
- In each adapter, in its own environment and outside `just check`, with the real weights: the standard tests, a byte copy of `adapters/_template/test_adapter.py.tmpl` (`system.toml` against the module and `meta()`, valid pairs that do not depend on the chunking, the end-sample test of a causal row); and, for each non-causal row, the tests of its `_placement` module, which need no weights and pin its `end_sample` keys against an independent nearest-time search through the driver's real hold. `just check-adapters` runs them, with the lock check, ruff and the byte comparison, for every adapter, and fails on a missing weights directory.
- Tests mirror the tree as `.claude/CLAUDE.md` requires.

## Left to the builder

- The adapter internals for each upstream API, and how each system's native window maps to `end_sample` and `lookahead_ms`.
- The table layout of the printed results.

## Deferred

- 8 kHz and telephone conditions (need the `openvad-rs` resampler and G.711 rendered offline into the cache).
- The other fetched benchmarks: AVA-Speech (needs its 16 kHz step), Picovoice (needs the 32 ms scoring rule), Simsamu, LibriVAD `small` test for accuracy (the check against the LibriVAD paper's numbers); and Fearless Steps once access exists.
- Dev-tuned thresholds on our own dev split.
- Breakdowns of `openvad-medium` by condition, SNR, codec and band (plan week 16).
- OpenVAD through the same interface (PyTorch adapter and the Rust engine; ADR 0003's open question).
- Timing under full-node load (company cluster).
- BG-FAR with ADR 0022's 6 dB margin against a rendering without the competing talker.
- False triggers per hour on noise-only and music-only audio, threshold transfer across conditions, MACs per frame.
