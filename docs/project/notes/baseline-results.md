# Baseline results

The first baseline of the reference VADs, before any OpenVAD model exists: thirteen rows (ten causal ones at two chunk sizes and three non-causal upper bounds) on the LibriVAD `medium` test and the OpenVAD Medium test split, at 16 kHz and at each system's default threshold.
Made with `just bench` ([benchmark harness spec](../spec/benchmark-harness.md)); `just bench --speed` was not run, so no speed figure exists.
Of the 23 runs of each dataset, 20 were predicted on phobos by the campaign that started on 2026-12-12 at 16:07 (commit `113050d`), `librivad-vit` once on the workstation on 2026-12-13 (commit `78ef441`) and `alkove` at both chunk sizes on the workstation on 2026-12-13 (commit `11fdc6c`); the runs were scored on the workstation on 2026-12-22.
[Report fields](#report-fields) and [Runs and omissions](#runs-and-omissions) give the details; [Unverified](#unverified) lists what could not be confirmed from a log or file of the run.

## Reading the numbers

- **Task difference.** The OpenVAD labels mark only the dominant speaker as speech ([ADR 0022](../adr/0022-frame-labels.md)); the reference systems detect any speech. Where a competing talker or babble is audible, a system that detects it is scored with false alarms. The numbers on `openvad-medium` therefore measure how well a system's idea of speech matches the dominant-speaker task, not detection quality in general ([ADR 0020](../adr/0020-evaluation-benchmarks.md)).
- **Floor rows.** `all-speech` and `rms-energy` are not reference VADs: they have no weights and give a floor beside the reference systems. `all-speech` outputs the constant 1.0. `rms-energy` maps the level of the last 20 ms to a score with fixed constants of our own: -60 dBFS gives 0, -20 dBFS gives 1, so the default threshold 0.5 sits at -40 dBFS ([RMS energy reference](../spec/benchmark-harness.md#rms-energy-reference)). Both emit one score per 10 ms, and a frame before the first emitted score takes 0.0 (causal hold), so the P_FA of `all-speech` is below 100% and depends on the chunk size. The minDCF of a detector that calls every frame non-speech is 0.1000 (10 times 0.01), which is the largest minDCF in the tables.
- **Non-causal rows.** pyannote, marblenet and librivad-vit are non-causal upper bounds: they received the whole file in one push, run once per dataset whatever the chunk size, are labelled non-causal in every table and have no latency or speed figure. marblenet is among them because it has no streaming mode.
- **Bold.** In every results table the best causal row and, separately, the best non-causal row of a metric are bold: the floor rows never are, and the Boundaries tables have none ([rule](../spec/benchmark-harness.md#scoring)).
- **Look-ahead of FireRed and TEN.** Both are reported with 0 ms look-ahead: for FireRed the upstream paper documents look-ahead order 0, for TEN no look-ahead is documented upstream, so 0 (sources in [Systems](#systems)). Readings of their source code are not used for latency ([harness spec](../spec/benchmark-harness.md#systems)).
- **Look-ahead of Alkove Cue.** `alkove` is the one reference row with look-ahead: 30 ms. Cue runs in steps of 30 ms and returns the probability of a step one step late, so a probability uses the 30 ms of audio after its frame; its algorithmic latency is the buffering delay plus 30 ms (sources in [Systems](#systems), details in the [adapter README](../../../benchmarking/adapters/alkove/README.md)). Its default threshold is 0.7, not 0.5, so its P_miss, P_FA and F1 are at another operating point than those of the rows at 0.5; AUC, AP, EER and minDCF are not.
- **Causal systems.** Every causal row gets the same fixed chunks: 512 samples (32 ms, the standard) and 320 samples (20 ms). Each adapter buffers to its model's native call size, and the driver holds the most recent emitted probability onto the 10 ms grid (never a later one), with 0.0 before the first emitted probability. Look-ahead counts as algorithmic latency, and the state is reset for every file ([harness spec](../spec/benchmark-harness.md#driver)).
- **Thresholds.** Every system is scored at its default threshold (`threshold_source` is `default` in every row), never tuned, on its raw `speech_prob` with no post-processing, so the numbers are untuned ([ADR 0020](../adr/0020-evaluation-benchmarks.md#scoring)). The threshold of each row and where upstream documents it are in [Systems](#systems). WebRTC gives a binary output per mode, so its rows have no AUC, AP, EER or minDCF (`n/a (binary)`). AUC, AP, EER and minDCF do not depend on the threshold; P_miss, P_FA, F1, DetER (missed plus falsely detected frames over the speech frames, so it can exceed 100%), the boundary columns, BG-FAR and the P_miss on the dominant speaker do. minDCF is the smallest `C_miss P_target P_miss + C_FA (1 - P_target) P_FA` over all thresholds, unnormalised, with P_target 0.01, C_miss 10 and C_FA 1, over the pooled frames of the stratum ([harness spec](../spec/benchmark-harness.md#scoring)).
- **Reference granularity.** Every row is scored against the reference `g200` (pauses shorter than 200 ms are labelled speech, [ADR 0022](../adr/0022-frame-labels.md#gap-rule)). Aligned sources are pause-level and CallHome is turn-level, so the pooled number of `openvad-medium` mixes the two ([ADR 0020](../adr/0020-evaluation-benchmarks.md#reporting)).
- **Masked frames** (label 2) are left out of every metric. `librivad-medium` has none. In `openvad-medium` 264,685 of 20,638,867 frames are masked (1.28%): 35.58% of CallHome's frames, 11.48% of SWC's and none of the other five sources (computed from `labels.parquet` and the manifest `source`).
- **Intervals.** 95% bootstrap intervals, 1,000 resamples, seed 0, resampling the bootstrap units of the manifest: the speaker, the call, the clip, or the clean utterance for LibriVAD. They are given as `value [lo, hi]` where a table has them; the boundary statistics have none.
- **LibriVAD interval note.** LibriVAD's bootstrap unit is the clean utterance (owner, 2026-12-04). The concatenated mixtures reuse the utterances of the plain ones, so the files are not independent units and the LibriVAD intervals are narrower than independent units would give.
- **BG-FAR note.** BG-FAR and the P_miss on the dominant speaker count the whole competing-talker segment as "talker speaks", pauses inside it included. The variant with a 6 dB margin is deferred ([ADR 0022](../adr/0022-frame-labels.md#background-false-alarm-rate)).
- **Seen noise.** LibriVAD `medium` test noise carries noise of the six DEMAND train scenes, and the LibriVAD paper's unseen categories (Babble, SSN, Domestic) are seen noise for OpenVAD, which trains on all nine; this matters when an OpenVAD row joins these tables ([ADR 0020](../adr/0020-evaluation-benchmarks.md#noise-in-the-test-audio)). librivad-vit is the ViT-MFCC `medium` checkpoint trained on LibriSpeech.
- **Scope.** 16 kHz only: the 8 kHz and telephone conditions ([ADR 0020](../adr/0020-evaluation-benchmarks.md#conditions)) are not run, and neither is the speed campaign. Every row has `collar_s` 0.0 and reference `g200`, so neither results file has a collar pass or a G = 0 table. The `.md` files beside the results hold more tables than this note copies: AP and the intervals per stratum, and for `openvad-medium` AUC and P_miss per read or spontaneous source (see [Reproduce](#reproduce)).

## Report fields

One value per machine, because the 46 runs (23 per dataset) ran on two machines: 40 on phobos (20 per dataset) and 6 on the workstation (3 per dataset: `librivad-vit` once, `alkove` at both chunk sizes). Ranges are over the `meta.json` files of the machine.

| Field | phobos (40 runs) | workstation (6 runs) | Source |
|---|---|---|---|
| Machine | phobos | workstation | `meta.json` `machine` (`phobos` as recorded; the workstation's recorded host name is not copied here) |
| CPU | AMD Ryzen 7 7700X 8-Core Processor; 8 cores, 1 thread per core as the system reports it (`/sys/devices/system/cpu/smt/control` reads `notsupported`), one L3 of 32 MiB | AMD Ryzen 9 7900X 12-Core Processor; 12 cores, 24 threads, L3 in two groups of 12 logical CPUs (cpu0-5,12-17 and cpu6-11,18-23), 2 x 32 MiB | `meta.json` `cpu_model`; `machine-state.log`; `lscpu` and sysfs on both machines, 2026-12-12 |
| Flags | avx2, fma, avx512f, avx512bw, avx512vl and avx512_vnni present (one identical flag list in all 40 runs) | the same six present (one identical flag list in all 6 runs) | `meta.json` `flags` |
| Tier | n/a: reference systems have no OpenVAD kernel tier; `OPENVAD_KERNEL` is unused | same | none |
| Kernel | 6.12.113-production+truenas | 6.18.67 | `meta.json` `kernel` |
| Python | 3.12.15 | 3.12.15 | `meta.json` `python` |
| Commit | `113050d` in all 40 runs; the campaign started on 2026-12-12 at 16:07 after phobos was fast-forwarded to it | `78ef441` (2 runs, `librivad-vit`), `11fdc6c` (4 runs, `alkove`) | `meta.json` `commit`; session notes for the start time |
| Governor and boost | powersave, boost on, in all 40 runs; `scaling_driver` amd-pstate-epp; `energy_performance_preference` power, read on 2026-12-12, not at run time | powersave, boost on, in all 6 runs; `scaling_driver` amd-pstate-epp, `energy_performance_preference` balance_performance | `meta.json` `governor`, `boost`; `machine-state.log`; sysfs on phobos |
| Compute threads | one per process: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` are 1 and `CUDA_VISIBLE_DEVICES` is empty (the driver refuses to start without them); `torch.set_num_threads(1)` in the four PyTorch adapters; ONNX Runtime intra-op and inter-op threads 1 in `silero`; the `alkove` engine's pool defaults to one thread | same | driver `machine.py` (`single_thread_env`); adapter sources; [alkove README](../../../benchmarking/adapters/alkove/README.md) |
| `threads` in `meta.json` | 4 to 6: the operating-system threads of the driver process when the record was taken (`/proc/self/task`), not a compute setting | 4: same meaning | `meta.json` `threads`; driver `machine.py` |
| Pinning | one logical CPU per run, set with `sched_setaffinity`; the recorded set is cpu 0 to 7 | one logical CPU per run; the recorded set is cpu 0 to 5 | `meta.json` `pinning` |
| Load average at start (1, 5, 15 min) | 1 min 3.59 to 11.01; 5 min 4.23 to 10.15; 15 min 4.40 to 9.53 | 1 min 1.29 to 4.07; 5 min 3.16 to 6.45; 15 min 4.44 to 7.34 | `meta.json` `load_average` |
| Memory (`MemTotal`) | 18,874,368 kB (18 GiB) | 32,458,000 kB | `/proc/meminfo` on both machines, 2026-12-12 |
| `target-cpu` | not recorded in `meta.json`; the repository never commits one | same | [build and hardware](build-and-hardware.md) |

The load average at the start of every run was above 1.0 on both machines. The cause was not recorded; parallel prediction jobs (one per physical core) are the likely cause, an inference. Predictions are not timed, so this enters no metric.

Versions: the packages of each adapter's own environment. `rustc` is not used. The runtime of every row, its version and its `uv.lock` are identical in the 46 runs of both machines.

| Rows | System version | Runtime | Python | `uv.lock` SHA-256 (first 12 hex) |
|---|---|---|---|---|
| `webrtc-m0` to `webrtc-m3` | 2.0.10 | py-webrtcvad 2.0.10 (C) | 3.12.15 | 91bb54e527b2 |
| `silero` | 6.3 | onnxruntime 1.32.0 | 3.12.15 | 9aff8a9d5273 |
| `ten` | 1.0.6.10 | ten-vad 1.0.6.10 (libten_vad, C++) | 3.12.15 | edaaedaadbe0 |
| `firered` | 0.0.2 | fireredvad 0.0.2, torch 2.11.0+cpu | 3.12.15 | 0e411b2e21cb |
| `alkove` | 0.6.1 | alkove 0.6.1 | 3.12.15 | d075f7d6b617 |
| `all-speech`, `rms-energy` | 1 | numpy 2.5.5 | 3.12.15 | c29d99fe0e6f |
| `pyannote` | 4.2.0 | pyannote.audio 4.2.0, torch 2.11.0+cpu | 3.12.15 | 3799046530ed |
| `marblenet` | 2.3.0 | nemo 2.3.0, torch 2.11.0+cpu | 3.12.15 | 96120b36e6c0 |
| `librivad-vit` | 29234bb66e04 | torch 2.11.0+cpu | 3.12.15 | 9207afab2b54 |

The `uv.lock` hash is taken from the adapter's `uv.lock` in this repository, for `alkove` from the one at `11fdc6c`. From `113050d` (the phobos runs) to HEAD, the only changes under `benchmarking/adapters/*/{src,system.toml,uv.lock}` and `benchmarking/driver/src` are the new `alkove` and `openvad` adapters and the `src` and `system.toml` of `librivad-vit` (`git diff --name-only`); the `alkove` and `librivad-vit` runs were made after `113050d`, and `openvad` has no run here. From `11fdc6c` (the `alkove` runs) to HEAD the only such changes are the new `openvad` adapter and the `alkove` adapter ([Runs and omissions](#runs-and-omissions)).
The uv version used at run time is not recorded.

## Data

| Dataset | Use | Files | Hours (measured) | Frames | Bootstrap units | Cache bytes | First prepare (wall, workers) | Rerun with a full cache (wall) | Refill after the cache was emptied (wall) |
|---|---|---|---|---|---|---|---|---|---|
| `librivad-medium` | accuracy | 20,844 | 64.474 | 23,211,036 | 386 | 14,856,536,441 | 113 s, 4 workers | 10 s (session notes, not in a log) | 194 s |
| `openvad-medium` | accuracy | 17,953 | 57.330 | 20,638,867 (20,374,182 scored) | 13,783 | 13,210,225,805 (phobos) | about 7 min on the workstation (workers not recorded); 518 s to fill the cache on phobos | not recorded | n/a |

Hours are the sum of `n_samples` over 16 kHz, from `manifest.parquet`; frames are the rows of `labels.parquet`, equal to the sum of `n_frames`.
The harness spec gives 20,844 files and 64.47 h for `librivad-medium` and 17,953 rows, 57.33 h, 7 sources and 46 languages for `openvad-medium` ([Datasets](../spec/benchmark-harness.md#datasets)); the measured files, hours and 7 sources agree, and the manifest has no language column, so the 46 languages are the spec figure and not recomputed.
The sources of `openvad-medium` are callhome, common-voice, fleurs, librivad, mls, swc and voxpopuli.
Cache bytes of `librivad-medium` are the workstation's (`data-measures.log`); those of `openvad-medium` are `du -sb` of phobos's cache on 2026-12-12, and no workstation figure was recorded. Both figures are 4 bytes per float32 sample (the manifest's `n_samples` sum to 3,302,197,375 for `openvad-medium` and 3,713,717,214 for `librivad-medium`) plus 80 bytes per file besides the samples plus the 65-byte `.source-digest` marker: `openvad-medium` 4 x 3,302,197,375 + 80 x 17,953 + 65 = 13,210,225,805 and `librivad-medium` 4 x 3,713,717,214 + 80 x 20,844 + 65 = 14,856,536,441 (the 80-byte header and the 65-byte marker were observed on phobos only, since the workstation cache is gone, so the `librivad-medium` figure rests on the same arithmetic; the directory's own size is not in either figure; `du -sb` re-run on phobos on 2026-12-12 gives 13,210,225,805 again, and `stat` gives the marker 65 bytes).
The cache is a temporary local copy under `$OPENVAD_BENCH_CACHE` (float32 WAV, the sense of [ADR 0024](../adr/0024-training-data-licence-policy.md)): it is wiped at a reboot, and a bench command with an empty cache stops and names `just bench-prepare` (`cold-cache.log`, 2026-12-11).

## Systems

Each row from `system.toml` of its adapter and the `meta.json` of its runs (the pin, version, runtime, weights hash and default threshold are identical in all 46 runs).

| Row | Upstream | Pin | Version |
|---|---|---|---|
| webrtc-m0 to webrtc-m3 | wiseman/py-webrtcvad | 2.0.10 | 2.0.10 |
| Silero VAD 6.3 | snakers4/silero-vad | 6.3 | 6.3 |
| ten | TEN-framework/ten-vad | 1.0.6.10 | 1.0.6.10 |
| firered | FireRedTeam/FireRedVAD | fireredvad==0.0.2 without its kaldiio dependency (NTT evaluation-only licence; replaced by _kaldiio_shim.py), weights revision 7990aaccc6b7 | 0.0.2 |
| alkove | alkove-ai/alkove-cue-1 | alkove==0.6.1 (PyPI), weights revision 0b404bbf29f3 | 0.6.1 |
| all-speech | none | none | 1 |
| rms-energy | none | none | 1 |
| pyannote | pyannote/segmentation-3.0 | pyannote.audio 4.2.0, weights revision e66f3d3b9eb0 | 4.2.0 |
| marblenet | nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0 | nemo_toolkit 2.3.0, weights revision 9d25eb877d9e | 2.3.0 |
| librivad-vit | zhenghuatan/LibriVAD | code commit 29234bb66e04, weights from LibriVAD/LibriVAD revision bc641946f7df | 29234bb66e04 |

| Row | Weights SHA-256 (first 12 hex) | Weights (bytes) | Code licence | Weights licence |
|---|---|---|---|---|
| webrtc-m0 to webrtc-m3 | none | none | MIT (py-webrtcvad); BSD-3-Clause (vendored WebRTC C code) | none |
| Silero VAD 6.3 | f6f4407b41e0 | 2,204,103 | MIT | MIT |
| ten | none | embedded in the binary | Apache-2.0 with Agora conditions: non-compete; Deploy only for your own Applications | as the code; the model is embedded in the binary |
| firered | ec88a8ae8ac5 | 2,283,513 (`model.pth.tar`; `cmvn.ark` adds 1,311) | Apache-2.0 | Apache-2.0 |
| alkove | b5b7b3e23920 | 1,334,468 (`alkove-cue-1.alk`) | Apache-2.0 | Apache-2.0 |
| all-speech | none | none | MPL-2.0 | none |
| rms-energy | none | none | MPL-2.0 | none |
| pyannote | da85c29829d4 | 5,905,440 | MIT | MIT (gated: accept the conditions on Hugging Face and use a token) |
| marblenet | 84bda37e925a | 501,760 | Apache-2.0 | NVIDIA Open Model License |
| librivad-vit | a2f086ae049a | 21,492,764 | MIT | CC BY-NC-SA 4.0 (benchmarking only, never redistributed) |

Weights bytes are the size of the file whose SHA-256 is pinned in `system.toml`, in `$OPENVAD_DATA_DIR/models/<adapter>/` (hash re-checked on 2026-12-12; for `alkove` the hash and the size 1,334,468 bytes were checked on 2026-12-13).

| Row | Causal | Look-ahead (ms) | Default threshold |
|---|---|---|---|
| webrtc-m0 to webrtc-m3 | yes | 0 | 0.50 (binary output) |
| Silero VAD 6.3 | yes | 0 | 0.50 |
| ten | yes | 0 | 0.50 |
| firered | yes | 0 | 0.50 |
| alkove | yes | 30 | 0.70 |
| all-speech | yes | 0 | 0.50 |
| rms-energy | yes | 0 | 0.50 |
| pyannote | no (whole file) | n/a (not used) | 0.50 |
| marblenet | no (whole file) | n/a (not used) | 0.30 |
| librivad-vit | no (whole file) | n/a (not used) | 0.50 |

The TEN VAD conditions (Agora non-compete, deploy only for your own applications) apply to its row ([ADR 0003](../adr/0003-isolated-benchmark-adapters.md), [adapter README](../../../benchmarking/adapters/ten/README.md)).

Sources of the look-ahead, from each `system.toml` (all rows declare 0 ms except `alkove`, 30 ms):

- `webrtc-m0` to `webrtc-m3`: `is_speech` takes one 10, 20 or 30 ms frame; the C core uses the current frame and state built from earlier audio, including a hang-over after speech, and no later audio.
- `silero`: `OnnxWrapper.__call__` at the v6.3 tag; the model sees the 64 samples before the window and the 512 samples of the window, nothing after.
- `ten`: none documented upstream, so 0.
- `firered`: arXiv 2603.10420 section 4.3: the streaming VAD uses look-ahead order 0.
- `alkove`: 30 ms. The model card's table says "1 step (30 ms) late", `alkove-cue-1.json` has `lag_steps` 1 for the `vad` plan, and `Cue::step` of `alkove` 0.6.1 returns the frame of the step before. It is look-ahead and not only a delayed output: replacing the audio from sample `480 (n + 1)` on changed probability `n`, and replacing it from `480 (n + 2)` on did not (adapter README).
- `all-speech`, `rms-energy`: a score is computed from the samples up to its `end_sample` only.
- `pyannote`, `marblenet`, `librivad-vit`: non-causal, so the figure is not used. pyannote slides a 10 s window with a 1 s step and overlap-adds; marblenet's receptive field is symmetric (an output frame depends on audio from 1.45 s before to 1.45 s after its position); the ViT normalises the whole file.

Sources of the default threshold, from each `system.toml`:

- `firered` 0.5: `FireRedStreamVadConfig.speech_threshold` and the `fireredvad --task stream_vad` command; the paper evaluates at 0.5. The upstream streaming examples use 0.4.
- `silero` 0.5: `get_speech_timestamps(threshold=0.5)` and `VADIterator(threshold=0.5)`.
- `alkove` 0.7: the model card's "Suggested decision" (speech starts when `speech` reaches 0.7) and `SpeechParams.confidence` of `alkove` 0.6.1. Upstream ends speech once the probability has stayed under 0.4 for 600 ms; the harness scores the raw probability at 0.7 and applies none of that. The card tunes 0.7 behind Alkove's Focus model, not for the raw input of this run.
- `ten` 0.5: the upstream README default, `TenVad(hop_size=256, threshold=0.5)`.
- `marblenet` 0.3: onset and offset 0.3 in `frame_vad_infer_postprocess.yaml` at NeMo v2.3.0, the config the model card's command names, without its padding and minimum durations; the model card gives 0.5 only as an example.
- `pyannote` 0.5: onset and offset 0.5 for a powerset model in `VoiceActivityDetection.__init__` (4.2.0), no minimum durations; upstream's score is a hard-argmax vote share, the harness scores the soft 1 - P(non-speech) at the same 0.5.
- `librivad-vit` 0.5: none documented; upstream decides by argmax, which is a softmax probability above 0.5.
- `webrtc-m0` to `webrtc-m3` 0.5: none; the output is 0 or 1, so 0.5 thresholds it at no information loss.
- `all-speech`, `rms-energy` 0.5: none documented; 0.5 lies below the constant 1.0 of `all-speech` and equals -40 dBFS on the mapping of `rms-energy`.

Latency of the causal rows, from the results files (identical in both datasets): the buffering delay is the largest `emit_sample - end_sample` over the pairs that the causal hold uses, the last pair of each full chunk, and the algorithmic latency is that delay plus the look-ahead ([harness spec](../spec/benchmark-harness.md#driver)). The driver's own values in `meta.json` cover every pair, so they are the same or larger.

| Row | Chunk (ms) | Buffering delay (ms) | Look-ahead (ms) | Algorithmic latency (ms) |
|---|---|---|---|---|
| webrtc-m0 | 32 | 28 | 0 | 28 |
| webrtc-m0 | 20 | 10 | 0 | 10 |
| webrtc-m1 | 32 | 28 | 0 | 28 |
| webrtc-m1 | 20 | 10 | 0 | 10 |
| webrtc-m2 | 32 | 28 | 0 | 28 |
| webrtc-m2 | 20 | 10 | 0 | 10 |
| webrtc-m3 | 32 | 28 | 0 | 28 |
| webrtc-m3 | 20 | 10 | 0 | 10 |
| Silero VAD 6.3 | 32 | 0 | 0 | 0 |
| Silero VAD 6.3 | 20 | 16 | 0 | 16 |
| ten | 32 | 0 | 0 | 0 |
| ten | 20 | 12 | 0 | 12 |
| firered | 32 | 9 | 0 | 9 |
| firered | 20 | 5 | 0 | 5 |
| alkove | 32 | 28 | 30 | 58 |
| alkove | 20 | 10 | 30 | 40 |
| all-speech | 32 | 8 | 0 | 8 |
| all-speech | 20 | 0 | 0 | 0 |
| rms-energy | 32 | 8 | 0 | 8 |
| rms-energy | 20 | 0 | 0 | 0 |

## LibriVAD medium test

### All files

Table A, the threshold-free metrics. WebRTC rows read `n/a (binary)`; `n/a` means the value does not exist.

| System | Chunk (ms) | AUC | AP | EER (%) | minDCF |
|---|---|---|---|---|---|
| webrtc-m0 | 32 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m0 | 20 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m1 | 32 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m1 | 20 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m2 | 32 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m2 | 20 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m3 | 32 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m3 | 20 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| Silero VAD 6.3 | 32 | **0.9337** [0.9311, 0.9362] | **0.9761** [0.9745, 0.9775] | **13.57** [13.26, 13.87] | **0.0617** [0.0601, 0.0633] |
| Silero VAD 6.3 | 20 | 0.9322 [0.9295, 0.9347] | 0.9755 [0.9739, 0.9769] | 13.76 [13.44, 14.06] | 0.0623 [0.0608, 0.0639] |
| ten | 32 | 0.9098 [0.9071, 0.9125] | 0.9654 [0.9632, 0.9676] | 16.25 [15.96, 16.55] | 0.0766 [0.0754, 0.0777] |
| ten | 20 | 0.9102 [0.9075, 0.9129] | 0.9656 [0.9634, 0.9678] | 16.14 [15.85, 16.44] | 0.0764 [0.0753, 0.0775] |
| firered | 32 | 0.9168 [0.9140, 0.9197] | 0.9685 [0.9663, 0.9706] | 15.64 [15.32, 15.97] | 0.0705 [0.0690, 0.0720] |
| firered | 20 | 0.9198 [0.9170, 0.9226] | 0.9696 [0.9674, 0.9717] | 15.34 [15.02, 15.69] | 0.0698 [0.0683, 0.0714] |
| alkove | 32 | 0.9159 [0.9123, 0.9193] | 0.9662 [0.9632, 0.9688] | 14.96 [14.59, 15.34] | 0.0717 [0.0687, 0.0747] |
| alkove | 20 | 0.9227 [0.9192, 0.9261] | 0.9693 [0.9662, 0.9718] | 14.24 [13.88, 14.60] | 0.0668 [0.0638, 0.0699] |
| all-speech | 32 | 0.5053 [0.5048, 0.5059] | 0.7508 [0.7394, 0.7618] | 49.73 [49.70, 49.76] | 0.1000 [0.1000, 0.1000] |
| all-speech | 20 | 0.5018 [0.5016, 0.5020] | 0.7494 [0.7382, 0.7604] | 49.91 [49.90, 49.92] | 0.1000 [0.1000, 0.1000] |
| rms-energy | 32 | 0.7504 [0.7457, 0.7549] | 0.8753 [0.8685, 0.8818] | 31.09 [30.67, 31.51] | 0.1000 [0.1000, 0.1000] |
| rms-energy | 20 | 0.7491 [0.7444, 0.7536] | 0.8747 [0.8680, 0.8813] | 31.16 [30.75, 31.59] | 0.1000 [0.1000, 0.1000] |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |
| pyannote | whole file | 0.9590 [0.9564, 0.9617] | 0.9843 [0.9830, 0.9856] | 11.00 [10.62, 11.37] | 0.0528 [0.0504, 0.0555] |
| marblenet | whole file | 0.9280 [0.9250, 0.9308] | 0.9725 [0.9707, 0.9741] | 16.20 [15.82, 16.56] | 0.0679 [0.0662, 0.0695] |
| librivad-vit | whole file | **0.9834** [0.9824, 0.9843] | **0.9942** [0.9937, 0.9946] | **6.77** [6.58, 6.98] | **0.0346** [0.0336, 0.0356] |

Table B, the metrics at the default threshold of each row.

| System | Chunk (ms) | Threshold | P_miss (%) | P_FA (%) | F1 | Speech prior (%) | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | 32 | 0.50 | 1.22 [1.15, 1.30] | 74.26 [73.16, 75.31] | 0.8831 [0.8776, 0.8886] | 74.88 | 26.14 |
| webrtc-m0 | 20 | 0.50 | **1.09** [1.01, 1.16] | 73.85 [72.75, 74.89] | 0.8844 [0.8789, 0.8898] | 74.88 | 25.86 |
| webrtc-m1 | 32 | 0.50 | 1.58 [1.48, 1.67] | 70.01 [68.88, 71.09] | 0.8870 [0.8818, 0.8922] | 74.88 | 25.07 |
| webrtc-m1 | 20 | 0.50 | 1.42 [1.33, 1.51] | 69.53 [68.41, 70.60] | 0.8885 [0.8833, 0.8936] | 74.88 | 24.74 |
| webrtc-m2 | 32 | 0.50 | 2.63 [2.48, 2.77] | 63.65 [62.57, 64.78] | 0.8904 [0.8853, 0.8952] | 74.88 | 23.98 |
| webrtc-m2 | 20 | 0.50 | 2.46 [2.31, 2.59] | 63.00 [61.90, 64.12] | 0.8921 [0.8870, 0.8970] | 74.88 | 23.59 |
| webrtc-m3 | 32 | 0.50 | 3.97 [3.77, 4.17] | 59.63 [58.54, 60.75] | 0.8890 [0.8843, 0.8938] | 74.88 | 23.98 |
| webrtc-m3 | 20 | 0.50 | 3.79 [3.60, 3.99] | 58.98 [57.88, 60.09] | 0.8908 [0.8861, 0.8955] | 74.88 | 23.58 |
| Silero VAD 6.3 | 32 | 0.50 | 9.23 [8.92, 9.57] | 19.00 [18.42, 19.64] | **0.9208** [0.9182, 0.9232] | 74.88 | **15.61** |
| Silero VAD 6.3 | 20 | 0.50 | 9.33 [9.01, 9.68] | 19.32 [18.74, 19.95] | 0.9198 [0.9172, 0.9222] | 74.88 | 15.81 |
| ten | 32 | 0.50 | 9.04 [8.71, 9.35] | 26.84 [26.06, 27.64] | 0.9097 [0.9069, 0.9124] | 74.88 | 18.05 |
| ten | 20 | 0.50 | 8.97 [8.63, 9.27] | 27.10 [26.32, 27.90] | 0.9097 [0.9069, 0.9123] | 74.88 | 18.06 |
| firered | 32 | 0.50 | 7.46 [7.13, 7.76] | 28.26 [27.39, 29.19] | 0.9161 [0.9131, 0.9191] | 74.88 | 16.95 |
| firered | 20 | 0.50 | 7.25 [6.92, 7.54] | 27.58 [26.71, 28.51] | 0.9183 [0.9153, 0.9213] | 74.88 | 16.50 |
| alkove | 32 | 0.70 | 19.87 [19.21, 20.56] | 10.08 [9.54, 10.64] | 0.8733 [0.8688, 0.8772] | 74.88 | 23.26 |
| alkove | 20 | 0.70 | 19.54 [18.88, 20.24] | **9.02** [8.52, 9.52] | 0.8770 [0.8727, 0.8809] | 74.88 | 22.57 |
| all-speech | 32 | 0.50 | 0.00 [0.00, 0.00] | 98.93 [98.82, 99.04] | 0.8576 [0.8502, 0.8648] | 74.88 | 33.20 |
| all-speech | 20 | 0.50 | 0.00 [0.00, 0.00] | 99.64 [99.61, 99.68] | 0.8568 [0.8494, 0.8639] | 74.88 | 33.43 |
| rms-energy | 32 | 0.50 | 1.37 [1.22, 1.53] | 86.79 [85.80, 87.78] | 0.8661 [0.8597, 0.8726] | 74.88 | 30.48 |
| rms-energy | 20 | 0.50 | 1.34 [1.20, 1.49] | 87.36 [86.36, 88.39] | 0.8656 [0.8591, 0.8719] | 74.88 | 30.65 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | whole file | 0.50 | **0.91** [0.80, 1.02] | 44.46 [42.40, 46.54] | 0.9260 [0.9229, 0.9291] | 74.88 | 15.83 |
| marblenet | whole file | 0.30 | 2.36 [2.19, 2.53] | 40.40 [39.05, 41.95] | 0.9246 [0.9218, 0.9273] | 74.88 | 15.91 |
| librivad-vit | whole file | 0.50 | 3.06 [2.88, 3.25] | **12.57** [12.21, 12.96] | **0.9638** [0.9622, 0.9653] | 74.88 | **7.28** |

Both tables: 20,844 files, 64.47 h, 23,211,036 frames (all scored), 386 bootstrap units (clean utterances), 9 noises, 6 SNRs, plain and concatenated; the speech prior is 74.88%.

### By noise type

The 32 ms chunk for the causal rows, whole file for the non-causal rows, point values. AP, the intervals and the 20 ms chunk stay in the results parquet on the share.

**AUC**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| Babble | 0.8011 | 0.7143 | 0.7511 | **0.8114** | 0.5053 | 0.7397 | 0.8195 | 0.7857 | **0.8916** |
| City | **0.9537** | 0.9429 | 0.9430 | 0.9165 | 0.5053 | 0.7448 | 0.9742 | 0.9388 | **0.9886** |
| Domestic | **0.9712** | 0.9655 | 0.9666 | 0.9462 | 0.5053 | 0.7547 | 0.9804 | 0.9703 | **0.9938** |
| Nature | **0.9693** | 0.9563 | 0.9634 | 0.9486 | 0.5053 | 0.7608 | 0.9808 | 0.9695 | **0.9940** |
| Office | **0.9445** | 0.9415 | 0.9373 | 0.8955 | 0.5053 | 0.7793 | 0.9536 | 0.9539 | **0.9938** |
| Public | **0.9344** | 0.9031 | 0.9166 | 0.8885 | 0.5053 | 0.7395 | 0.9506 | 0.9123 | **0.9835** |
| SSN | 0.9204 | 0.9306 | **0.9354** | 0.9079 | 0.5053 | 0.7188 | 0.9689 | 0.9478 | **0.9883** |
| Street | **0.9617** | 0.9399 | 0.9494 | 0.9392 | 0.5053 | 0.7617 | 0.9778 | 0.9466 | **0.9908** |
| Transport | **0.9719** | 0.9645 | 0.9654 | 0.9488 | 0.5053 | 0.7635 | 0.9796 | 0.9709 | **0.9953** |

**EER (%)**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| Babble | 28.46 | 35.19 | 32.38 | **26.34** | 49.73 | 32.03 | 25.61 | 30.04 | **20.06** |
| City | **10.59** | 12.48 | 12.55 | 14.85 | 49.73 | 31.53 | 8.05 | 14.26 | **5.41** |
| Domestic | **7.80** | 9.23 | 8.84 | 10.55 | 49.73 | 30.77 | 6.96 | 10.27 | **3.61** |
| Nature | **7.70** | 10.20 | 9.11 | 10.04 | 49.73 | 30.38 | 6.92 | 10.58 | **3.62** |
| Office | **12.23** | 12.24 | 13.11 | 15.32 | 49.73 | 28.56 | 11.36 | 12.36 | **3.75** |
| Public | **13.72** | 17.48 | 15.76 | 18.43 | 49.73 | 32.11 | 12.03 | 16.91 | **6.84** |
| SSN | **13.67** | 14.44 | 14.20 | 16.10 | 49.73 | 33.39 | 9.05 | 13.76 | **5.45** |
| Street | **9.13** | 12.83 | 10.88 | 11.74 | 49.73 | 30.18 | 7.41 | 13.59 | **4.69** |
| Transport | **7.55** | 9.00 | 8.95 | 10.23 | 49.73 | 29.84 | 7.18 | 9.51 | **3.20** |

**minDCF**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| Babble | 0.0869 | 0.0969 | 0.0917 | **0.0803** | 0.1000 | 0.1000 | 0.0879 | 0.0881 | **0.0770** |
| City | **0.0464** | 0.0497 | 0.0482 | 0.0672 | 0.1000 | 0.1000 | 0.0405 | 0.0607 | **0.0241** |
| Domestic | **0.0378** | 0.0392 | 0.0420 | 0.0567 | 0.1000 | 0.1000 | 0.0360 | 0.0456 | **0.0189** |
| Nature | **0.0386** | 0.0412 | 0.0397 | 0.0548 | 0.1000 | 0.1000 | 0.0350 | 0.0450 | **0.0165** |
| Office | **0.0674** | 0.0683 | 0.0753 | 0.1000 | 0.1000 | 0.1000 | 0.0658 | 0.0556 | **0.0178** |
| Public | **0.0508** | 0.0645 | 0.0593 | 0.0712 | 0.1000 | 0.1000 | 0.0477 | 0.0625 | **0.0288** |
| SSN | 0.0499 | 0.0509 | **0.0491** | 0.0668 | 0.1000 | 0.1000 | 0.0459 | 0.0568 | **0.0219** |
| Street | **0.0421** | 0.0516 | 0.0448 | 0.0601 | 0.1000 | 0.1000 | 0.0371 | 0.0533 | **0.0222** |
| Transport | **0.0392** | 0.0428 | 0.0401 | 0.0588 | 0.1000 | 0.1000 | 0.0364 | 0.0403 | **0.0153** |

**P_miss (%) at the default threshold**

| Stratum | webrtc-m0 | webrtc-m1 | webrtc-m2 | webrtc-m3 | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Babble | **0.22** | 0.33 | 0.88 | 1.51 | 1.57 | 0.52 | 0.30 | 32.34 | 0.00 | 1.02 | 0.24 | **0.03** | 1.56 |
| City | **0.45** | 0.67 | 1.17 | 2.28 | 11.26 | 11.23 | 6.76 | 21.88 | 0.00 | 1.14 | **0.79** | 5.99 | 4.42 |
| Domestic | **2.68** | 3.17 | 4.94 | 7.02 | 7.13 | 5.92 | 6.43 | 14.27 | 0.00 | 1.45 | **0.67** | 1.12 | 2.65 |
| Nature | **1.43** | 1.87 | 3.10 | 4.73 | 8.44 | 9.84 | 8.47 | 13.50 | 0.00 | 1.64 | **0.83** | 1.30 | 2.87 |
| Office | **1.89** | 2.40 | 3.80 | 5.65 | 5.60 | 5.48 | 5.42 | 12.36 | 0.00 | 2.11 | **0.55** | 0.76 | 2.57 |
| Public | **0.94** | 1.27 | 2.34 | 3.31 | 12.26 | 10.49 | 7.48 | 22.76 | 0.00 | 0.89 | **2.08** | 3.61 | 4.10 |
| SSN | **0.78** | 1.13 | 2.06 | 2.86 | 22.36 | 25.13 | 20.76 | 29.91 | 0.00 | 0.61 | **1.68** | 3.80 | 4.23 |
| Street | **1.10** | 1.47 | 2.52 | 3.81 | 8.42 | 7.93 | 6.42 | 18.03 | 0.00 | 1.47 | **0.69** | 3.91 | 3.11 |
| Transport | **1.54** | 1.88 | 2.82 | 4.55 | 6.03 | 4.85 | 5.14 | 13.82 | 0.00 | 1.97 | **0.65** | 0.72 | 2.07 |

### By SNR

Same rows and columns.

**AUC**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| -5 dB | **0.8290** | 0.8068 | 0.8141 | 0.8104 | 0.5053 | 0.5793 | 0.9055 | 0.8343 | **0.9366** |
| 0 dB | **0.9035** | 0.8725 | 0.8772 | 0.8938 | 0.5053 | 0.6656 | 0.9463 | 0.8972 | **0.9697** |
| 5 dB | **0.9374** | 0.9099 | 0.9153 | 0.9265 | 0.5053 | 0.7693 | 0.9633 | 0.9346 | **0.9850** |
| 10 dB | **0.9590** | 0.9331 | 0.9386 | 0.9405 | 0.5053 | 0.8418 | 0.9700 | 0.9543 | **0.9917** |
| 15 dB | **0.9685** | 0.9500 | 0.9539 | 0.9481 | 0.5053 | 0.8911 | 0.9755 | 0.9647 | **0.9946** |
| 20 dB | **0.9726** | 0.9626 | 0.9645 | 0.9536 | 0.5053 | 0.9227 | 0.9807 | 0.9703 | **0.9960** |

**EER (%)**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| -5 dB | **22.61** | 25.93 | 24.68 | 26.46 | 49.73 | 44.43 | 17.78 | 24.89 | **13.95** |
| 0 dB | **16.60** | 19.88 | 19.22 | 17.98 | 49.73 | 36.58 | 12.75 | 19.19 | **9.39** |
| 5 dB | 13.61 | 15.90 | 15.64 | **13.51** | 49.73 | 30.18 | 10.09 | 14.66 | **6.46** |
| 10 dB | **10.48** | 13.41 | 13.35 | 11.10 | 49.73 | 24.18 | 9.04 | 12.08 | **4.63** |
| 15 dB | **8.58** | 11.42 | 11.37 | 9.81 | 49.73 | 18.92 | 8.08 | 10.74 | **3.55** |
| 20 dB | **7.76** | 9.76 | 9.69 | 9.08 | 49.73 | 14.86 | 7.11 | 9.98 | **2.95** |

**minDCF**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| -5 dB | **0.0932** | 0.0968 | 0.0975 | 0.0952 | 0.1000 | 0.1000 | 0.0791 | 0.0948 | **0.0701** |
| 0 dB | **0.0818** | 0.0920 | 0.0896 | 0.0833 | 0.1000 | 0.1000 | 0.0650 | 0.0875 | **0.0487** |
| 5 dB | **0.0630** | 0.0820 | 0.0754 | 0.0716 | 0.1000 | 0.1000 | 0.0522 | 0.0755 | **0.0308** |
| 10 dB | **0.0454** | 0.0692 | 0.0591 | 0.0641 | 0.1000 | 0.0700 | 0.0460 | 0.0597 | **0.0208** |
| 15 dB | **0.0375** | 0.0557 | 0.0463 | 0.0595 | 0.1000 | 0.0537 | 0.0402 | 0.0472 | **0.0159** |
| 20 dB | **0.0347** | 0.0430 | 0.0377 | 0.0559 | 0.1000 | 0.0439 | 0.0326 | 0.0400 | **0.0137** |

**P_miss (%) at the default threshold**

| Stratum | webrtc-m0 | webrtc-m1 | webrtc-m2 | webrtc-m3 | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -5 dB | **0.57** | 0.81 | 1.50 | 2.24 | 22.14 | 20.14 | 14.73 | 45.40 | 0.00 | 0.06 | **2.19** | 8.84 | 5.25 |
| 0 dB | **0.62** | 0.83 | 1.44 | 2.31 | 9.69 | 10.69 | 8.22 | 25.36 | 0.00 | 0.06 | **0.66** | 1.98 | 3.92 |
| 5 dB | **0.79** | 1.04 | 1.78 | 2.85 | 6.84 | 7.57 | 6.14 | 15.55 | 0.00 | 0.14 | **0.60** | 0.85 | 3.05 |
| 10 dB | **1.15** | 1.54 | 2.65 | 4.05 | 5.93 | 6.23 | 5.47 | 12.02 | 0.00 | 0.52 | **0.64** | 0.78 | 2.48 |
| 15 dB | **1.80** | 2.37 | 3.99 | 5.84 | 5.55 | 5.20 | 5.16 | 10.75 | 0.00 | 1.91 | **0.67** | 0.83 | 2.02 |
| 20 dB | **2.41** | 2.86 | 4.40 | 6.51 | 5.24 | 4.43 | 5.06 | 10.17 | 0.00 | 5.50 | **0.70** | 0.87 | 1.67 |

### Plain and concatenated

Same rows and columns.

**AUC**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| plain | **0.9211** | 0.8998 | 0.9137 | 0.8972 | 0.5121 | 0.7409 | 0.9427 | 0.9147 | **0.9820** |
| concatenated | **0.9390** | 0.9139 | 0.9178 | 0.9258 | 0.5024 | 0.7488 | 0.9659 | 0.9339 | **0.9849** |

**EER (%)**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| plain | **14.80** | 16.84 | 15.63 | 16.83 | 49.39 | 31.69 | 12.42 | 17.15 | **6.86** |
| concatenated | **12.97** | 15.91 | 15.64 | 13.83 | 49.88 | 31.33 | 10.33 | 15.62 | **6.55** |

**minDCF**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|
| plain | **0.0636** | 0.0741 | 0.0685 | 0.0780 | 0.1000 | 0.1000 | 0.0611 | 0.0673 | **0.0339** |
| concatenated | **0.0606** | 0.0774 | 0.0712 | 0.0671 | 0.1000 | 0.1000 | 0.0494 | 0.0677 | **0.0337** |

**P_miss (%) at the default threshold**

| Stratum | webrtc-m0 | webrtc-m1 | webrtc-m2 | webrtc-m3 | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | **1.21** | 1.56 | 2.57 | 3.86 | 9.31 | 9.06 | 7.48 | 20.84 | 0.00 | 1.23 | **0.94** | 2.39 | 3.45 |
| concatenated | **1.24** | 1.59 | 2.69 | 4.08 | 9.14 | 9.03 | 7.45 | 18.81 | 0.00 | 1.52 | **0.88** | 2.32 | 2.64 |

## OpenVAD Medium test

### All rows (pooled)

Tables A and B as above, competing talkers left in, one pooled number, no per-source split.

| System | Chunk (ms) | AUC | AP | EER (%) | minDCF |
|---|---|---|---|---|---|
| webrtc-m0 | 32 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m0 | 20 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m1 | 32 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m1 | 20 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m2 | 32 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m2 | 20 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m3 | 32 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| webrtc-m3 | 20 | n/a (binary) | n/a (binary) | n/a (binary) | n/a (binary) |
| Silero VAD 6.3 | 32 | **0.9072** [0.9038, 0.9106] | **0.8500** [0.8396, 0.8609] | **15.73** [15.42, 16.07] | **0.0881** [0.0860, 0.0899] |
| Silero VAD 6.3 | 20 | 0.9065 [0.9031, 0.9099] | 0.8492 [0.8388, 0.8601] | 15.80 [15.49, 16.14] | 0.0882 [0.0861, 0.0899] |
| ten | 32 | 0.8666 [0.8621, 0.8709] | 0.8018 [0.7891, 0.8142] | 19.87 [19.48, 20.28] | 0.0925 [0.0910, 0.0939] |
| ten | 20 | 0.8668 [0.8623, 0.8712] | 0.8022 [0.7895, 0.8145] | 19.83 [19.44, 20.23] | 0.0925 [0.0910, 0.0938] |
| firered | 32 | 0.8932 [0.8903, 0.8961] | 0.8260 [0.8167, 0.8355] | 18.25 [17.97, 18.56] | 0.0896 [0.0883, 0.0907] |
| firered | 20 | 0.8946 [0.8917, 0.8975] | 0.8274 [0.8180, 0.8369] | 18.14 [17.84, 18.44] | 0.0895 [0.0882, 0.0906] |
| alkove | 32 | 0.8766 [0.8725, 0.8803] | 0.7723 [0.7623, 0.7816] | 19.23 [18.81, 19.72] | 0.1000 [0.1000, 0.1000] |
| alkove | 20 | 0.8791 [0.8750, 0.8827] | 0.7752 [0.7651, 0.7845] | 18.99 [18.57, 19.48] | 0.1000 [0.1000, 0.1000] |
| all-speech | 32 | 0.5021 [0.5020, 0.5021] | 0.3885 [0.3794, 0.3980] | 49.90 [49.89, 49.90] | 0.1000 [0.1000, 0.1000] |
| all-speech | 20 | 0.5007 [0.5007, 0.5007] | 0.3878 [0.3787, 0.3973] | 49.97 [49.97, 49.97] | 0.1000 [0.1000, 0.1000] |
| rms-energy | 32 | 0.6797 [0.6741, 0.6849] | 0.5290 [0.5201, 0.5384] | 38.47 [38.05, 38.95] | 0.1000 [0.1000, 0.1000] |
| rms-energy | 20 | 0.6791 [0.6735, 0.6844] | 0.5284 [0.5195, 0.5379] | 38.55 [38.12, 39.03] | 0.1000 [0.1000, 0.1000] |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |
| pyannote | whole file | 0.9307 [0.9274, 0.9336] | 0.8725 [0.8614, 0.8829] | **14.09** [13.75, 14.44] | 0.0850 [0.0826, 0.0875] |
| marblenet | whole file | 0.9093 [0.9059, 0.9128] | 0.8537 [0.8434, 0.8648] | 16.37 [16.02, 16.70] | 0.0863 [0.0840, 0.0881] |
| librivad-vit | whole file | **0.9308** [0.9285, 0.9332] | **0.8920** [0.8859, 0.8984] | 15.23 [14.91, 15.51] | **0.0712** [0.0698, 0.0724] |

| System | Chunk (ms) | Threshold | P_miss (%) | P_FA (%) | F1 | Speech prior (%) | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | 32 | 0.50 | 1.64 [1.52, 1.76] | 69.74 [69.12, 70.39] | 0.6375 [0.6284, 0.6465] | 38.75 | 111.87 |
| webrtc-m0 | 20 | 0.50 | **1.52** [1.40, 1.65] | 69.66 [69.04, 70.31] | 0.6382 [0.6291, 0.6473] | 38.75 | 111.64 |
| webrtc-m1 | 32 | 0.50 | 2.04 [1.91, 2.17] | 67.62 [66.99, 68.28] | 0.6427 [0.6337, 0.6517] | 38.75 | 108.92 |
| webrtc-m1 | 20 | 0.50 | 1.91 [1.78, 2.05] | 67.54 [66.91, 68.20] | 0.6435 [0.6345, 0.6526] | 38.75 | 108.66 |
| webrtc-m2 | 32 | 0.50 | 3.97 [3.79, 4.17] | 62.27 [61.63, 62.96] | 0.6523 [0.6432, 0.6613] | 38.75 | 102.39 |
| webrtc-m2 | 20 | 0.50 | 3.82 [3.64, 4.02] | 62.18 [61.54, 62.87] | 0.6532 [0.6442, 0.6623] | 38.75 | 102.11 |
| webrtc-m3 | 32 | 0.50 | 8.10 [7.77, 8.44] | 54.64 [53.96, 55.39] | 0.6605 [0.6520, 0.6695] | 38.75 | 94.46 |
| webrtc-m3 | 20 | 0.50 | 7.94 [7.61, 8.28] | 54.52 [53.84, 55.27] | 0.6618 [0.6532, 0.6708] | 38.75 | 94.11 |
| Silero VAD 6.3 | 32 | 0.50 | 13.04 [12.53, 13.53] | 17.91 [17.43, 18.40] | **0.8079** [0.8015, 0.8144] | 38.75 | **41.35** |
| Silero VAD 6.3 | 20 | 0.50 | 13.13 [12.62, 13.62] | 17.97 [17.49, 18.46] | 0.8071 [0.8007, 0.8136] | 38.75 | 41.53 |
| ten | 32 | 0.50 | 14.35 [13.73, 14.98] | 26.42 [25.85, 26.99] | 0.7533 [0.7454, 0.7608] | 38.75 | 56.11 |
| ten | 20 | 0.50 | 14.27 [13.65, 14.91] | 26.46 [25.89, 27.03] | 0.7535 [0.7457, 0.7611] | 38.75 | 56.09 |
| firered | 32 | 0.50 | 9.18 [8.87, 9.49] | 28.64 [28.11, 29.22] | 0.7694 [0.7625, 0.7764] | 38.75 | 54.44 |
| firered | 20 | 0.50 | 8.96 [8.65, 9.28] | 28.51 [27.99, 29.10] | 0.7711 [0.7642, 0.7781] | 38.75 | 54.03 |
| alkove | 32 | 0.70 | 26.25 [25.06, 27.53] | 14.92 [14.52, 15.33] | 0.7475 [0.7382, 0.7561] | 38.75 | 49.83 |
| alkove | 20 | 0.70 | 25.95 [24.75, 27.25] | **14.76** [14.36, 15.17] | 0.7503 [0.7410, 0.7590] | 38.75 | 49.28 |
| all-speech | 32 | 0.50 | 0.01 [0.01, 0.01] | 99.58 [99.57, 99.59] | 0.5596 [0.5501, 0.5693] | 38.75 | 157.41 |
| all-speech | 20 | 0.50 | 0.00 [0.00, 0.00] | 99.86 [99.86, 99.86] | 0.5589 [0.5494, 0.5687] | 38.75 | 157.84 |
| rms-energy | 32 | 0.50 | 16.25 [15.55, 16.96] | 55.80 [55.04, 56.63] | 0.6159 [0.6096, 0.6223] | 38.75 | 104.45 |
| rms-energy | 20 | 0.50 | 16.22 [15.53, 16.94] | 55.92 [55.16, 56.74] | 0.6156 [0.6094, 0.6221] | 38.75 | 104.61 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | whole file | 0.50 | 3.39 [3.15, 3.65] | 30.24 [29.68, 30.84] | 0.7906 [0.7838, 0.7971] | 38.75 | 51.19 |
| marblenet | whole file | 0.30 | 8.34 [7.87, 8.80] | **25.15** [24.60, 25.71] | **0.7922** [0.7853, 0.7994] | 38.75 | **48.09** |
| librivad-vit | whole file | 0.50 | **3.22** [3.05, 3.41] | 34.55 [34.08, 35.06] | 0.7699 [0.7630, 0.7772] | 38.75 | 57.84 |

Both tables: 17,953 rows, 57.33 h, 7 sources, 20,374,182 scored frames of 20,638,867 (264,685 masked), 13,783 bootstrap units; the speech prior is 38.75%. The harness spec gives 46 languages (not recomputed).

### Competing-talker rows

| System | Chunk (ms) | BG-FAR (%) | P_miss on the dominant speaker (%) |
|---|---|---|---|
| webrtc-m0 | 32 | 87.66 [86.66, 88.57] | 0.50 [0.29, 0.81] |
| webrtc-m0 | 20 | 88.10 [87.09, 89.02] | **0.45** [0.24, 0.75] |
| webrtc-m1 | 32 | 87.19 [86.20, 88.09] | 0.54 [0.31, 0.86] |
| webrtc-m1 | 20 | 87.62 [86.60, 88.52] | 0.48 [0.26, 0.80] |
| webrtc-m2 | 32 | 82.65 [81.53, 83.78] | 1.27 [0.86, 1.80] |
| webrtc-m2 | 20 | 83.10 [81.97, 84.22] | 1.19 [0.78, 1.72] |
| webrtc-m3 | 32 | 71.08 [69.40, 72.53] | 4.74 [3.67, 5.96] |
| webrtc-m3 | 20 | 71.48 [69.80, 72.95] | 4.63 [3.56, 5.85] |
| Silero VAD 6.3 | 32 | 61.72 [60.60, 62.86] | 3.71 [3.30, 4.24] |
| Silero VAD 6.3 | 20 | 61.61 [60.50, 62.75] | 3.75 [3.33, 4.29] |
| ten | 32 | 60.83 [59.45, 62.12] | 6.49 [5.69, 7.41] |
| ten | 20 | 60.88 [59.51, 62.18] | 6.48 [5.67, 7.39] |
| firered | 32 | 58.77 [57.43, 60.04] | 4.46 [3.80, 5.19] |
| firered | 20 | 58.98 [57.62, 60.24] | 4.28 [3.64, 5.01] |
| alkove | 32 | **48.49** [47.01, 49.86] | 11.09 [9.88, 12.47] |
| alkove | 20 | 48.70 [47.21, 50.06] | 10.88 [9.69, 12.25] |
| all-speech | 32 | 99.99 [99.99, 100.00] | 0.00 [0.00, 0.00] |
| all-speech | 20 | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] |
| rms-energy | 32 | 59.46 [57.63, 61.07] | 13.53 [11.99, 15.18] |
| rms-energy | 20 | 59.86 [58.00, 61.45] | 13.43 [11.89, 15.07] |
| **Non-causal upper bounds (whole file)** |  |  |  |
| pyannote | whole file | 72.82 [71.59, 74.13] | 1.32 [0.89, 1.86] |
| marblenet | whole file | 73.82 [72.47, 75.13] | 1.98 [1.44, 2.69] |
| librivad-vit | whole file | **67.44** [66.26, 68.64] | **1.19** [0.98, 1.39] |

The competing-talker rows are the 2,360 rows of condition `competing` (13.1% of the 17,953 rows; 2,193 bootstrap units), the only rows with competing frames.
Their `competing` frames in `labels.parquet`: 481,909 are labelled 0 (the talker speaks, the dominant speaker is silent; the denominator of BG-FAR), 321,178 are labelled 1 (both speak; the denominator of the P_miss on the dominant speaker) and 1,167 are labelled 2.
The `babble` rows have no competing frames and are in the pooled tables only.

## Boundaries

Per dataset, pooled over all files at the default threshold. Delays are in milliseconds, negative when early; the shares are over the scored onsets and offsets. The rule (from the [harness spec](../spec/benchmark-harness.md#scoring)):

- A detected onset is the first frame of a run of at least 5 frames (50 ms) at or above the threshold that ends after the reference onset (a run that ends before it is a false alarm). The onset delay is its distance from the reference onset, searched from 200 ms before the reference onset to the end of the reference segment, negative when early. A segment without one has a missed onset.
- The offset delay is measured the same way with runs below the threshold: from where the detector turns off for good, searched from 200 ms before the reference offset up to the next reference onset. A segment where it does not turn off in that window has a missed offset (for `all-speech` the detector never drops). A drop that starts earlier and is not ended by a detected run before the reference offset is premature.
- A merged onset (the detector is already on before the search window and stays on) and a premature offset are counted and left out of the delays.
- A false speech-off is a drop of the output inside a reference segment that is recovered before the segment ends; its rate is per second of reference speech in the detected segments.
- An edge is scored only where the frame just outside the segment is label 0 and at least 5 frames follow the boundary up to the file end. An offset is scored only where the segment has a detection, so the scored offsets differ by row (last column).
- Per source, derived from `labels.parquet` and the manifest `source` with this rule: no CallHome onset is scored (0 of the 29,892 scored onsets; CallHome masks ±0.25 s around each turn boundary, [ADR 0022](../adr/0022-frame-labels.md)), and none of the 30,130 offsets that meet the edge rule (before any detection is required) is in CallHome, so no CallHome offset is scored either. Offsets by source were not derived beyond this.

### `librivad-medium`

95,256 onsets are scored in every row.

| System | Chunk (ms) | Onset delay median (ms) | Onset delay p90 (ms) | Offset delay median (ms) | Offset delay p90 (ms) | Missed onsets (%) | Missed offsets (%) | Merged onsets | Premature offsets | Offsets scored | False speech-offs (per s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| webrtc-m0 | 32 | 70 | 110 | 150 | 290 | 0.00 | 77.02 | 67,906 | 75 | 95,040 | 0.020 |
| webrtc-m0 | 20 | 60 | 100 | 140 | 280 | 0.00 | 76.19 | 67,381 | 88 | 95,040 | 0.018 |
| webrtc-m1 | 32 | 70 | 120 | 140 | 260 | 0.00 | 72.97 | 64,024 | 124 | 95,040 | 0.027 |
| webrtc-m1 | 20 | 60 | 110 | 120 | 250 | 0.00 | 72.02 | 63,383 | 155 | 95,040 | 0.024 |
| webrtc-m2 | 32 | 80 | 130 | 80 | 200 | 0.01 | 65.05 | 57,071 | 394 | 95,030 | 0.070 |
| webrtc-m2 | 20 | 60 | 110 | 70 | 190 | 0.01 | 63.90 | 56,140 | 467 | 95,034 | 0.069 |
| webrtc-m3 | 32 | 80 | 140 | 60 | 170 | 0.02 | 60.34 | 52,699 | 623 | 95,023 | 0.134 |
| webrtc-m3 | 20 | 70 | 120 | 50 | 160 | 0.01 | 59.23 | 51,800 | 719 | 95,034 | 0.138 |
| Silero VAD 6.3 | 32 | 90 | 160 | 30 | 90 | 1.33 | 27.23 | 23,396 | 2,940 | 93,782 | 0.162 |
| Silero VAD 6.3 | 20 | 90 | 170 | 30 | 100 | 1.32 | 27.84 | 23,771 | 2,873 | 93,783 | 0.164 |
| ten | 32 | 90 | 170 | 30 | 110 | 0.93 | 32.72 | 28,693 | 3,689 | 94,152 | 0.160 |
| ten | 20 | 80 | 170 | 20 | 110 | 0.96 | 32.67 | 28,148 | 3,758 | 94,131 | 0.142 |
| firered | 32 | 90 | 160 | 30 | 110 | 0.58 | 33.00 | 29,021 | 2,544 | 94,490 | 0.115 |
| firered | 20 | 80 | 150 | 30 | 100 | 0.57 | 32.18 | 27,836 | 2,705 | 94,498 | 0.099 |
| alkove | 32 | 160 | 310 | 30 | 100 | 6.08 | 19.73 | 15,575 | 4,222 | 89,267 | 0.276 |
| alkove | 20 | 140 | 290 | 20 | 90 | 6.04 | 17.94 | 14,130 | 4,623 | 89,303 | 0.283 |
| all-speech | 32 | -150 | -50 | n/a | n/a | 0.00 | 100.00 | 89,424 | 0 | 95,040 | 0.000 |
| all-speech | 20 | -140 | -70 | n/a | n/a | 0.00 | 100.00 | 90,828 | 0 | 95,040 | 0.000 |
| rms-energy | 32 | -10 | 80 | 20 | 340 | 0.01 | 86.03 | 73,243 | 73 | 95,033 | 0.054 |
| rms-energy | 20 | 0 | 70 | 10 | 360 | 0.00 | 87.27 | 72,281 | 80 | 95,040 | 0.041 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |  |  |  |  |
| pyannote | whole file | -20 | 40 | 20 | 190 | 0.30 | 71.06 | 69,941 | 556 | 94,757 | 0.001 |
| marblenet | whole file | 0 | 60 | 0 | 140 | 0.83 | 73.65 | 67,185 | 1,626 | 94,271 | 0.006 |
| librivad-vit | whole file | 10 | 70 | 0 | 60 | 0.10 | 24.25 | 20,386 | 2,639 | 94,944 | 0.031 |

### `openvad-medium`

29,892 onsets are scored in every row.

| System | Chunk (ms) | Onset delay median (ms) | Onset delay p90 (ms) | Offset delay median (ms) | Offset delay p90 (ms) | Missed onsets (%) | Missed offsets (%) | Merged onsets | Premature offsets | Offsets scored | False speech-offs (per s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| webrtc-m0 | 32 | 60 | 100 | 220 | 1330 | 0.16 | 56.67 | 20,357 | 89 | 30,082 | 0.042 |
| webrtc-m0 | 20 | 40 | 80 | 210 | 1310 | 0.15 | 55.76 | 20,227 | 96 | 30,085 | 0.042 |
| webrtc-m1 | 32 | 60 | 100 | 210 | 1280 | 0.18 | 52.45 | 19,467 | 123 | 30,074 | 0.058 |
| webrtc-m1 | 20 | 50 | 80 | 200 | 1250 | 0.17 | 51.57 | 19,329 | 134 | 30,077 | 0.060 |
| webrtc-m2 | 32 | 60 | 100 | 140 | 930 | 0.30 | 41.73 | 16,739 | 251 | 30,038 | 0.153 |
| webrtc-m2 | 20 | 50 | 90 | 120 | 910 | 0.30 | 40.96 | 16,608 | 269 | 30,040 | 0.159 |
| webrtc-m3 | 32 | 70 | 130 | 100 | 600 | 1.04 | 32.14 | 13,700 | 614 | 29,818 | 0.297 |
| webrtc-m3 | 20 | 60 | 110 | 90 | 590 | 1.04 | 31.59 | 13,636 | 652 | 29,819 | 0.312 |
| Silero VAD 6.3 | 32 | 70 | 230 | 70 | 210 | 4.00 | 10.37 | 4,410 | 1,346 | 28,937 | 0.243 |
| Silero VAD 6.3 | 20 | 80 | 240 | 70 | 220 | 3.99 | 10.46 | 4,442 | 1,326 | 28,938 | 0.244 |
| ten | 32 | 70 | 290 | 90 | 460 | 5.64 | 18.65 | 7,061 | 1,530 | 28,440 | 0.197 |
| ten | 20 | 70 | 290 | 90 | 470 | 5.79 | 18.85 | 6,948 | 1,514 | 28,398 | 0.182 |
| firered | 32 | 80 | 190 | 70 | 420 | 1.27 | 14.43 | 6,713 | 1,049 | 29,748 | 0.213 |
| firered | 20 | 70 | 180 | 70 | 420 | 1.29 | 14.39 | 6,610 | 1,098 | 29,740 | 0.198 |
| alkove | 32 | 130 | 570 | 80 | 220 | 8.61 | 5.82 | 3,158 | 1,657 | 27,513 | 0.340 |
| alkove | 20 | 120 | 550 | 60 | 210 | 8.54 | 5.43 | 3,126 | 1,750 | 27,535 | 0.355 |
| all-speech | 32 | -120 | -10 | n/a | n/a | 0.00 | 100.00 | 29,154 | 0 | 30,129 | 0.000 |
| all-speech | 20 | -120 | -30 | n/a | n/a | 0.00 | 100.00 | 29,289 | 0 | 30,130 | 0.000 |
| rms-energy | 32 | 60 | 120 | 0 | 390 | 2.07 | 38.46 | 14,504 | 1,326 | 29,508 | 0.810 |
| rms-energy | 20 | 40 | 100 | -10 | 390 | 2.13 | 39.16 | 14,298 | 1,452 | 29,492 | 0.775 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |  |  |  |  |
| pyannote | whole file | -30 | 40 | 80 | 1030 | 2.17 | 41.29 | 15,227 | 531 | 29,482 | 0.012 |
| marblenet | whole file | -20 | 130 | 40 | 970 | 5.43 | 43.03 | 16,735 | 1,816 | 28,512 | 0.016 |
| librivad-vit | whole file | -30 | 20 | 70 | 530 | 0.15 | 13.27 | 7,830 | 695 | 30,085 | 0.080 |

## Runs and omissions

- **Rows.** All thirteen rows of this note ran on both datasets: 23 runs each (ten causal rows at 32 and 20 ms, three non-causal rows once), 46 in all. `librivad-vit-concat` (a fourteenth row in `librivad-vit/system.toml`, ADR 0003) is not among the 46 and has no row in this note. The two results files name each run by its `run_id`, and every one of the 46 has a `meta.json` under `runs/<system>/<run_id>/`. `runs/<system>/` also holds run directories with other run ids that no results file refers to.
- **Where and when.**

| When | Machine | What ran | Source |
|---|---|---|---|
| 2026-12-12 from 16:07 to 2026-12-13 00:48 | phobos | The campaign script `campaign-2026-12-12.sh` at `113050d`: prepare `librivad-small` and `librivad-medium`, a bare `just bench` (both datasets, every row at both chunk sizes) and `just bench-meta`. The 40 phobos runs come from it. The end is the common write time of their `meta.json` files (00:48), not a log time. | session notes for the start time; `meta.json` `commit` and file times; the script's log on phobos was not read |
| 2026-12-13, `meta.json` written at 20:43 | workstation | `librivad-vit`, once per dataset, at `78ef441`. | `meta.json` |
| 2026-12-13, `meta.json` written at 21:00 | workstation | `alkove` at both chunk sizes on both datasets, 4 runs at `11fdc6c`. | `meta.json` |

- **Run ids.** A run id hashes everything that can change a prediction (the inputs are listed under [Reproduce](#reproduce)) but neither the commit nor the machine.
- **Alkove version.** The `alkove` runs are `alkove` 0.6.1 runs. The adapter runs 0.6.4, which hears a voice that already talks when a file starts ([alkove README](../../../benchmarking/adapters/alkove/README.md)), so they are no longer current run ids and the commands under [Reproduce](#reproduce) do not give the `alkove` rows of these tables.
- **No speed figure.** `just bench --speed` was not run: no real-time factor, push time or timing-run peak memory exists. The governor stayed `powersave` in every run.
- **Conditions.** The 8 kHz and telephone condition datasets were not prepared (`benchmarks/prepared/` holds `librivad-small`, `librivad-medium` and `openvad-medium` only), so no condition table exists.
- **Verification.** `just bench-verify` ran on 2026-12-09 on the workstation at `29f0c0f` for the ten rows of the first seven adapters, rc 0 each, on 10 files of `librivad-small` at chunks of 512, 320 and 97 samples: 170 checks and 0 failures for `silero`, `ten` and `firered`; for `webrtc-m0` to `webrtc-m3` 90, 91, 106 and 107 checks with 0 failures and, not counted among them, 80, 79, 64 and 63 inconclusive poison checks (the noise changed no pair, so the check proves nothing; `verify.py` counts them apart). Each of the four rows therefore attempted 170 checks: 20 chunk-invariance checks and 150 poison checks (10 files, 3 chunk sizes, 5 pairs). The three non-causal rows have nothing to verify. No verify log exists for `all-speech` and `rms-energy`, or on phobos (`verify-summary.log`); the driver's verify rule for a declared `constant_output` came after the run. For `alkove`, `just bench-verify alkove` ran on 2026-12-13 on the workstation before its runs: 170 checks, 0 failures (from the session's work-state record; no log of it is kept, see [Unverified](#unverified)).
- **Peak memory against the budgets.** The largest `peak_rss_mb` in the `meta.json` files of each row is below the `peak_rss_mb` budget of its `system.toml` in 10 of the 13 rows. It exceeds the budget in `silero` (306 against 300), `webrtc-m1` (309 against 300) and `webrtc-m2` (302 against 300), all three on `librivad-medium`; whether the scheduler's memory guard held with these budgets was not checked ([Unverified](#unverified)). The two budgets are set again with the native 8 kHz rows ([harness spec](../spec/benchmark-harness.md#deferred)).

Largest `peak_rss_mb` of the runs of each row (both chunk sizes), against the budget in its `system.toml`:

| Row | `peak_rss_mb` in `system.toml` (MB) | Largest, `librivad-medium` (MB) | Largest, `openvad-medium` (MB) | Machine |
|---|---|---|---|---|
| webrtc-m0 | 300 | 296 | 236 | phobos |
| webrtc-m1 | 300 | 309 | 237 | phobos |
| webrtc-m2 | 300 | 302 | 238 | phobos |
| webrtc-m3 | 300 | 293 | 232 | phobos |
| Silero VAD 6.3 | 300 | 306 | 254 | phobos |
| ten | 310 | 308 | 285 | phobos |
| firered | 580 | 510 | 449 | phobos |
| alkove | 300 | 286 | 240 | workstation |
| all-speech | 400 | 374 | 304 | phobos |
| rms-energy | 400 | 393 | 338 | phobos |
| pyannote | 810 | 805 | 759 | phobos |
| marblenet | 980 | 937 | 927 | phobos |
| librivad-vit | 710 | 706 | 614 | workstation |

## Reproduce

```
just bench-prepare librivad-medium
just bench-prepare openvad-medium
just bench-fetch <system>      # silero, firered, marblenet, pyannote, librivad-vit, alkove; ten and webrtc-m0 need no weights
just bench-prepare librivad-small   # bench-verify reads it
just bench-verify <system>     # each causal reference row
just bench --dataset librivad-medium
just bench --dataset openvad-medium
```

A bare `just bench` takes both datasets, every row and both chunk sizes; here the rows ran on two machines ([Report fields](#report-fields)).
The weights are the pinned revisions in each `system.toml`; `pyannote` needs a Hugging Face login for the gated model.
A run id hashes the manifest SHA-256, the chunk size (none for a non-causal row), the sample rate, the row name and version, the weights SHA-256, the SHA-256 of the adapter's `uv.lock`, and the digests of the adapter's sources (`src/**/*.py` and `system.toml`) and of the driver's sources (`src/**/*.py`). It does not contain the commit, so any checkout with the same inputs reuses the runs.
The commits of the runs are in [Report fields](#report-fields).

The full tables are on the share, under `$OPENVAD_DATA_DIR/benchmarks/`:

- `results/librivad-medium.md` and `.parquet`, `results/openvad-medium.md` and `.parquet`: every stratum, both chunk sizes, AP, all intervals and the boundary counts; `openvad-medium.md` also has AUC and P_miss per read or spontaneous source.
- `runs/<system>/<run_id>/meta.json`: the report fields of each run.
- `prepared/<dataset>/manifest.parquet` and `labels.parquet`.

## Unverified

Each item below could not be confirmed from a log or file of the run, or was checked only in part. A claim above that rests on one of them carries the qualification given here.

- The campaign that produced the 40 phobos runs (`campaign-2026-12-12.sh`, log `~/logs/campaign-2026-12-12.log` on phobos) was not read (phobos could not be read from the workstation when this note was updated): its end (00:48 is the write time of the `meta.json` files, not a log time), its steps and any failed job are not confirmed.
- The results files carry no commit; each row has the SHA-256 of the scoring code (`scorer_sha256`).
- Whether the scheduler's memory guard held with the budgets that `silero`, `webrtc-m1` and `webrtc-m2` exceed ([Runs and omissions](#runs-and-omissions)) was not checked.
- The 170 checks and 0 failures of `just bench-verify alkove` come from the session notes of 2026-12-13; no verify log of it exists (`verify-summary.log` has the other rows only).
- `COLLAR_S = 0.25` against the dataset lane's collar, and whether the dataset lane writes the G = 0 sidecars as specified, are not verified: no collar or G = 0 section exists in either results file (every row has `collar_s` 0.0 and reference `g200`, checked in the parquet), and `benchmarks/prepared/` holds no `labels-g0.parquet`.
- VoxPopuli's place among the spontaneous sources is an assumption (results `.md`, Notes).
- The cause of the load average above 1.0 at the start of the runs (ranges in [Report fields](#report-fields)) was not determined; parallel jobs are an inference. No metric depends on it, because predictions are not timed.
- Machine facts read on 2026-12-12 (`energy_performance_preference`, `MemTotal`, `lscpu`, `smt/control` and the cache size of phobos; `MemTotal` of the workstation) are not run-time records; the run-time ones are in `meta.json`.
- Not recorded: the uv version at run time; the start of the workstation's `openvad-medium` prepare and its worker count; a workstation cache size for `openvad-medium`; the wall time of the `librivad-medium` no-op prepare rerun in any log (the session notes say 10 s, the rerun log has no timing line); whether a `target-cpu` was set in any shell (`meta.json` has no field for it).
- The 46 languages of `openvad-medium` are the spec figure (the manifest has no language column).

## Sources

Files and logs behind the numbers (the first four items lie outside the repository):

- `$OPENVAD_DATA_DIR/benchmarks/results/*.parquet` and `*.md`, `runs/*/*/meta.json`, `prepared/<dataset>/manifest.parquet` and `labels.parquet`, `models/<adapter>/`, all read on 2026-12-12 and 2026-12-13 (results, runs and the `alkove` weights on 2026-12-13).
- Workstation logs in `~/.local/state/openvad-bench/`: `data-measures.log`, `machine-state.log`, `prepare-librivad-medium*.log`, `refill-librivad-medium.log`, `cold-cache.log`, `verify-*.log`, `verify-summary.log`.
- Phobos logs in `~/logs/`: `bench-openvad-medium.log` (the 518 s cache fill); `du -sb` and `stat` of its cache `/tmp/openvad-bench/openvad-medium`.
- The session notes of 2026-12-09 to 2026-12-13 (git-ignored, not published): the start time of the campaign, the 10 s prepare rerun and the `alkove` verify count.
- In the repository: `benchmarking/adapters/*/system.toml` and `README.md`, `benchmarking/driver/src/openvad_bench_driver/{machine,verify,digest}.py`, `benchmarking/bench/src/openvad_bench/{schedule,boundaries}.py`, `benchmarking/adapters/_template/measure_rss.sh`, the [benchmark harness spec](../spec/benchmark-harness.md), [ADR 0020](../adr/0020-evaluation-benchmarks.md) and [ADR 0022](../adr/0022-frame-labels.md).
