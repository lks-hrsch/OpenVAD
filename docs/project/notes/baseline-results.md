# Baseline results

The baseline of the reference VADs: fourteen rows (ten causal ones and four non-causal upper bounds) on audio at 16 kHz, and `alkove-8k`, which is Alkove Cue fed 8 kHz audio. No OpenVAD model is in these tables.
The datasets are the LibriVAD `medium` test and the OpenVAD Medium test split, each at 16 kHz, in the 8 kHz condition and in the telephone condition, plus AVA-Speech and Simsamu ([Data](#data)). Every system is scored at its default threshold.
Made with `just bench` ([benchmark harness spec](../spec/benchmark-harness.md)); `just bench --speed` was not run, so no speed figure exists.
48 later runs cover the telephone condition with 5 % packet loss. They have a [section of their own](#telephone-with-5--packet-loss) and are in no other count, range or table of this note.
The 202 runs were predicted on phobos (154) and on the workstation (48) at four commits. The result files of the 202 runs were written on 2026-12-23 on phobos at `51f316c4`: the eight datasets of the rows at 16 kHz by a scoring of all finished runs, the five native 8 kHz datasets by the run that predicted `alkove-8k`.
[Report fields](#report-fields) and [Runs and omissions](#runs-and-omissions) give the details; [Unverified](#unverified) lists what could not be confirmed from a log or file of the run.

## Findings

- At the 32 ms chunk, Silero VAD 6.3 has the highest AUC of the causal rows in every dataset and condition (on AVA-Speech 0.001 above firered), with Simsamu taken without the collar; with the collar firered is above it (0.978 against 0.974).
- From 16 kHz to 8 kHz the AUC on LibriVAD falls most for marblenet and ten (0.06) and, among the reference VADs, least for librivad-vit (0.007); on OpenVAD Medium it falls most for alkove (0.04).
- The telephone AUC of every row that has one is within 0.005 of its 8 kHz AUC on both test sets.
- 5 % packet loss lowers the telephone AUC of every reference VAD that has one by 0.0122 or less on both test sets: among the causal ones least for ten (0.0001 and 0.0015), most for alkove (0.0108 and 0.0122).
- `alkove-8k` is above `alkove` in AUC on the four condition datasets (by 0.02 to 0.05) but below it on Simsamu (0.903 against 0.916 without the collar), and above it in F1 at 0.7 on all five (by 0.11 to 0.18).

## Reading the numbers

- **Task difference.** The OpenVAD labels mark only the dominant speaker as speech ([ADR 0022](../adr/0022-frame-labels.md)); the reference systems detect any speech. Where a competing talker or babble is audible, a system that detects it is scored with false alarms. The numbers on `openvad-medium` and its conditions therefore measure how well a system's idea of speech matches the dominant-speaker task, not detection quality in general ([ADR 0020](../adr/0020-evaluation-benchmarks.md)). The labels of AVA-Speech and Simsamu count any speech, so this difference does not arise there.
- **Floor rows.** `all-speech` and `rms-energy` are not reference VADs: they have no weights and give a floor beside the reference systems. `all-speech` outputs the constant 1.0. `rms-energy` maps the level of the last 20 ms to a score with fixed constants of our own: -60 dBFS gives 0, -20 dBFS gives 1, so the default threshold 0.5 sits at -40 dBFS ([RMS energy reference](../spec/benchmark-harness.md#rms-energy-reference)). Both emit one score per 10 ms, and a frame before the first emitted score takes 0.0 (causal hold), so the P_FA of `all-speech` is below 100% and depends on the chunk size. The minDCF of a detector that calls every frame non-speech is 0.1000 (10 times 0.01), which is the largest minDCF in the tables.
- **Non-causal rows.** pyannote, marblenet, librivad-vit and librivad-vit-concat are non-causal upper bounds: they received the whole file in one push, run once per dataset whatever the chunk size, are labelled non-causal in every table and have no latency or speed figure. marblenet is among them because it has no streaming mode.
- **Bold.** In every results table the best causal row and, separately, the best non-causal row of a metric are bold: the floor rows never are, and the Boundaries tables have none ([rule](../spec/benchmark-harness.md#scoring)). `alkove-8k` competes with the causal rows in the tables where it stands.
- **Look-ahead of FireRed and TEN.** Both are reported with 0 ms look-ahead: for FireRed the upstream paper documents look-ahead order 0, for TEN no look-ahead is documented upstream, so 0 (sources in [Systems](#systems)). Readings of their source code are not used for latency ([harness spec](../spec/benchmark-harness.md#systems)).
- **Look-ahead of Alkove Cue.** `alkove` and `alkove-8k` are the only reference rows with look-ahead: 30 ms and 31.5 ms. Cue runs in steps of 30 ms and returns the probability of a step one step late, so a probability uses the 30 ms of audio after its frame; `alkove-8k` adds 1.5 ms of the package's resampler. The algorithmic latency is the buffering delay plus the look-ahead (sources in [Systems](#systems), details in the [adapter README](../../../benchmarking/adapters/alkove/README.md)). The default threshold of both rows is 0.7, not 0.5, so their P_miss, P_FA and F1 are at another operating point than those of the rows at 0.5; AUC, AP, EER and minDCF are not.
- **Causal systems.** Every causal row gets the same fixed chunks: 512 samples (32 ms, the standard) and 320 samples (20 ms); `alkove-8k` gets the same durations of 8 kHz audio, 256 and 160 samples. Each adapter buffers to its model's native call size, and the driver holds the most recent emitted probability onto the 10 ms grid (never a later one), with 0.0 before the first emitted probability. Look-ahead counts as algorithmic latency, and the state is reset for every file ([harness spec](../spec/benchmark-harness.md#driver)).
- **Thresholds.** Every system is scored at its default threshold (`threshold_source` is `default` in every row), never tuned, on its raw `speech_prob` with no post-processing, so the numbers are untuned ([ADR 0020](../adr/0020-evaluation-benchmarks.md#scoring)). The threshold of each row and where upstream documents it are in [Systems](#systems). WebRTC gives a binary output per mode, so its rows have no AUC, AP, EER or minDCF (`n/a (binary)`). AUC, AP, EER and minDCF do not depend on the threshold; P_miss, P_FA, F1, DetER (missed plus falsely detected frames over the speech frames, so it can exceed 100%), the boundary columns, BG-FAR and the P_miss on the dominant speaker do. minDCF is the smallest `C_miss P_target P_miss + C_FA (1 - P_target) P_FA` over all thresholds, unnormalised, with P_target 0.01, C_miss 10 and C_FA 1, over the pooled frames of the stratum ([harness spec](../spec/benchmark-harness.md#scoring)).
- **Reference granularity.** Every row carries the reference `g200`: in the word-aligned sources of `openvad-medium`, pauses shorter than 200 ms are labelled speech ([ADR 0022](../adr/0022-frame-labels.md#gap-rule)). Aligned sources are pause-level and CallHome is turn-level, so the pooled number of `openvad-medium` mixes the two ([ADR 0020](../adr/0020-evaluation-benchmarks.md#reporting)). Simsamu is turn-level. AVA-Speech has its own human segment labels and LibriVAD keeps its own labels.
- **Masked frames** (label 2) are left out of every metric. `librivad-medium` has none. In `openvad-medium` 264,685 of 20,638,867 frames are masked (1.28%): 35.58% of CallHome's frames, 11.48% of SWC's and none of the other five sources (computed from `labels.parquet` and the manifest `source`). AVA-Speech masks 249 of 13,590,072 frames; the labels of Simsamu mask none, and only its collar pass leaves frames out. A condition dataset has the labels of its base, byte for byte.
- **Intervals.** 95% bootstrap intervals, 1,000 resamples, seed 0, resampling the bootstrap units of the manifest: the speaker, the call, the clip, the clean utterance for LibriVAD, the video for AVA-Speech or the recording for Simsamu. They are given as `value [lo, hi]` where a table has them; the boundary statistics have none.
- **LibriVAD interval note.** LibriVAD's bootstrap unit is the clean utterance (owner, 2026-12-04). The concatenated mixtures reuse the utterances of the plain ones, so the files are not independent units and the LibriVAD intervals are narrower than independent units would give.
- **BG-FAR note.** BG-FAR and the P_miss on the dominant speaker count the whole competing-talker segment as "talker speaks", pauses inside it included. The variant with a 6 dB margin is deferred ([ADR 0022](../adr/0022-frame-labels.md#background-false-alarm-rate)).
- **Seen noise.** LibriVAD `medium` test noise carries noise of the six DEMAND train scenes, and the LibriVAD paper's unseen categories (Babble, SSN, Domestic) are seen noise for OpenVAD, which trains on all nine; this matters when an OpenVAD row joins these tables ([ADR 0020](../adr/0020-evaluation-benchmarks.md#noise-in-the-test-audio)). librivad-vit is the ViT-MFCC `medium` checkpoint trained on LibriSpeech and librivad-vit-concat the one trained on LibriSpeechConcat.
- **Scope.** Run for every one of the fourteen rows: `librivad-medium` and `openvad-medium` at 16 kHz, at 8 kHz (`-8k`) and in the telephone condition with A-law (`-tel`), `ava` and `simsamu` ([conditions](../adr/0020-evaluation-benchmarks.md#conditions)). Telephone with 5 % packet loss (`-tel5`) ran for the same fourteen rows in a later campaign ([section](#telephone-with-5--packet-loss)). Not run for the reference systems: Picovoice and the speed campaign. Every row copied here has reference `g200` and `collar_s` 0.0, except in the second table of [Simsamu](#simsamu), which is its pass with a collar of 0.25 s (`collar_s` 0.25). The `.md` files beside the results hold more tables than this note copies: AUC and P_miss per stratum with intervals, the boundary tables of the other datasets, AUC and P_miss per class of AVA-Speech and per role of Simsamu, and for `openvad-medium` and its conditions AUC and P_miss per read or spontaneous source (see [Reproduce](#reproduce)). AP per stratum, and EER and minDCF per stratum beyond the LibriVAD `medium` tables of this note, are only in the parquet files.

## Report fields

One value per machine, because the 202 runs ran on two machines: 154 on phobos and 48 on the workstation. Ranges are over the `meta.json` files of the machine.

| Field | phobos (154 runs) | workstation (48 runs) | Source |
|---|---|---|---|
| Machine | phobos | workstation | `meta.json` `machine` (`phobos` as recorded; the workstation's recorded host name is not copied here) |
| CPU | AMD Ryzen 7 7700X 8-Core Processor; 8 cores, 1 thread per core as the system reports it (`/sys/devices/system/cpu/smt/control` reads `notsupported`), one L3 of 32 MiB | AMD Ryzen 9 7900X 12-Core Processor; 12 cores, 24 threads, L3 in two groups of 12 logical CPUs (cpu0-5,12-17 and cpu6-11,18-23), 2 x 32 MiB | `meta.json` `cpu_model`; `machine-state.log`; `lscpu` and sysfs on both machines, 2026-12-12 |
| Flags | avx2, fma, avx512f, avx512bw, avx512vl and avx512_vnni present (one identical flag list in all 154 runs) | the same six present (one identical flag list in all 48 runs) | `meta.json` `flags` |
| Tier | n/a: reference systems have no OpenVAD kernel tier; `OPENVAD_KERNEL` is unused | same | none |
| Kernel | 6.12.113-production+truenas (40 runs), 6.12.120-production+truenas (114) | 6.18.67 (4 runs), 6.18.68 (44) | `meta.json` `kernel` |
| Python | 3.12.15 | 3.12.15 | `meta.json` `python` |
| Commit | `113050d` (40 runs), `49891db1` (88), `51f316c4` (26) | `78ef441` (4 runs), `49891db1` (44) | `meta.json` `commit` |
| Governor and boost | powersave, boost on, in all 154 runs; `scaling_driver` amd-pstate-epp; `energy_performance_preference` power, read on 2026-12-12, not at run time | powersave, boost on, in all 48 runs; `scaling_driver` amd-pstate-epp, `energy_performance_preference` balance_performance, read on 2026-12-12 | `meta.json` `governor`, `boost`; `machine-state.log`; sysfs on phobos |
| Compute threads | one per process: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS` are 1 and `CUDA_VISIBLE_DEVICES` is empty (the driver refuses to start without them); `torch.set_num_threads(1)` in the PyTorch adapters (`firered`, `librivad-vit`, `marblenet`, `pyannote`); ONNX Runtime intra-op and inter-op threads 1 in `silero`; the `alkove` engine's pool defaults to one thread | same | driver `machine.py` (`single_thread_env`); adapter sources; [alkove README](../../../benchmarking/adapters/alkove/README.md) |
| `threads` in `meta.json` | 4 to 6: the operating-system threads of the driver process when the record was taken (`/proc/self/task`), not a compute setting | 4 to 6: same meaning | `meta.json` `threads`; driver `machine.py` |
| Pinning | one logical CPU per run, set with `sched_setaffinity`; the recorded set is cpu 0 to 7 | one logical CPU per run; the recorded set is cpu 0 to 10 | `meta.json` `pinning` |
| Load average at start (1, 5, 15 min) | 1 min 1.68 to 13.98; 5 min 4.20 to 11.61; 15 min 4.40 to 10.69 | 1 min 1.29 to 136.03; 5 min 3.16 to 105.71; 15 min 5.58 to 70.09 | `meta.json` `load_average` |
| Memory (`MemTotal`) | 18,874,368 kB (18 GiB) | 32,458,000 kB | `/proc/meminfo` on both machines, 2026-12-12 |
| `target-cpu` | not recorded in `meta.json`; the repository never commits one | same | [build and hardware](build-and-hardware.md) |

The 4 runs at `78ef441` are `librivad-vit` and `librivad-vit-concat` on `librivad-medium` and `openvad-medium`, made on the workstation; every other row of these two datasets ran on phobos.

The load average at the start of every run was above 1.0 on both machines, and above 100 for some `ava` and `simsamu` runs on the workstation. The cause was not recorded; parallel prediction jobs (one per physical core) are the likely cause of the low values, an inference, and do not explain the high ones. Predictions are not timed, so this enters no metric.

Versions: the packages of each adapter's own environment. `rustc` is not used. The version, runtime and pin of every row are identical in all its runs.

| Rows | System version | Runtime | Python | `uv.lock` SHA-256 (first 12 hex) |
|---|---|---|---|---|
| `webrtc-m0` to `webrtc-m3` | 2.0.10 | py-webrtcvad 2.0.10 (C) | 3.12.15 | 91bb54e527b2 |
| `silero` | 6.3 | onnxruntime 1.32.0 | 3.12.15 | 9aff8a9d5273 |
| `ten` | 1.0.6.10 | ten-vad 1.0.6.10 (libten_vad, C++) | 3.12.15 | edaaedaadbe0 |
| `firered` | 0.0.2 | fireredvad 0.0.2, torch 2.11.0+cpu | 3.12.15 | 0e411b2e21cb |
| `alkove`, `alkove-8k` | 0.6.4 | alkove 0.6.4 | 3.12.15 | 4beda9eee689 |
| `all-speech`, `rms-energy` | 1 | numpy 2.5.5 | 3.12.15 | c29d99fe0e6f |
| `pyannote` | 4.2.0 | pyannote.audio 4.2.0, torch 2.11.0+cpu | 3.12.15 | 3799046530ed |
| `marblenet` | 2.3.0 | nemo 2.3.0, torch 2.11.0+cpu | 3.12.15 | 96120b36e6c0 |
| `librivad-vit`, `librivad-vit-concat` | 29234bb66e04 | torch 2.11.0+cpu | 3.12.15 | 9207afab2b54 |

The `uv.lock` hash is taken from the adapter's `uv.lock` in this repository. A results file holds only runs whose run id is current for the checkout that scored it, and a run id hashes the adapter's lock and sources and the driver's sources ([Reproduce](#reproduce)). Nothing under `benchmarking/adapters/*/{src,system.toml,uv.lock}` or `benchmarking/driver/src` differs between `51f316c4` and the commit of this note's tables (`git diff --name-only`).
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

The other datasets:

| Dataset | Files | Hours | Frames | Masked frames | Speech prior (%) | Bootstrap units | First prepare (wall) |
|---|---|---|---|---|---|---|---|
| `ava` | 151 | 37.75 | 13,590,072 | 249 | 52.65 | 151 | 83 s (workstation) |
| `simsamu`, `simsamu-8k-native` | 61 | 3.24 | 1,167,118 | 0 | 80.64 | 61 | 8 s (workstation), 5 s for the native one (phobos) |
| `librivad-medium-8k`, `-tel` and their `-native` datasets | 20,844 | 64.47 | 23,211,036 | 0 | 74.88 | 386 | 184 s and 186 s; native 52 s and 57 s (phobos) |
| `openvad-medium-8k`, `-tel` and their `-native` datasets | 17,953 | 57.33 | 20,638,867 | 264,685 | 38.75 | 13,783 | 178 s and 165 s; native 86 s and 76 s (phobos) |

- **AVA-Speech** (`ava`): film audio, the labelled 900 s to 1800 s span of 151 of the 160 labelled videos, decoded to 16 kHz mono with ffmpeg. The labels are human segments in four classes; a frame is speech when the three speech classes (clean, with music, with noise) together cover more than half of it, whoever speaks. The alignment of the label times to the audio is unverified to within about 3 to 6 frames ([harness spec](../spec/benchmark-harness.md#other-benchmarks)).
- **Simsamu** (`simsamu`): 61 simulated French emergency calls, 8 kHz AAC, upsampled 2:1 with the OpenVAD interpolator, so it exists only in the 8 kHz condition. The labels are speaker turns of both roles: a pause inside a turn counts as speech. Only the caller's speech runs through the telephone network.
- **Conditions** ([harness spec](../spec/benchmark-harness.md#condition-datasets)): the 8 kHz condition is the base test set decimated and interpolated with the OpenVAD resampler; the telephone condition adds G.711 A-law between the two. The `-native` datasets hold the same signal at 8 kHz, for `alkove-8k`.

## Systems

Each row from `system.toml` of its adapter and the `meta.json` of its runs (the pin, version, runtime, weights hash and default threshold of a row are identical in all its runs).

| Row | Upstream | Pin | Version |
|---|---|---|---|
| webrtc-m0 to webrtc-m3 | wiseman/py-webrtcvad | 2.0.10 | 2.0.10 |
| Silero VAD 6.3 | snakers4/silero-vad | 6.3 | 6.3 |
| ten | TEN-framework/ten-vad | 1.0.6.10 | 1.0.6.10 |
| firered | FireRedTeam/FireRedVAD | fireredvad==0.0.2 without its kaldiio dependency (NTT evaluation-only licence; replaced by _kaldiio_shim.py), weights revision 7990aaccc6b7 | 0.0.2 |
| alkove, alkove-8k | alkove-ai/alkove-cue-1 | alkove==0.6.4 (PyPI), weights revision 0b404bbf29f3 | 0.6.4 |
| all-speech | none | none | 1 |
| rms-energy | none | none | 1 |
| pyannote | pyannote/segmentation-3.0 | pyannote.audio 4.2.0, weights revision e66f3d3b9eb0 | 4.2.0 |
| marblenet | nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0 | nemo_toolkit 2.3.0, weights revision 9d25eb877d9e | 2.3.0 |
| librivad-vit, librivad-vit-concat | zhenghuatan/LibriVAD | code commit 29234bb66e04, weights from LibriVAD/LibriVAD revision bc641946f7df | 29234bb66e04 |

| Row | Weights SHA-256 (first 12 hex) | Weights (bytes) | Code licence | Weights licence |
|---|---|---|---|---|
| webrtc-m0 to webrtc-m3 | none | none | MIT (py-webrtcvad); BSD-3-Clause (vendored WebRTC C code) | none |
| Silero VAD 6.3 | f6f4407b41e0 | 2,204,103 | MIT | MIT |
| ten | none | embedded in the binary | Apache-2.0 with Agora conditions: non-compete; Deploy only for your own Applications | as the code; the model is embedded in the binary |
| firered | ec88a8ae8ac5 | 2,283,513 (`model.pth.tar`; `cmvn.ark` adds 1,311) | Apache-2.0 | Apache-2.0 |
| alkove, alkove-8k | b5b7b3e23920 | 1,334,468 (`alkove-cue-1.alk`) | Apache-2.0 | Apache-2.0 |
| all-speech | none | none | MPL-2.0 | none |
| rms-energy | none | none | MPL-2.0 | none |
| pyannote | da85c29829d4 | 5,905,440 | MIT | MIT (gated: accept the conditions on Hugging Face and use a token) |
| marblenet | 84bda37e925a | 501,760 | Apache-2.0 | NVIDIA Open Model License |
| librivad-vit | a2f086ae049a | 21,492,764 | MIT | CC BY-NC-SA 4.0 (benchmarking only, never redistributed) |
| librivad-vit-concat | df0e3763dea8 | 21,492,764 | MIT | CC BY-NC-SA 4.0 (benchmarking only, never redistributed) |

`librivad-vit-concat` has a checkpoint of its own, so its row sets its own `weights_sha256` in `system.toml`.
Weights bytes are the size of the file whose SHA-256 is pinned in `system.toml`, in `$OPENVAD_DATA_DIR/models/<adapter>/` (hash re-checked on 2026-12-12; for `alkove` the hash and the size were checked on 2026-12-13, and the size of the `librivad-vit-concat` checkpoint was read on 2026-12-24).

| Row | Causal | Look-ahead (ms) | Default threshold |
|---|---|---|---|
| webrtc-m0 to webrtc-m3 | yes | 0 | 0.50 (binary output) |
| Silero VAD 6.3 | yes | 0 | 0.50 |
| ten | yes | 0 | 0.50 |
| firered | yes | 0 | 0.50 |
| alkove | yes | 30 | 0.70 |
| alkove-8k | yes | 31.5 | 0.70 |
| all-speech | yes | 0 | 0.50 |
| rms-energy | yes | 0 | 0.50 |
| pyannote | no (whole file) | n/a (not used) | 0.50 |
| marblenet | no (whole file) | n/a (not used) | 0.30 |
| librivad-vit, librivad-vit-concat | no (whole file) | n/a (not used) | 0.50 |

The TEN VAD conditions (Agora non-compete, deploy only for your own applications) apply to its row ([ADR 0003](../adr/0003-isolated-benchmark-adapters.md), [adapter README](../../../benchmarking/adapters/ten/README.md)).

Sources of the look-ahead, from each `system.toml` (all rows declare 0 ms except `alkove`, 30 ms, and `alkove-8k`, 31.5 ms):

- `webrtc-m0` to `webrtc-m3`: `is_speech` takes one 10, 20 or 30 ms frame; the C core uses the current frame and state built from earlier audio, including a hang-over after speech, and no later audio.
- `silero`: `OnnxWrapper.__call__` at the v6.3 tag; the model sees the 64 samples before the window and the 512 samples of the window, nothing after.
- `ten`: none documented upstream, so 0.
- `firered`: arXiv 2603.10420 section 4.3: the streaming VAD uses look-ahead order 0.
- `alkove`: 30 ms. The model card's table says "1 step (30 ms) late", `alkove-cue-1.json` has `lag_steps` 1 for the `vad` plan, and `Cue::step` of `alkove` 0.6.4 returns the frame of the step before. It is look-ahead and not only a delayed output: replacing the audio from sample `480 (n + 1)` on changed probability `n`, and replacing it from `480 (n + 2)` on did not (adapter README). `alkove-8k` adds the reach of the package's resampler, 12 samples at 8 kHz.
- `all-speech`, `rms-energy`: a score is computed from the samples up to its `end_sample` only.
- `pyannote`, `marblenet`, `librivad-vit`, `librivad-vit-concat`: non-causal, so the figure is not used. pyannote slides a 10 s window with a 1 s step and overlap-adds; marblenet's receptive field is symmetric (an output frame depends on audio from 1.45 s before to 1.45 s after its position); the ViT normalises the whole file.

Sources of the default threshold, from each `system.toml`:

- `firered` 0.5: `FireRedStreamVadConfig.speech_threshold` and the `fireredvad --task stream_vad` command; the paper evaluates at 0.5. The upstream streaming examples use 0.4.
- `silero` 0.5: `get_speech_timestamps(threshold=0.5)` and `VADIterator(threshold=0.5)`.
- `alkove` 0.7: the model card's "Suggested decision" (speech starts when `speech` reaches 0.7) and `SpeechParams.confidence` of `alkove` 0.6.4. Upstream ends speech once the probability has stayed under 0.4 for 600 ms; the harness scores the raw probability at 0.7 and applies none of that. The card tunes 0.7 behind Alkove's Focus model, not for the raw input of this run.
- `ten` 0.5: the upstream README default, `TenVad(hop_size=256, threshold=0.5)`.
- `marblenet` 0.3: onset and offset 0.3 in `frame_vad_infer_postprocess.yaml` at NeMo v2.3.0, the config the model card's command names, without its padding and minimum durations; the model card gives 0.5 only as an example.
- `pyannote` 0.5: onset and offset 0.5 for a powerset model in `VoiceActivityDetection.__init__` (4.2.0), no minimum durations; upstream's score is a hard-argmax vote share, the harness scores the soft 1 - P(non-speech) at the same 0.5.
- `librivad-vit` and `librivad-vit-concat` 0.5: none documented; upstream decides by argmax, which is a softmax probability above 0.5.
- `webrtc-m0` to `webrtc-m3` 0.5: none; the output is 0 or 1, so 0.5 thresholds it at no information loss.
- `all-speech`, `rms-energy` 0.5: none documented; 0.5 lies below the constant 1.0 of `all-speech` and equals -40 dBFS on the mapping of `rms-energy`.

Latency of the causal rows, from the results files (identical in every dataset a row ran on): the buffering delay is the largest `emit_sample - end_sample` over the pairs that the causal hold uses, the last pair of each full chunk, and the algorithmic latency is that delay plus the look-ahead ([harness spec](../spec/benchmark-harness.md#driver)). The driver's own values in `meta.json` cover every pair, so they are the same or larger. On the condition datasets and `simsamu` the results also carry the delay of the OpenVAD interpolator, 2.0625 ms (`resampler_delay_ms`), which is not part of these figures. `alkove-8k` has the delay of its own resampler in its look-ahead, so add 2.0625 ms to the latency of `alkove` when you compare the two.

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
| alkove-8k | 32 | 28.5 | 31.5 | 60 |
| alkove-8k | 20 | 18.5 | 31.5 | 50 |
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
| Silero VAD 6.3 | 32 | 0.9337 [0.9311, 0.9362] | **0.9761** [0.9745, 0.9775] | 13.57 [13.26, 13.87] | **0.0617** [0.0601, 0.0633] |
| Silero VAD 6.3 | 20 | 0.9322 [0.9295, 0.9347] | 0.9755 [0.9739, 0.9769] | 13.76 [13.44, 14.06] | 0.0623 [0.0608, 0.0639] |
| ten | 32 | 0.9098 [0.9071, 0.9125] | 0.9654 [0.9632, 0.9676] | 16.25 [15.96, 16.55] | 0.0766 [0.0754, 0.0777] |
| ten | 20 | 0.9102 [0.9075, 0.9129] | 0.9656 [0.9634, 0.9678] | 16.14 [15.85, 16.44] | 0.0764 [0.0753, 0.0775] |
| firered | 32 | 0.9168 [0.9140, 0.9197] | 0.9685 [0.9663, 0.9706] | 15.64 [15.32, 15.97] | 0.0705 [0.0690, 0.0720] |
| firered | 20 | 0.9198 [0.9170, 0.9226] | 0.9696 [0.9674, 0.9717] | 15.34 [15.02, 15.69] | 0.0698 [0.0683, 0.0714] |
| alkove | 32 | 0.9293 [0.9260, 0.9325] | 0.9704 [0.9676, 0.9727] | 13.74 [13.43, 14.08] | 0.0701 [0.0672, 0.0731] |
| alkove | 20 | **0.9352** [0.9321, 0.9382] | 0.9731 [0.9703, 0.9755] | **13.10** [12.79, 13.41] | 0.0658 [0.0630, 0.0688] |
| all-speech | 32 | 0.5053 [0.5048, 0.5059] | 0.7508 [0.7394, 0.7618] | 49.73 [49.70, 49.76] | 0.1000 [0.1000, 0.1000] |
| all-speech | 20 | 0.5018 [0.5016, 0.5020] | 0.7494 [0.7382, 0.7604] | 49.91 [49.90, 49.92] | 0.1000 [0.1000, 0.1000] |
| rms-energy | 32 | 0.7504 [0.7457, 0.7549] | 0.8753 [0.8685, 0.8818] | 31.09 [30.67, 31.51] | 0.1000 [0.1000, 0.1000] |
| rms-energy | 20 | 0.7491 [0.7444, 0.7536] | 0.8747 [0.8680, 0.8813] | 31.16 [30.75, 31.59] | 0.1000 [0.1000, 0.1000] |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |
| pyannote | whole file | 0.9590 [0.9564, 0.9617] | 0.9843 [0.9830, 0.9856] | 11.00 [10.62, 11.37] | 0.0528 [0.0504, 0.0555] |
| marblenet | whole file | 0.9280 [0.9250, 0.9308] | 0.9725 [0.9707, 0.9741] | 16.20 [15.82, 16.56] | 0.0679 [0.0662, 0.0695] |
| librivad-vit | whole file | 0.9834 [0.9824, 0.9843] | 0.9942 [0.9937, 0.9946] | 6.77 [6.58, 6.98] | 0.0346 [0.0336, 0.0356] |
| librivad-vit-concat | whole file | **0.9842** [0.9832, 0.9850] | **0.9945** [0.9941, 0.9949] | **6.67** [6.47, 6.87] | **0.0318** [0.0309, 0.0328] |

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
| alkove | 32 | 0.70 | 13.69 [13.24, 14.19] | 13.80 [13.17, 14.48] | 0.9041 [0.9008, 0.9070] | 74.88 | 18.32 |
| alkove | 20 | 0.70 | 13.36 [12.90, 13.87] | **12.79** [12.22, 13.42] | 0.9076 [0.9042, 0.9104] | 74.88 | 17.65 |
| all-speech | 32 | 0.50 | 0.00 [0.00, 0.00] | 98.93 [98.82, 99.04] | 0.8576 [0.8502, 0.8648] | 74.88 | 33.20 |
| all-speech | 20 | 0.50 | 0.00 [0.00, 0.00] | 99.64 [99.61, 99.68] | 0.8568 [0.8494, 0.8639] | 74.88 | 33.43 |
| rms-energy | 32 | 0.50 | 1.37 [1.22, 1.53] | 86.79 [85.80, 87.78] | 0.8661 [0.8597, 0.8726] | 74.88 | 30.48 |
| rms-energy | 20 | 0.50 | 1.34 [1.20, 1.49] | 87.36 [86.36, 88.39] | 0.8656 [0.8591, 0.8719] | 74.88 | 30.65 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | whole file | 0.50 | **0.91** [0.80, 1.02] | 44.46 [42.40, 46.54] | 0.9260 [0.9229, 0.9291] | 74.88 | 15.83 |
| marblenet | whole file | 0.30 | 2.36 [2.19, 2.53] | 40.40 [39.05, 41.95] | 0.9246 [0.9218, 0.9273] | 74.88 | 15.91 |
| librivad-vit | whole file | 0.50 | 3.06 [2.88, 3.25] | **12.57** [12.21, 12.96] | **0.9638** [0.9622, 0.9653] | 74.88 | **7.28** |
| librivad-vit-concat | whole file | 0.50 | 2.54 [2.37, 2.71] | 14.60 [14.20, 15.02] | 0.9632 [0.9615, 0.9649] | 74.88 | 7.44 |

Both tables: 20,844 files, 64.47 h, 23,211,036 frames (all scored), 386 bootstrap units (clean utterances), 9 noises, 6 SNRs, plain and concatenated; the speech prior is 74.88%.

### By noise type

The 32 ms chunk for the causal rows, whole file for the non-causal rows, point values. AP, the intervals and the 20 ms chunk stay in the results parquet on the share.

**AUC**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| Babble | 0.8011 | 0.7143 | 0.7511 | **0.8587** | 0.5053 | 0.7397 | 0.8195 | 0.7857 | 0.8916 | **0.9104** |
| City | **0.9537** | 0.9429 | 0.9430 | 0.9375 | 0.5053 | 0.7448 | 0.9742 | 0.9388 | **0.9886** | 0.9878 |
| Domestic | **0.9712** | 0.9655 | 0.9666 | 0.9553 | 0.5053 | 0.7547 | 0.9804 | 0.9703 | **0.9938** | 0.9935 |
| Nature | **0.9693** | 0.9563 | 0.9634 | 0.9560 | 0.5053 | 0.7608 | 0.9808 | 0.9695 | 0.9940 | **0.9943** |
| Office | **0.9445** | 0.9415 | 0.9373 | 0.9030 | 0.5053 | 0.7793 | 0.9536 | 0.9539 | **0.9938** | 0.9925 |
| Public | **0.9344** | 0.9031 | 0.9166 | 0.9150 | 0.5053 | 0.7395 | 0.9506 | 0.9123 | 0.9835 | **0.9837** |
| SSN | 0.9204 | 0.9306 | **0.9354** | 0.9274 | 0.5053 | 0.7188 | 0.9689 | 0.9478 | **0.9883** | 0.9854 |
| Street | **0.9617** | 0.9399 | 0.9494 | 0.9508 | 0.5053 | 0.7617 | 0.9778 | 0.9466 | 0.9908 | **0.9911** |
| Transport | **0.9719** | 0.9645 | 0.9654 | 0.9562 | 0.5053 | 0.7635 | 0.9796 | 0.9709 | **0.9953** | 0.9952 |

**EER (%)**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| Babble | 28.46 | 35.19 | 32.38 | **22.46** | 49.73 | 32.03 | 25.61 | 30.04 | 20.06 | **17.83** |
| City | **10.59** | 12.48 | 12.55 | 12.63 | 49.73 | 31.53 | 8.05 | 14.26 | **5.41** | 5.52 |
| Domestic | **7.80** | 9.23 | 8.84 | 9.57 | 49.73 | 30.77 | 6.96 | 10.27 | **3.61** | 3.80 |
| Nature | **7.70** | 10.20 | 9.11 | 9.50 | 49.73 | 30.38 | 6.92 | 10.58 | 3.62 | **3.55** |
| Office | **12.23** | 12.24 | 13.11 | 14.64 | 49.73 | 28.56 | 11.36 | 12.36 | **3.75** | 4.18 |
| Public | **13.72** | 17.48 | 15.76 | 15.96 | 49.73 | 32.11 | 12.03 | 16.91 | 6.84 | **6.66** |
| SSN | **13.67** | 14.44 | 14.20 | 14.51 | 49.73 | 33.39 | 9.05 | 13.76 | **5.45** | 6.39 |
| Street | **9.13** | 12.83 | 10.88 | 10.60 | 49.73 | 30.18 | 7.41 | 13.59 | 4.69 | **4.65** |
| Transport | **7.55** | 9.00 | 8.95 | 9.35 | 49.73 | 29.84 | 7.18 | 9.51 | **3.20** | 3.23 |

**minDCF**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| Babble | 0.0869 | 0.0969 | 0.0917 | **0.0820** | 0.1000 | 0.1000 | 0.0879 | 0.0881 | 0.0770 | **0.0706** |
| City | **0.0464** | 0.0497 | 0.0482 | 0.0635 | 0.1000 | 0.1000 | 0.0405 | 0.0607 | **0.0241** | 0.0263 |
| Domestic | **0.0378** | 0.0392 | 0.0420 | 0.0533 | 0.1000 | 0.1000 | 0.0360 | 0.0456 | **0.0189** | 0.0198 |
| Nature | **0.0386** | 0.0412 | 0.0397 | 0.0525 | 0.1000 | 0.1000 | 0.0350 | 0.0450 | **0.0165** | 0.0166 |
| Office | **0.0674** | 0.0683 | 0.0753 | 0.1000 | 0.1000 | 0.1000 | 0.0658 | 0.0556 | **0.0178** | 0.0215 |
| Public | **0.0508** | 0.0645 | 0.0593 | 0.0678 | 0.1000 | 0.1000 | 0.0477 | 0.0625 | 0.0288 | **0.0287** |
| SSN | 0.0499 | 0.0509 | **0.0491** | 0.0651 | 0.1000 | 0.1000 | 0.0459 | 0.0568 | **0.0219** | 0.0238 |
| Street | **0.0421** | 0.0516 | 0.0448 | 0.0569 | 0.1000 | 0.1000 | 0.0371 | 0.0533 | 0.0222 | **0.0211** |
| Transport | **0.0392** | 0.0428 | 0.0401 | 0.0557 | 0.1000 | 0.1000 | 0.0364 | 0.0403 | **0.0153** | 0.0163 |

**P_miss (%) at the default threshold**

| Stratum | webrtc-m0 | webrtc-m1 | webrtc-m2 | webrtc-m3 | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Babble | **0.22** | 0.33 | 0.88 | 1.51 | 1.57 | 0.52 | 0.30 | 11.97 | 0.00 | 1.02 | 0.24 | **0.03** | 1.56 | 1.04 |
| City | **0.45** | 0.67 | 1.17 | 2.28 | 11.26 | 11.23 | 6.76 | 15.00 | 0.00 | 1.14 | **0.79** | 5.99 | 4.42 | 3.37 |
| Domestic | **2.68** | 3.17 | 4.94 | 7.02 | 7.13 | 5.92 | 6.43 | 10.97 | 0.00 | 1.45 | **0.67** | 1.12 | 2.65 | 2.46 |
| Nature | **1.43** | 1.87 | 3.10 | 4.73 | 8.44 | 9.84 | 8.47 | 11.40 | 0.00 | 1.64 | **0.83** | 1.30 | 2.87 | 2.63 |
| Office | **1.89** | 2.40 | 3.80 | 5.65 | 5.60 | 5.48 | 5.42 | 9.40 | 0.00 | 2.11 | **0.55** | 0.76 | 2.57 | 2.23 |
| Public | **0.94** | 1.27 | 2.34 | 3.31 | 12.26 | 10.49 | 7.48 | 14.59 | 0.00 | 0.89 | **2.08** | 3.61 | 4.10 | 3.31 |
| SSN | **0.78** | 1.13 | 2.06 | 2.86 | 22.36 | 25.13 | 20.76 | 25.89 | 0.00 | 0.61 | **1.68** | 3.80 | 4.23 | 3.21 |
| Street | **1.10** | 1.47 | 2.52 | 3.81 | 8.42 | 7.93 | 6.42 | 13.54 | 0.00 | 1.47 | **0.69** | 3.91 | 3.11 | 2.71 |
| Transport | **1.54** | 1.88 | 2.82 | 4.55 | 6.03 | 4.85 | 5.14 | 10.44 | 0.00 | 1.97 | **0.65** | 0.72 | 2.07 | 1.91 |

### By SNR

Same rows and columns.

**AUC**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| -5 dB | 0.8290 | 0.8068 | 0.8141 | **0.8513** | 0.5053 | 0.5793 | 0.9055 | 0.8343 | 0.9366 | **0.9378** |
| 0 dB | 0.9035 | 0.8725 | 0.8772 | **0.9100** | 0.5053 | 0.6656 | 0.9463 | 0.8972 | 0.9697 | **0.9722** |
| 5 dB | **0.9374** | 0.9099 | 0.9153 | 0.9344 | 0.5053 | 0.7693 | 0.9633 | 0.9346 | 0.9850 | **0.9863** |
| 10 dB | **0.9590** | 0.9331 | 0.9386 | 0.9460 | 0.5053 | 0.8418 | 0.9700 | 0.9543 | 0.9917 | **0.9921** |
| 15 dB | **0.9685** | 0.9500 | 0.9539 | 0.9526 | 0.5053 | 0.8911 | 0.9755 | 0.9647 | 0.9946 | **0.9947** |
| 20 dB | **0.9726** | 0.9626 | 0.9645 | 0.9574 | 0.5053 | 0.9227 | 0.9807 | 0.9703 | **0.9960** | **0.9960** |

**EER (%)**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| -5 dB | **22.61** | 25.93 | 24.68 | 22.84 | 49.73 | 44.43 | 17.78 | 24.89 | **13.95** | 14.19 |
| 0 dB | 16.60 | 19.88 | 19.22 | **16.43** | 49.73 | 36.58 | 12.75 | 19.19 | 9.39 | **9.07** |
| 5 dB | 13.61 | 15.90 | 15.64 | **12.70** | 49.73 | 30.18 | 10.09 | 14.66 | 6.46 | **6.16** |
| 10 dB | **10.48** | 13.41 | 13.35 | 10.70 | 49.73 | 24.18 | 9.04 | 12.08 | 4.63 | **4.50** |
| 15 dB | **8.58** | 11.42 | 11.37 | 9.60 | 49.73 | 18.92 | 8.08 | 10.74 | 3.55 | **3.50** |
| 20 dB | **7.76** | 9.76 | 9.69 | 8.94 | 49.73 | 14.86 | 7.11 | 9.98 | 2.95 | **2.94** |

**minDCF**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| -5 dB | **0.0932** | 0.0968 | 0.0975 | 0.0944 | 0.1000 | 0.1000 | 0.0791 | 0.0948 | 0.0701 | **0.0661** |
| 0 dB | 0.0818 | 0.0920 | 0.0896 | **0.0816** | 0.1000 | 0.1000 | 0.0650 | 0.0875 | 0.0487 | **0.0436** |
| 5 dB | **0.0630** | 0.0820 | 0.0754 | 0.0691 | 0.1000 | 0.1000 | 0.0522 | 0.0755 | 0.0308 | **0.0270** |
| 10 dB | **0.0454** | 0.0692 | 0.0591 | 0.0617 | 0.1000 | 0.0700 | 0.0460 | 0.0597 | 0.0208 | **0.0189** |
| 15 dB | **0.0375** | 0.0557 | 0.0463 | 0.0576 | 0.1000 | 0.0537 | 0.0402 | 0.0472 | 0.0159 | **0.0149** |
| 20 dB | **0.0347** | 0.0430 | 0.0377 | 0.0544 | 0.1000 | 0.0439 | 0.0326 | 0.0400 | 0.0137 | **0.0129** |

**P_miss (%) at the default threshold**

| Stratum | webrtc-m0 | webrtc-m1 | webrtc-m2 | webrtc-m3 | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -5 dB | **0.57** | 0.81 | 1.50 | 2.24 | 22.14 | 20.14 | 14.73 | 28.54 | 0.00 | 0.06 | **2.19** | 8.84 | 5.25 | 3.67 |
| 0 dB | **0.62** | 0.83 | 1.44 | 2.31 | 9.69 | 10.69 | 8.22 | 15.37 | 0.00 | 0.06 | **0.66** | 1.98 | 3.92 | 3.11 |
| 5 dB | **0.79** | 1.04 | 1.78 | 2.85 | 6.84 | 7.57 | 6.14 | 10.76 | 0.00 | 0.14 | **0.60** | 0.85 | 3.05 | 2.67 |
| 10 dB | **1.15** | 1.54 | 2.65 | 4.05 | 5.93 | 6.23 | 5.47 | 9.48 | 0.00 | 0.52 | **0.64** | 0.78 | 2.48 | 2.27 |
| 15 dB | **1.80** | 2.37 | 3.99 | 5.84 | 5.55 | 5.20 | 5.16 | 9.07 | 0.00 | 1.91 | **0.67** | 0.83 | 2.02 | 1.91 |
| 20 dB | **2.41** | 2.86 | 4.40 | 6.51 | 5.24 | 4.43 | 5.06 | 8.92 | 0.00 | 5.50 | **0.70** | 0.87 | 1.67 | 1.60 |

### Plain and concatenated

Same rows and columns.

**AUC**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | **0.9211** | 0.8998 | 0.9137 | 0.9106 | 0.5121 | 0.7409 | 0.9427 | 0.9147 | **0.9820** | 0.9814 |
| concatenated | **0.9390** | 0.9139 | 0.9178 | 0.9354 | 0.5024 | 0.7488 | 0.9659 | 0.9339 | 0.9849 | **0.9863** |

**EER (%)**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | **14.80** | 16.84 | 15.63 | 15.47 | 49.39 | 31.69 | 12.42 | 17.15 | **6.86** | 7.04 |
| concatenated | **12.97** | 15.91 | 15.64 | 13.06 | 49.88 | 31.33 | 10.33 | 15.62 | 6.55 | **6.28** |

**minDCF**

| Stratum | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | **0.0636** | 0.0741 | 0.0685 | 0.0755 | 0.1000 | 0.1000 | 0.0611 | 0.0673 | 0.0339 | **0.0337** |
| concatenated | **0.0606** | 0.0774 | 0.0712 | 0.0668 | 0.1000 | 0.1000 | 0.0494 | 0.0677 | 0.0337 | **0.0298** |

**P_miss (%) at the default threshold**

| Stratum | webrtc-m0 | webrtc-m1 | webrtc-m2 | webrtc-m3 | Silero VAD 6.3 | ten | firered | alkove | all-speech | rms-energy | pyannote (non-causal) | marblenet (non-causal) | librivad-vit (non-causal) | librivad-vit-concat (non-causal) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | **1.21** | 1.56 | 2.57 | 3.86 | 9.31 | 9.06 | 7.48 | 13.10 | 0.00 | 1.23 | **0.94** | 2.39 | 3.45 | 2.85 |
| concatenated | **1.24** | 1.59 | 2.69 | 4.08 | 9.14 | 9.03 | 7.45 | 14.34 | 0.00 | 1.52 | **0.88** | 2.32 | 2.64 | 2.20 |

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
| alkove | 32 | 0.8684 [0.8633, 0.8727] | 0.7570 [0.7466, 0.7663] | 19.75 [19.26, 20.32] | 0.1000 [0.1000, 0.1000] |
| alkove | 20 | 0.8707 [0.8655, 0.8750] | 0.7596 [0.7491, 0.7689] | 19.54 [19.05, 20.11] | 0.1000 [0.1000, 0.1000] |
| all-speech | 32 | 0.5021 [0.5020, 0.5021] | 0.3885 [0.3794, 0.3980] | 49.90 [49.89, 49.90] | 0.1000 [0.1000, 0.1000] |
| all-speech | 20 | 0.5007 [0.5007, 0.5007] | 0.3878 [0.3787, 0.3973] | 49.97 [49.97, 49.97] | 0.1000 [0.1000, 0.1000] |
| rms-energy | 32 | 0.6797 [0.6741, 0.6849] | 0.5290 [0.5201, 0.5384] | 38.47 [38.05, 38.95] | 0.1000 [0.1000, 0.1000] |
| rms-energy | 20 | 0.6791 [0.6735, 0.6844] | 0.5284 [0.5195, 0.5379] | 38.55 [38.12, 39.03] | 0.1000 [0.1000, 0.1000] |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |
| pyannote | whole file | 0.9307 [0.9274, 0.9336] | 0.8725 [0.8614, 0.8829] | **14.09** [13.75, 14.44] | 0.0850 [0.0826, 0.0875] |
| marblenet | whole file | 0.9093 [0.9059, 0.9128] | 0.8537 [0.8434, 0.8648] | 16.37 [16.02, 16.70] | 0.0863 [0.0840, 0.0881] |
| librivad-vit | whole file | 0.9308 [0.9285, 0.9332] | 0.8920 [0.8859, 0.8984] | 15.23 [14.91, 15.51] | **0.0712** [0.0698, 0.0724] |
| librivad-vit-concat | whole file | **0.9350** [0.9331, 0.9370] | **0.8964** [0.8909, 0.9022] | 14.28 [14.01, 14.53] | 0.0715 [0.0703, 0.0726] |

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
| Silero VAD 6.3 | 32 | 0.50 | 13.04 [12.53, 13.53] | **17.91** [17.43, 18.40] | **0.8079** [0.8015, 0.8144] | 38.75 | **41.35** |
| Silero VAD 6.3 | 20 | 0.50 | 13.13 [12.62, 13.62] | 17.97 [17.49, 18.46] | 0.8071 [0.8007, 0.8136] | 38.75 | 41.53 |
| ten | 32 | 0.50 | 14.35 [13.73, 14.98] | 26.42 [25.85, 26.99] | 0.7533 [0.7454, 0.7608] | 38.75 | 56.11 |
| ten | 20 | 0.50 | 14.27 [13.65, 14.91] | 26.46 [25.89, 27.03] | 0.7535 [0.7457, 0.7611] | 38.75 | 56.09 |
| firered | 32 | 0.50 | 9.18 [8.87, 9.49] | 28.64 [28.11, 29.22] | 0.7694 [0.7625, 0.7764] | 38.75 | 54.44 |
| firered | 20 | 0.50 | 8.96 [8.65, 9.28] | 28.51 [27.99, 29.10] | 0.7711 [0.7642, 0.7781] | 38.75 | 54.03 |
| alkove | 32 | 0.70 | 19.70 [18.61, 20.95] | 19.79 [19.33, 20.25] | 0.7590 [0.7504, 0.7670] | 38.75 | 50.99 |
| alkove | 20 | 0.70 | 19.42 [18.32, 20.67] | 19.63 [19.17, 20.09] | 0.7616 [0.7530, 0.7696] | 38.75 | 50.45 |
| all-speech | 32 | 0.50 | 0.01 [0.01, 0.01] | 99.58 [99.57, 99.59] | 0.5596 [0.5501, 0.5693] | 38.75 | 157.41 |
| all-speech | 20 | 0.50 | 0.00 [0.00, 0.00] | 99.86 [99.86, 99.86] | 0.5589 [0.5494, 0.5687] | 38.75 | 157.84 |
| rms-energy | 32 | 0.50 | 16.25 [15.55, 16.96] | 55.80 [55.04, 56.63] | 0.6159 [0.6096, 0.6223] | 38.75 | 104.45 |
| rms-energy | 20 | 0.50 | 16.22 [15.53, 16.94] | 55.92 [55.16, 56.74] | 0.6156 [0.6094, 0.6221] | 38.75 | 104.61 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | whole file | 0.50 | 3.39 [3.15, 3.65] | 30.24 [29.68, 30.84] | 0.7906 [0.7838, 0.7971] | 38.75 | 51.19 |
| marblenet | whole file | 0.30 | 8.34 [7.87, 8.80] | **25.15** [24.60, 25.71] | **0.7922** [0.7853, 0.7994] | 38.75 | **48.09** |
| librivad-vit | whole file | 0.50 | 3.22 [3.05, 3.41] | 34.55 [34.08, 35.06] | 0.7699 [0.7630, 0.7772] | 38.75 | 57.84 |
| librivad-vit-concat | whole file | 0.50 | **1.85** [1.73, 1.99] | 40.87 [40.36, 41.41] | 0.7471 [0.7398, 0.7547] | 38.75 | 66.46 |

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
| alkove | 32 | **52.79** [51.35, 54.10] | 9.49 [8.43, 10.75] |
| alkove | 20 | 53.03 [51.61, 54.35] | 9.30 [8.25, 10.55] |
| all-speech | 32 | 99.99 [99.99, 100.00] | 0.00 [0.00, 0.00] |
| all-speech | 20 | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] |
| rms-energy | 32 | 59.46 [57.63, 61.07] | 13.53 [11.99, 15.18] |
| rms-energy | 20 | 59.86 [58.00, 61.45] | 13.43 [11.89, 15.07] |
| **Non-causal upper bounds (whole file)** |  |  |  |
| pyannote | whole file | 72.82 [71.59, 74.13] | 1.32 [0.89, 1.86] |
| marblenet | whole file | 73.82 [72.47, 75.13] | 1.98 [1.44, 2.69] |
| librivad-vit | whole file | **67.44** [66.26, 68.64] | 1.19 [0.98, 1.39] |
| librivad-vit-concat | whole file | 76.27 [75.19, 77.28] | **0.36** [0.27, 0.46] |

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
| alkove | 32 | 140 | 240 | 40 | 110 | 1.54 | 22.38 | 19,652 | 3,958 | 93,574 | 0.241 |
| alkove | 20 | 130 | 220 | 30 | 90 | 1.53 | 20.57 | 18,207 | 4,282 | 93,589 | 0.246 |
| all-speech | 32 | -150 | -50 | n/a | n/a | 0.00 | 100.00 | 89,424 | 0 | 95,040 | 0.000 |
| all-speech | 20 | -140 | -70 | n/a | n/a | 0.00 | 100.00 | 90,828 | 0 | 95,040 | 0.000 |
| rms-energy | 32 | -10 | 80 | 20 | 340 | 0.01 | 86.03 | 73,243 | 73 | 95,033 | 0.054 |
| rms-energy | 20 | 0 | 70 | 10 | 360 | 0.00 | 87.27 | 72,281 | 80 | 95,040 | 0.041 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |  |  |  |  |
| pyannote | whole file | -20 | 40 | 20 | 190 | 0.30 | 71.06 | 69,941 | 556 | 94,757 | 0.001 |
| marblenet | whole file | 0 | 60 | 0 | 140 | 0.83 | 73.65 | 67,185 | 1,626 | 94,271 | 0.006 |
| librivad-vit | whole file | 10 | 70 | 0 | 60 | 0.10 | 24.25 | 20,386 | 2,639 | 94,944 | 0.031 |
| librivad-vit-concat | whole file | 0 | 60 | 0 | 70 | 0.08 | 26.69 | 23,110 | 2,036 | 94,964 | 0.025 |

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
| alkove | 32 | 120 | 260 | 80 | 240 | 3.94 | 6.61 | 4,410 | 1,690 | 28,951 | 0.327 |
| alkove | 20 | 100 | 240 | 70 | 230 | 3.90 | 6.24 | 4,355 | 1,754 | 28,961 | 0.340 |
| all-speech | 32 | -120 | -10 | n/a | n/a | 0.00 | 100.00 | 29,154 | 0 | 30,129 | 0.000 |
| all-speech | 20 | -120 | -30 | n/a | n/a | 0.00 | 100.00 | 29,289 | 0 | 30,130 | 0.000 |
| rms-energy | 32 | 60 | 120 | 0 | 390 | 2.07 | 38.46 | 14,504 | 1,326 | 29,508 | 0.810 |
| rms-energy | 20 | 40 | 100 | -10 | 390 | 2.13 | 39.16 | 14,298 | 1,452 | 29,492 | 0.775 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |  |  |  |  |
| pyannote | whole file | -30 | 40 | 80 | 1030 | 2.17 | 41.29 | 15,227 | 531 | 29,482 | 0.012 |
| marblenet | whole file | -20 | 130 | 40 | 970 | 5.43 | 43.03 | 16,735 | 1,816 | 28,512 | 0.016 |
| librivad-vit | whole file | -30 | 20 | 70 | 530 | 0.15 | 13.27 | 7,830 | 695 | 30,085 | 0.080 |
| librivad-vit-concat | whole file | -30 | 10 | 90 | 730 | 0.11 | 17.23 | 9,637 | 386 | 30,097 | 0.052 |

## Other datasets and conditions

The 32 ms chunk for the causal rows, whole file for the non-causal rows; intervals and bold as in the pooled tables. In the four condition tables the `alkove-8k` row is not from the dataset of the table: its numbers come from the `-native` dataset of the same condition (for example `librivad-medium-8k-native`), which holds the same files and labels at 8 kHz; in both `simsamu` tables they come from `simsamu-8k-native`. It did not run on `ava`. The other metrics of each dataset are in its results files.

### `ava`

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **5.31** [4.79, 5.92] | 75.03 [72.74, 77.38] | 0.7224 [0.7019, 0.7437] | 72.79 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 6.64 [6.04, 7.38] | 70.41 [67.95, 72.76] | 0.7274 [0.7072, 0.7480] | 69.97 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 10.46 [9.51, 11.55] | 61.88 [58.96, 64.74] | 0.7303 [0.7108, 0.7495] | 66.12 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 20.14 [18.62, 21.81] | 44.48 [41.28, 47.50] | 0.7264 [0.7070, 0.7439] | 60.15 |
| Silero VAD 6.3 | **0.9209** [0.9140, 0.9277] | **15.35** [14.60, 16.14] | **0.0520** [0.0499, 0.0540] | 26.97 [25.36, 28.66] | 4.11 [3.68, 4.58] | 0.8265 [0.8154, 0.8371] | 30.67 |
| ten | 0.8991 [0.8930, 0.9053] | 17.67 [16.93, 18.39] | 0.0638 [0.0611, 0.0662] | 19.24 [18.17, 20.41] | 15.33 [13.97, 16.79] | 0.8302 [0.8198, 0.8393] | 33.03 |
| firered | 0.9199 [0.9152, 0.9247] | 15.37 [14.77, 15.92] | 0.0575 [0.0551, 0.0598] | 19.64 [18.74, 20.59] | 10.19 [9.09, 11.34] | **0.8480** [0.8396, 0.8553] | **28.81** |
| alkove | 0.8854 [0.8752, 0.8959] | 19.25 [18.15, 20.28] | 0.0630 [0.0606, 0.0655] | 35.10 [33.12, 37.34] | **4.01** [3.58, 4.47] | 0.7703 [0.7538, 0.7848] | 38.71 |
| all-speech | 0.5000 [0.5000, 0.5000] | 50.00 [50.00, 50.00] | 0.1000 [0.1000, 0.1000] | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 0.6898 [0.6660, 0.7135] | 89.95 |
| rms-energy | 0.6717 [0.6502, 0.6912] | 37.49 [35.98, 39.10] | 0.1000 [0.1000, 0.1000] | 17.91 [15.52, 20.91] | 59.59 [55.31, 63.73] | 0.6966 [0.6736, 0.7174] | 71.50 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | **0.9553** [0.9516, 0.9590] | **11.33** [10.74, 11.92] | **0.0400** [0.0382, 0.0418] | 16.50 [15.55, 17.62] | 5.87 [5.18, 6.64] | **0.8846** [0.8771, 0.8914] | **21.79** |
| marblenet | 0.9378 [0.9294, 0.9458] | 13.37 [12.38, 14.40] | 0.0448 [0.0418, 0.0476] | 20.74 [18.86, 22.78] | **5.41** [4.77, 6.12] | 0.8609 [0.8482, 0.8729] | 25.61 |
| librivad-vit | 0.8818 [0.8738, 0.8902] | 20.66 [19.69, 21.56] | 0.0633 [0.0605, 0.0658] | 17.79 [16.92, 18.68] | 25.32 [23.39, 27.29] | 0.8021 [0.7873, 0.8161] | 40.56 |
| librivad-vit-concat | 0.8801 [0.8719, 0.8886] | 20.81 [19.83, 21.73] | 0.0629 [0.0602, 0.0655] | **15.55** [14.84, 16.30] | 30.50 [28.40, 32.67] | 0.7971 [0.7808, 0.8123] | 42.99 |

### `simsamu`

Without a collar.

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **4.89** [4.10, 5.63] | 38.01 [34.17, 42.85] | **0.9314** [0.9253, 0.9377] | 14.02 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 5.46 [4.55, 6.34] | 35.53 [31.73, 40.33] | 0.9311 [0.9250, 0.9373] | **13.99** |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 8.26 [6.81, 9.65] | 26.07 [22.45, 30.58] | 0.9267 [0.9191, 0.9341] | 14.52 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 31.97 [26.86, 37.09] | 6.02 [4.23, 8.19] | 0.8028 [0.7666, 0.8373] | 33.41 |
| Silero VAD 6.3 | **0.9500** [0.9449, 0.9548] | **10.71** [10.01, 11.42] | **0.0390** [0.0357, 0.0420] | 15.29 [13.67, 17.05] | 4.90 [4.19, 5.67] | 0.9114 [0.9011, 0.9207] | 16.47 |
| ten | 0.9356 [0.9280, 0.9438] | 12.45 [11.32, 13.46] | 0.0484 [0.0422, 0.0534] | 19.95 [17.52, 22.68] | 5.12 [3.90, 6.42] | 0.8832 [0.8661, 0.8978] | 21.18 |
| firered | 0.9456 [0.9407, 0.9505] | 11.52 [10.79, 12.24] | 0.0466 [0.0428, 0.0496] | 18.95 [16.90, 21.06] | 4.74 [4.03, 5.55] | 0.8897 [0.8767, 0.9025] | 20.09 |
| alkove | 0.9162 [0.9043, 0.9272] | 15.54 [14.09, 17.11] | 0.0572 [0.0527, 0.0612] | 49.41 [44.66, 54.05] | **0.97** [0.78, 1.20] | 0.6709 [0.6288, 0.7113] | 49.64 |
| alkove-8k | 0.9030 [0.8827, 0.9210] | 16.26 [14.31, 18.36] | 0.0548 [0.0501, 0.0593] | 33.13 [28.59, 37.76] | 2.69 [2.17, 3.24] | 0.7984 [0.7645, 0.8302] | 33.78 |
| all-speech | 0.5004 [0.5003, 0.5005] | 49.98 [49.98, 49.98] | 0.1000 [0.1000, 0.1000] | 0.00 [0.00, 0.00] | 99.92 [99.91, 99.93] | 0.8929 [0.8812, 0.9048] | 23.98 |
| rms-energy | 0.8750 [0.8590, 0.8904] | 17.30 [14.75, 19.66] | 0.0750 [0.0660, 0.0821] | 68.57 [61.93, 74.82] | 1.02 [0.44, 1.81] | 0.4774 [0.4017, 0.5503] | 68.82 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | **0.9698** [0.9658, 0.9739] | **8.60** [7.92, 9.25] | **0.0331** [0.0298, 0.0359] | 8.38 [7.39, 9.54] | **8.95** [7.45, 10.39] | **0.9456** [0.9397, 0.9509] | **10.53** |
| marblenet | 0.9530 [0.9467, 0.9594] | 11.52 [10.48, 12.48] | 0.0499 [0.0453, 0.0537] | **4.54** [3.62, 5.43] | 28.30 [25.26, 31.75] | 0.9440 [0.9382, 0.9498] | 11.33 |
| librivad-vit | 0.9148 [0.9056, 0.9236] | 16.05 [15.08, 17.01] | 0.0806 [0.0753, 0.0857] | 17.15 [15.86, 18.39] | 15.00 [13.31, 17.00] | 0.8887 [0.8811, 0.8956] | 20.75 |
| librivad-vit-concat | 0.9218 [0.9135, 0.9297] | 15.34 [14.36, 16.36] | 0.0742 [0.0698, 0.0786] | 11.28 [10.39, 12.14] | 19.90 [17.90, 22.11] | 0.9170 [0.9118, 0.9218] | 16.06 |

**With a collar of 0.25 s**

The collar leaves out the frames within 0.25 s of a turn boundary, 249,164 of the 1,167,118, which leaves 917,954 scored frames and a speech prior of 85.96%.

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **2.90** [2.29, 3.49] | 29.44 [25.06, 35.26] | **0.9618** [0.9566, 0.9668] | **7.71** |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 3.36 [2.66, 4.05] | 27.33 [22.97, 33.12] | 0.9611 [0.9560, 0.9662] | 7.82 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 5.75 [4.53, 6.99] | 21.13 [17.17, 26.38] | 0.9534 [0.9465, 0.9603] | 9.21 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 28.07 [22.90, 33.27] | 5.61 [3.58, 8.12] | 0.8323 [0.7972, 0.8656] | 28.99 |
| Silero VAD 6.3 | 0.9743 [0.9696, 0.9785] | 7.19 [6.43, 7.93] | **0.0234** [0.0204, 0.0259] | 11.42 [9.90, 12.98] | 2.48 [1.85, 3.21] | 0.9374 [0.9284, 0.9458] | 11.82 |
| ten | 0.9637 [0.9564, 0.9718] | 8.49 [7.24, 9.65] | 0.0381 [0.0294, 0.0453] | 15.78 [13.40, 18.48] | 3.14 [1.76, 4.66] | 0.9118 [0.8959, 0.9259] | 16.29 |
| firered | **0.9776** [0.9728, 0.9821] | **6.58** [5.62, 7.53] | 0.0268 [0.0206, 0.0315] | 14.30 [12.28, 16.33] | 1.61 [0.79, 2.59] | 0.9217 [0.9096, 0.9336] | 14.57 |
| alkove | 0.9487 [0.9375, 0.9593] | 11.95 [10.42, 13.51] | 0.0415 [0.0362, 0.0461] | 45.28 [40.29, 50.26] | **0.24** [0.10, 0.43] | 0.7072 [0.6641, 0.7477] | 45.32 |
| alkove-8k | 0.9409 [0.9218, 0.9585] | 11.75 [9.81, 13.88] | 0.0355 [0.0306, 0.0403] | 28.61 [23.85, 33.36] | 0.76 [0.49, 1.05] | 0.8325 [0.7991, 0.8639] | 28.73 |
| all-speech | 0.5007 [0.5006, 0.5008] | 49.97 [49.96, 49.97] | 0.1000 [0.1000, 0.1000] | 0.00 [0.00, 0.00] | 99.87 [99.84, 99.89] | 0.9246 [0.9134, 0.9357] | 16.31 |
| rms-energy | 0.8924 [0.8761, 0.9084] | 14.49 [12.20, 17.11] | 0.0757 [0.0637, 0.0844] | 65.99 [58.90, 72.75] | 1.27 [0.53, 2.31] | 0.5068 [0.4274, 0.5815] | 66.20 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | **0.9885** [0.9857, 0.9912] | **4.67** [3.99, 5.34] | **0.0178** [0.0138, 0.0214] | 5.49 [4.65, 6.47] | **3.62** [2.36, 4.89] | 0.9688 [0.9637, 0.9735] | 6.08 |
| marblenet | 0.9789 [0.9734, 0.9846] | 7.41 [6.08, 8.60] | 0.0317 [0.0247, 0.0369] | **2.97** [2.15, 3.77] | 17.88 [13.96, 22.60] | **0.9705** [0.9655, 0.9757] | **5.90** |
| librivad-vit | 0.9375 [0.9261, 0.9480] | 13.10 [11.76, 14.44] | 0.0785 [0.0712, 0.0857] | 15.33 [14.06, 16.65] | 11.47 [9.46, 13.91] | 0.9078 [0.9003, 0.9149] | 17.20 |
| librivad-vit-concat | 0.9459 [0.9355, 0.9552] | 12.08 [10.82, 13.48] | 0.0690 [0.0618, 0.0759] | 9.48 [8.64, 10.33] | 14.50 [12.17, 17.40] | 0.9386 [0.9338, 0.9429] | 11.85 |

### `librivad-medium-8k`

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **1.24** [1.16, 1.32] | 74.20 [73.10, 75.24] | 0.8831 [0.8776, 0.8886] | 26.14 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 1.60 [1.50, 1.70] | 69.93 [68.80, 71.02] | 0.8870 [0.8818, 0.8922] | 25.07 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 2.71 [2.55, 2.86] | 63.56 [62.48, 64.69] | 0.8901 [0.8851, 0.8949] | 24.03 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 4.02 [3.82, 4.22] | 59.57 [58.47, 60.68] | 0.8888 [0.8842, 0.8936] | 24.01 |
| Silero VAD 6.3 | **0.9191** [0.9161, 0.9223] | **14.28** [13.94, 14.61] | **0.0578** [0.0557, 0.0600] | 15.10 [14.62, 15.58] | 13.34 [12.80, 13.92] | **0.8966** [0.8935, 0.8997] | **19.58** |
| ten | 0.8494 [0.8450, 0.8539] | 20.90 [20.44, 21.38] | 0.0907 [0.0896, 0.0919] | 28.80 [27.70, 29.92] | 13.76 [13.26, 14.26] | 0.8100 [0.8021, 0.8172] | 33.41 |
| firered | 0.8924 [0.8890, 0.8955] | 18.24 [17.89, 18.60] | 0.0772 [0.0761, 0.0783] | 11.59 [11.15, 12.03] | 26.49 [25.58, 27.36] | 0.8962 [0.8928, 0.8995] | 20.48 |
| alkove | 0.8852 [0.8784, 0.8918] | 20.08 [19.28, 20.96] | 0.0870 [0.0850, 0.0888] | 43.78 [41.77, 45.68] | **6.67** [6.19, 7.20] | 0.7096 [0.6946, 0.7256] | 46.02 |
| alkove-8k | 0.9133 [0.9098, 0.9166] | 15.86 [15.53, 16.21] | 0.0760 [0.0736, 0.0787] | 15.57 [15.00, 16.15] | 16.22 [15.56, 16.90] | 0.8894 [0.8854, 0.8929] | 21.01 |
| all-speech | 0.5053 [0.5048, 0.5059] | 49.73 [49.70, 49.76] | 0.1000 [0.1000, 0.1000] | 0.00 [0.00, 0.00] | 98.93 [98.82, 99.04] | 0.8576 [0.8502, 0.8648] | 33.20 |
| rms-energy | 0.7393 [0.7345, 0.7439] | 31.96 [31.55, 32.38] | 0.1000 [0.1000, 0.1000] | 1.75 [1.56, 1.95] | 86.45 [85.46, 87.45] | 0.8646 [0.8581, 0.8712] | 30.76 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | 0.9476 [0.9445, 0.9506] | 11.82 [11.43, 12.21] | 0.0594 [0.0572, 0.0618] | **2.35** [2.15, 2.57] | 41.53 [39.94, 43.25] | 0.9230 [0.9192, 0.9269] | 16.29 |
| marblenet | 0.8658 [0.8607, 0.8707] | 21.39 [20.88, 21.93] | 0.0704 [0.0690, 0.0717] | 12.83 [12.30, 13.35] | 33.44 [32.03, 34.85] | 0.8788 [0.8752, 0.8823] | 24.05 |
| librivad-vit | 0.9764 [0.9749, 0.9778] | **8.27** [8.02, 8.54] | 0.0397 [0.0385, 0.0408] | 3.42 [3.21, 3.65] | **16.67** [16.18, 17.21] | **0.9554** [0.9533, 0.9574] | **9.02** |
| librivad-vit-concat | **0.9766** [0.9751, 0.9779] | 8.28 [8.01, 8.55] | **0.0379** [0.0368, 0.0391] | 2.48 [2.31, 2.67] | 21.05 [20.47, 21.73] | 0.9533 [0.9509, 0.9556] | 9.55 |

### `librivad-medium-tel`

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **1.28** [1.19, 1.36] | 73.86 [72.75, 74.90] | 0.8834 [0.8779, 0.8889] | 26.06 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 1.65 [1.54, 1.75] | 69.59 [68.46, 70.67] | 0.8873 [0.8821, 0.8924] | 24.99 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 2.78 [2.62, 2.93] | 63.26 [62.18, 64.40] | 0.8901 [0.8852, 0.8950] | 24.00 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 4.07 [3.87, 4.28] | 59.48 [58.39, 60.59] | 0.8887 [0.8841, 0.8934] | 24.03 |
| Silero VAD 6.3 | **0.9190** [0.9159, 0.9221] | **14.28** [13.95, 14.62] | **0.0579** [0.0558, 0.0600] | 15.23 [14.74, 15.71] | 13.21 [12.67, 13.79] | **0.8961** [0.8929, 0.8991] | **19.66** |
| ten | 0.8510 [0.8466, 0.8555] | 20.70 [20.24, 21.17] | 0.0910 [0.0899, 0.0921] | 28.60 [27.53, 29.70] | 13.65 [13.15, 14.13] | 0.8114 [0.8037, 0.8187] | 33.18 |
| firered | 0.8889 [0.8855, 0.8921] | 18.61 [18.25, 18.97] | 0.0779 [0.0769, 0.0790] | 11.60 [11.16, 12.05] | 27.57 [26.64, 28.50] | 0.8945 [0.8910, 0.8979] | 20.85 |
| alkove | 0.8898 [0.8832, 0.8962] | 19.42 [18.67, 20.25] | 0.0863 [0.0842, 0.0881] | 41.71 [39.80, 43.56] | **6.88** [6.40, 7.42] | 0.7259 [0.7114, 0.7410] | 44.02 |
| alkove-8k | 0.9135 [0.9100, 0.9167] | 15.84 [15.51, 16.18] | 0.0755 [0.0731, 0.0783] | 15.46 [14.90, 16.04] | 16.30 [15.64, 16.98] | 0.8898 [0.8859, 0.8934] | 20.93 |
| all-speech | 0.5053 [0.5048, 0.5059] | 49.73 [49.70, 49.76] | 0.1000 [0.1000, 0.1000] | 0.00 [0.00, 0.00] | 98.93 [98.82, 99.04] | 0.8576 [0.8502, 0.8648] | 33.20 |
| rms-energy | 0.7392 [0.7345, 0.7439] | 31.97 [31.55, 32.38] | 0.1000 [0.1000, 0.1000] | 1.75 [1.56, 1.95] | 86.46 [85.47, 87.46] | 0.8646 [0.8581, 0.8711] | 30.76 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | 0.9476 [0.9444, 0.9506] | 11.83 [11.44, 12.21] | 0.0594 [0.0572, 0.0618] | **2.36** [2.16, 2.58] | 41.49 [39.88, 43.19] | 0.9230 [0.9192, 0.9269] | 16.28 |
| marblenet | 0.8651 [0.8599, 0.8701] | 21.43 [20.91, 21.97] | 0.0708 [0.0694, 0.0722] | 12.90 [12.37, 13.43] | 33.41 [32.01, 34.83] | 0.8784 [0.8748, 0.8820] | 24.11 |
| librivad-vit | 0.9763 [0.9748, 0.9777] | **8.29** [8.03, 8.56] | 0.0397 [0.0386, 0.0409] | 3.41 [3.20, 3.63] | **16.80** [16.30, 17.36] | **0.9553** [0.9531, 0.9573] | **9.04** |
| librivad-vit-concat | **0.9765** [0.9750, 0.9779] | **8.29** [8.02, 8.56] | **0.0379** [0.0367, 0.0391] | 2.47 [2.30, 2.66] | 21.19 [20.59, 21.86] | 0.9532 [0.9507, 0.9554] | 9.58 |

### `openvad-medium-8k`

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **1.66** [1.54, 1.79] | 69.68 [69.05, 70.33] | 0.6376 [0.6285, 0.6466] | 111.79 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 2.06 [1.93, 2.20] | 67.53 [66.90, 68.19] | 0.6429 [0.6339, 0.6519] | 108.81 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 4.03 [3.85, 4.23] | 62.15 [61.49, 62.84] | 0.6524 [0.6434, 0.6614] | 102.27 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 8.21 [7.88, 8.55] | 54.52 [53.82, 55.27] | 0.6604 [0.6519, 0.6694] | 94.39 |
| Silero VAD 6.3 | **0.8974** [0.8937, 0.9010] | **16.26** [15.94, 16.58] | **0.0858** [0.0839, 0.0876] | 18.18 [17.47, 18.88] | 14.79 [14.36, 15.24] | **0.7975** [0.7907, 0.8045] | **41.56** |
| ten | 0.8549 [0.8502, 0.8596] | 20.21 [19.82, 20.62] | 0.0946 [0.0934, 0.0957] | 24.44 [23.51, 25.35] | 16.77 [16.31, 17.23] | 0.7479 [0.7391, 0.7566] | 50.94 |
| firered | 0.8758 [0.8729, 0.8788] | 20.10 [19.82, 20.41] | 0.0931 [0.0921, 0.0940] | 9.95 [9.67, 10.25] | 31.88 [31.34, 32.49] | 0.7491 [0.7421, 0.7563] | 60.33 |
| alkove | 0.8266 [0.8221, 0.8306] | 24.80 [24.39, 25.23] | 0.1000 [0.0999, 0.1000] | 42.40 [41.36, 43.41] | **13.86** [13.56, 14.20] | 0.6417 [0.6329, 0.6515] | 64.32 |
| alkove-8k | 0.8780 [0.8746, 0.8811] | 18.70 [18.38, 19.04] | 0.1000 [0.1000, 0.1000] | 15.69 [15.18, 16.18] | 22.01 [21.57, 22.45] | 0.7696 [0.7627, 0.7768] | 50.48 |
| all-speech | 0.5021 [0.5020, 0.5021] | 49.90 [49.89, 49.90] | 0.1000 [0.1000, 0.1000] | 0.01 [0.01, 0.01] | 99.58 [99.57, 99.59] | 0.5596 [0.5501, 0.5693] | 157.41 |
| rms-energy | 0.6778 [0.6723, 0.6830] | 38.67 [38.24, 39.14] | 0.1000 [0.1000, 0.1000] | 17.30 [16.56, 18.07] | 55.38 [54.62, 56.19] | 0.6121 [0.6061, 0.6184] | 104.82 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | **0.9181** [0.9145, 0.9214] | **15.52** [15.17, 15.88] | 0.0880 [0.0857, 0.0903] | 3.33 [3.10, 3.56] | 35.01 [34.44, 35.62] | 0.7672 [0.7598, 0.7746] | 58.68 |
| marblenet | 0.8924 [0.8882, 0.8965] | 18.08 [17.68, 18.46] | 0.0825 [0.0804, 0.0844] | 12.82 [12.15, 13.50] | **24.42** [23.90, 24.98] | **0.7722** [0.7645, 0.7800] | **51.42** |
| librivad-vit | 0.9029 [0.8997, 0.9060] | 18.90 [18.55, 19.25] | **0.0784** [0.0770, 0.0798] | 3.26 [3.12, 3.42] | 43.49 [42.99, 44.03] | 0.7288 [0.7209, 0.7367] | 72.01 |
| librivad-vit-concat | 0.9091 [0.9063, 0.9119] | 17.68 [17.35, 17.99] | 0.0788 [0.0774, 0.0800] | **1.58** [1.46, 1.70] | 53.14 [52.61, 53.70] | 0.6970 [0.6887, 0.7056] | 85.56 |

### `openvad-medium-tel`

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **1.86** [1.72, 1.99] | 68.53 [67.91, 69.19] | 0.6405 [0.6317, 0.6496] | 110.17 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 2.28 [2.14, 2.43] | 66.31 [65.68, 66.98] | 0.6460 [0.6371, 0.6551] | 107.10 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 4.43 [4.23, 4.65] | 61.12 [60.43, 61.81] | 0.6542 [0.6454, 0.6632] | 101.03 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 8.42 [8.09, 8.76] | 54.29 [53.59, 55.03] | 0.6603 [0.6519, 0.6692] | 94.23 |
| Silero VAD 6.3 | **0.8986** [0.8949, 0.9023] | **16.17** [15.85, 16.52] | **0.0844** [0.0826, 0.0862] | 18.80 [18.07, 19.52] | **14.17** [13.75, 14.61] | **0.7977** [0.7908, 0.8048] | **41.20** |
| ten | 0.8561 [0.8514, 0.8607] | 20.10 [19.71, 20.50] | 0.0949 [0.0937, 0.0960] | 24.51 [23.61, 25.38] | 16.55 [16.08, 17.01] | 0.7488 [0.7402, 0.7576] | 50.66 |
| firered | 0.8724 [0.8695, 0.8753] | 20.29 [20.01, 20.59] | 0.0938 [0.0928, 0.0947] | 9.64 [9.36, 9.93] | 33.21 [32.66, 33.82] | 0.7442 [0.7372, 0.7514] | 62.13 |
| alkove | 0.8291 [0.8248, 0.8329] | 24.58 [24.17, 25.01] | 0.1000 [0.0999, 0.1000] | 39.35 [38.33, 40.31] | 14.73 [14.41, 15.07] | 0.6595 [0.6507, 0.6691] | 62.62 |
| alkove-8k | 0.8770 [0.8736, 0.8801] | 18.73 [18.41, 19.08] | 0.1000 [0.1000, 0.1000] | 15.49 [15.00, 16.00] | 22.31 [21.87, 22.76] | 0.7690 [0.7621, 0.7763] | 50.76 |
| all-speech | 0.5021 [0.5020, 0.5021] | 49.90 [49.89, 49.90] | 0.1000 [0.1000, 0.1000] | 0.01 [0.01, 0.01] | 99.58 [99.57, 99.59] | 0.5596 [0.5501, 0.5693] | 157.41 |
| rms-energy | 0.6778 [0.6723, 0.6830] | 38.67 [38.24, 39.14] | 0.1000 [0.1000, 0.1000] | 17.29 [16.55, 18.06] | 55.38 [54.63, 56.20] | 0.6121 [0.6061, 0.6184] | 104.83 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | **0.9183** [0.9148, 0.9216] | **15.49** [15.14, 15.85] | 0.0879 [0.0855, 0.0902] | 3.24 [3.02, 3.45] | 35.17 [34.61, 35.77] | 0.7669 [0.7595, 0.7743] | 58.82 |
| marblenet | 0.8926 [0.8884, 0.8967] | 18.11 [17.71, 18.49] | 0.0824 [0.0802, 0.0843] | 13.12 [12.44, 13.79] | **24.04** [23.53, 24.60] | **0.7727** [0.7649, 0.7804] | **51.12** |
| librivad-vit | 0.9017 [0.8985, 0.9048] | 19.09 [18.75, 19.43] | **0.0782** [0.0767, 0.0795] | 3.31 [3.16, 3.47] | 43.79 [43.28, 44.34] | 0.7273 [0.7194, 0.7353] | 72.52 |
| librivad-vit-concat | 0.9079 [0.9052, 0.9108] | 17.88 [17.54, 18.19] | 0.0784 [0.0771, 0.0796] | **1.59** [1.48, 1.71] | 53.55 [53.02, 54.11] | 0.6953 [0.6870, 0.7039] | 86.24 |

## From 16 kHz to the telephone

AUC and F1 at the 32 ms chunk (whole file for the non-causal rows), point values; F1 at the default threshold of each row. `alkove-8k` has no 16 kHz run; its other values come from the `-native` datasets.

| System | LibriVAD AUC 16 kHz | LibriVAD AUC 8 kHz | LibriVAD AUC telephone | LibriVAD F1 16 kHz | LibriVAD F1 8 kHz | LibriVAD F1 telephone | OpenVAD AUC 16 kHz | OpenVAD AUC 8 kHz | OpenVAD AUC telephone | OpenVAD F1 16 kHz | OpenVAD F1 8 kHz | OpenVAD F1 telephone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | 0.8831 | 0.8831 | 0.8834 | n/a (binary) | n/a (binary) | n/a (binary) | 0.6375 | 0.6376 | 0.6405 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 0.8870 | 0.8870 | 0.8873 | n/a (binary) | n/a (binary) | n/a (binary) | 0.6427 | 0.6429 | 0.6460 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 0.8904 | 0.8901 | 0.8901 | n/a (binary) | n/a (binary) | n/a (binary) | 0.6523 | 0.6524 | 0.6542 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 0.8890 | 0.8888 | 0.8887 | n/a (binary) | n/a (binary) | n/a (binary) | 0.6605 | 0.6604 | 0.6603 |
| Silero VAD 6.3 | **0.9337** | **0.9191** | **0.9190** | **0.9208** | **0.8966** | **0.8961** | **0.9072** | **0.8974** | **0.8986** | **0.8079** | **0.7975** | **0.7977** |
| ten | 0.9098 | 0.8494 | 0.8510 | 0.9097 | 0.8100 | 0.8114 | 0.8666 | 0.8549 | 0.8561 | 0.7533 | 0.7479 | 0.7488 |
| firered | 0.9168 | 0.8924 | 0.8889 | 0.9161 | 0.8962 | 0.8945 | 0.8932 | 0.8758 | 0.8724 | 0.7694 | 0.7491 | 0.7442 |
| alkove | 0.9293 | 0.8852 | 0.8898 | 0.9041 | 0.7096 | 0.7259 | 0.8684 | 0.8266 | 0.8291 | 0.7590 | 0.6417 | 0.6595 |
| alkove-8k | n/a | 0.9133 | 0.9135 | n/a | 0.8894 | 0.8898 | n/a | 0.8780 | 0.8770 | n/a | 0.7696 | 0.7690 |
| all-speech | 0.5053 | 0.5053 | 0.5053 | 0.8576 | 0.8576 | 0.8576 | 0.5021 | 0.5021 | 0.5021 | 0.5596 | 0.5596 | 0.5596 |
| rms-energy | 0.7504 | 0.7393 | 0.7392 | 0.8661 | 0.8646 | 0.8646 | 0.6797 | 0.6778 | 0.6778 | 0.6159 | 0.6121 | 0.6121 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |  |  |  |  |  |
| pyannote | 0.9590 | 0.9476 | 0.9476 | 0.9260 | 0.9230 | 0.9230 | 0.9307 | **0.9181** | **0.9183** | 0.7906 | 0.7672 | 0.7669 |
| marblenet | 0.9280 | 0.8658 | 0.8651 | 0.9246 | 0.8788 | 0.8784 | 0.9093 | 0.8924 | 0.8926 | **0.7922** | **0.7722** | **0.7727** |
| librivad-vit | 0.9834 | 0.9764 | 0.9763 | **0.9638** | **0.9554** | **0.9553** | 0.9308 | 0.9029 | 0.9017 | 0.7699 | 0.7288 | 0.7273 |
| librivad-vit-concat | **0.9842** | **0.9766** | **0.9765** | 0.9632 | 0.9533 | 0.9532 | **0.9350** | 0.9091 | 0.9079 | 0.7471 | 0.6970 | 0.6953 |

## Telephone with 5 % packet loss

The telephone condition with 20 ms packets lost in bursts at a rate of 5 % and concealed by pitch repetition ([ADR 0020](../adr/0020-evaluation-benchmarks.md#conditions)). Every file of both test sets goes through the loss, the real CallHome calls included. The loss is drawn per file, so a short file can lose nothing.
48 runs (the fourteen rows at 16 kHz on two datasets, the causal ones at 32 and 20 ms) on phobos at `71245418`, 0 failed, from 2026-12-24 17:56 to 2026-12-25 02:44, prepares and scoring included. That commit is a local merge of the branches of the pull requests #15 and #16, made before they reached `main`, and is not on GitHub. The adapters, the driver, the scoring code and the code that renders this condition are the same in it as in `a2717d2b` on `main` (`git diff --name-only`).
The report fields of the 48 runs are in the `meta.json` of each, the compute threads in the code as for the table: CPU, flags, Python, governor, boost, compute threads, `threads`, pinning and the version, runtime and weights of every row are those of the telephone runs on phobos ([Report fields](#report-fields)), the kernel is 6.12.120-production+truenas, and the 1 min load average at the start was 1.38 to 10.70.
Labels, scoring code, chunk, intervals and bold are those of the telephone tables above, so the rows compare one to one. `alkove-8k` has no row: no 8 kHz dataset of this condition exists.

Every reference VAD that has an AUC loses some, ten on LibriVAD only 0.0001. The WebRTC rows have no AUC; their P_miss is lower and their P_FA higher than without loss.

### `librivad-medium-tel5`

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **1.14** [1.07, 1.21] | 78.65 [77.79, 79.49] | 0.8778 [0.8719, 0.8836] | 27.53 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 1.46 [1.38, 1.55] | 74.82 [73.93, 75.70] | 0.8812 [0.8756, 0.8868] | 26.57 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 2.55 [2.42, 2.68] | 68.73 [67.78, 69.67] | 0.8839 [0.8785, 0.8891] | 25.61 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 3.77 [3.60, 3.94] | 64.04 [63.05, 65.05] | 0.8840 [0.8789, 0.8890] | 25.25 |
| Silero VAD 6.3 | **0.9109** [0.9078, 0.9140] | **15.08** [14.76, 15.41] | **0.0598** [0.0578, 0.0617] | 17.73 [17.21, 18.24] | 12.09 [11.55, 12.65] | 0.8831 [0.8797, 0.8864] | **21.78** |
| ten | 0.8509 [0.8464, 0.8554] | 20.93 [20.49, 21.40] | 0.0915 [0.0904, 0.0925] | 28.70 [27.57, 29.84] | 14.11 [13.60, 14.62] | 0.8101 [0.8021, 0.8175] | 33.43 |
| firered | 0.8794 [0.8760, 0.8826] | 19.44 [19.09, 19.79] | 0.0795 [0.0784, 0.0806] | 11.92 [11.50, 12.36] | 30.12 [29.20, 31.05] | **0.8889** [0.8852, 0.8925] | 22.03 |
| alkove | 0.8790 [0.8725, 0.8855] | 20.64 [19.86, 21.44] | 0.0876 [0.0858, 0.0892] | 46.03 [44.13, 47.81] | **6.48** [6.00, 7.02] | 0.6913 [0.6762, 0.7067] | 48.21 |
| all-speech | 0.5053 [0.5048, 0.5059] | 49.73 [49.70, 49.76] | 0.1000 [0.1000, 0.1000] | 0.00 [0.00, 0.00] | 98.93 [98.82, 99.04] | 0.8576 [0.8502, 0.8648] | 33.20 |
| rms-energy | 0.7354 [0.7307, 0.7400] | 32.15 [31.74, 32.55] | 0.1000 [0.1000, 0.1000] | 2.55 [2.36, 2.77] | 85.39 [84.40, 86.39] | 0.8620 [0.8555, 0.8685] | 31.20 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | 0.9458 [0.9427, 0.9488] | 12.09 [11.70, 12.47] | 0.0600 [0.0580, 0.0623] | **2.39** [2.20, 2.61] | 42.49 [40.88, 44.20] | 0.9214 [0.9176, 0.9253] | 16.65 |
| marblenet | 0.8597 [0.8546, 0.8647] | 21.60 [21.10, 22.15] | 0.0733 [0.0720, 0.0745] | 12.63 [12.12, 13.15] | 35.34 [33.91, 36.79] | 0.8771 [0.8735, 0.8807] | 24.49 |
| librivad-vit | 0.9665 [0.9645, 0.9683] | 10.25 [9.95, 10.58] | 0.0464 [0.0452, 0.0477] | 3.97 [3.75, 4.20] | **20.76** [20.15, 21.40] | **0.9461** [0.9436, 0.9486] | **10.94** |
| librivad-vit-concat | **0.9669** [0.9651, 0.9687] | **10.15** [9.85, 10.46] | **0.0455** [0.0442, 0.0468] | 2.58 [2.41, 2.76] | 25.99 [25.37, 26.66] | 0.9452 [0.9424, 0.9479] | 11.29 |

### `openvad-medium-tel5`

| System | AUC | EER (%) | minDCF | P_miss (%) | P_FA (%) | F1 | DetER (%) |
|---|---|---|---|---|---|---|---|
| webrtc-m0 | n/a (binary) | n/a (binary) | n/a (binary) | **1.57** [1.46, 1.69] | 72.76 [72.20, 73.33] | 0.6281 [0.6187, 0.6373] | 116.58 |
| webrtc-m1 | n/a (binary) | n/a (binary) | n/a (binary) | 1.93 [1.81, 2.05] | 70.78 [70.22, 71.37] | 0.6329 [0.6234, 0.6418] | 113.79 |
| webrtc-m2 | n/a (binary) | n/a (binary) | n/a (binary) | 3.90 [3.73, 4.10] | 65.18 [64.57, 65.83] | 0.6425 [0.6337, 0.6516] | 106.93 |
| webrtc-m3 | n/a (binary) | n/a (binary) | n/a (binary) | 7.95 [7.64, 8.28] | 56.37 [55.68, 57.07] | 0.6548 [0.6464, 0.6635] | 97.05 |
| Silero VAD 6.3 | **0.8935** [0.8897, 0.8972] | **16.78** [16.46, 17.11] | **0.0842** [0.0823, 0.0859] | 21.51 [20.73, 22.28] | **13.20** [12.80, 13.62] | **0.7874** [0.7804, 0.7949] | **42.38** |
| ten | 0.8546 [0.8499, 0.8591] | 20.53 [20.14, 20.92] | 0.0953 [0.0942, 0.0964] | 24.64 [23.74, 25.54] | 17.21 [16.75, 17.67] | 0.7441 [0.7355, 0.7528] | 51.84 |
| firered | 0.8665 [0.8637, 0.8695] | 20.79 [20.51, 21.09] | 0.0943 [0.0935, 0.0952] | 10.30 [10.03, 10.58] | 34.05 [33.50, 34.65] | 0.7367 [0.7296, 0.7439] | 64.12 |
| alkove | 0.8169 [0.8125, 0.8210] | 25.86 [25.45, 26.29] | 0.1000 [0.1000, 0.1000] | 43.34 [42.31, 44.31] | 14.18 [13.89, 14.50] | 0.6328 [0.6236, 0.6427] | 65.76 |
| all-speech | 0.5021 [0.5020, 0.5021] | 49.90 [49.89, 49.90] | 0.1000 [0.1000, 0.1000] | 0.01 [0.01, 0.01] | 99.58 [99.57, 99.59] | 0.5596 [0.5501, 0.5693] | 157.41 |
| rms-energy | 0.6760 [0.6705, 0.6811] | 38.69 [38.27, 39.17] | 0.1000 [0.1000, 0.1000] | 18.10 [17.36, 18.87] | 54.80 [54.05, 55.61] | 0.6100 [0.6041, 0.6162] | 104.71 |
| **Non-causal upper bounds (whole file)** |  |  |  |  |  |  |  |
| pyannote | **0.9172** [0.9137, 0.9205] | **15.61** [15.26, 15.98] | 0.0870 [0.0848, 0.0892] | 3.33 [3.10, 3.55] | 36.17 [35.60, 36.79] | 0.7617 [0.7541, 0.7692] | 60.50 |
| marblenet | 0.8885 [0.8841, 0.8927] | 18.32 [17.92, 18.71] | 0.0834 [0.0813, 0.0851] | 12.63 [11.97, 13.28] | **25.61** [25.10, 26.15] | **0.7669** [0.7591, 0.7747] | **53.10** |
| librivad-vit | 0.8898 [0.8863, 0.8932] | 20.11 [19.74, 20.48] | 0.0813 [0.0799, 0.0825] | 5.01 [4.80, 5.22] | 43.60 [43.13, 44.08] | 0.7199 [0.7118, 0.7283] | 73.92 |
| librivad-vit-concat | 0.9023 [0.8995, 0.9052] | 18.35 [18.03, 18.66] | **0.0811** [0.0799, 0.0822] | **1.72** [1.61, 1.84] | 54.50 [53.99, 55.03] | 0.6911 [0.6827, 0.6999] | 87.87 |

## Runs and omissions

- **Rows.** The fourteen rows at 16 kHz ran on the two base datasets, their four condition datasets, `ava` and `simsamu`: 24 runs per dataset (ten causal rows at 32 and 20 ms, four non-causal rows once), 192 in all. `alkove-8k` ran on the four native datasets of the conditions and on `simsamu-8k-native` at 32 and 20 ms: 10 runs. That makes 202. The results files name each run by its `run_id`, and every one has a `meta.json` under `runs/<system>/<run_id>/`. `runs/<system>/` also holds run directories with other run ids that no results file refers to.
- **Where and when.**

| When | Machine | What ran | Source |
|---|---|---|---|
| 2026-12-12 16:07 to 2026-12-13 02:00 | phobos | `campaign-2026-12-12.sh` at `113050d`: the prepares, the ViT rows on `librivad-small`, the three `just bench-check-librivad` calls, a bare `just bench` (16:19 to 01:04), one row that is not in this note (`librivad-vit-logit`) and `just bench-meta`. 40 of the 44 runs of the bare `just bench` are in this note. | `~/logs/campaign-2026-12-12.log`; `meta.json` |
| 2026-12-13, `meta.json` written at 20:43 | workstation | `librivad-vit` and `librivad-vit-concat` on the two base datasets at `78ef441`: 4 runs. | `meta.json` |
| 2026-12-22 14:12 to 20:51 | workstation | Prepare and run `ava` and `simsamu` at `49891db1`: 44 of its 48 runs are in this note. | `ava-simsamu.log` |
| 2026-12-22 21:57 to 2026-12-23 09:41 | phobos | `campaign-2026-12-22.sh` at `49891db1`: the prepares and the four condition datasets, 88 runs, 0 failed. | `~/logs/campaign-2026-12-22.log` |
| 2026-12-23 17:53 to 19:21 | phobos | At `51f316c4`: the prepares, `bench-verify` of both Cue rows, and 26 runs of `alkove` (8 datasets) and `alkove-8k` (5 datasets), 0 failed. | `~/logs/cue-2026-12-23.log` |
| 2026-12-23 20:15 to 21:40 | phobos | Scoring of all finished runs of the eight datasets of the rows at 16 kHz, no predictions, in three starts. | `~/logs/rescore-2026-12-23.log` |

- **Order.** The first OpenVAD training (`small-stft-gru-s0`) started on 2026-12-22 at 16:04 (session notes). The `ava` and `simsamu` runs of the rows at 16 kHz (14:12 to 20:51 that day) overlap it, except those of `alkove`; the runs in the 8 kHz and telephone conditions, all runs of both Cue rows and the runs with packet loss came after it. No threshold of a reference system was tuned, so nothing in their numbers depends on an OpenVAD model.
- **Run ids.** A run id hashes everything that can change a prediction (the inputs are listed under [Reproduce](#reproduce)) but neither the commit nor the machine.
- **No speed figure.** `just bench --speed` was not run: no real-time factor, push time or timing-run peak memory exists. The governor stayed `powersave` in every run.
- **Not run.** `alkove-8k` with packet loss: no 8 kHz dataset of that condition exists. `picovoice` is not prepared. `librivad-small` is for `bench-verify` and timing; its results file is not part of this note.
- **Verification.** `just bench-verify` ran on 2026-12-09 on the workstation at `29f0c0f` for the ten rows of the first seven adapters, rc 0 each, on 10 files of `librivad-small` at chunks of 512, 320 and 97 samples: 170 checks and 0 failures for `silero`, `ten` and `firered`; for `webrtc-m0` to `webrtc-m3` 90, 91, 106 and 107 checks with 0 failures and, not counted among them, 80, 79, 64 and 63 inconclusive poison checks (the noise changed no pair, so the check proves nothing; `verify.py` counts them apart). Each of the four rows therefore attempted 170 checks: 20 chunk-invariance checks and 150 poison checks (10 files, 3 chunk sizes, 5 pairs). The four non-causal rows have nothing to verify. No verify log exists for `all-speech` and `rms-energy`, or on phobos for these rows (`verify-summary.log`); the driver's verify rule for a declared `constant_output` came after the run. `just bench-verify` of `alkove` and of `alkove-8k` (on `librivad-small-8k-native`) ran on 2026-12-23 on phobos before their runs: 170 checks, 0 failures each.
- **Peak memory against the budgets.** `peak_rss_mb` in `system.toml` is measured on short files, and the scheduler counts a job at that figure plus the copies or the growth of the dataset's longest file ([harness spec](../spec/benchmark-harness.md#predictions)). On the LibriVAD and OpenVAD datasets, at 16 kHz, at 8 kHz and in the telephone condition without packet loss, the largest peak exceeds `peak_rss_mb` in `silero` (308 against 300), `ten` (314 against 310), `webrtc-m1` (309 against 300), `webrtc-m2` (302 against 300) and `pyannote` (824 against 810). In the 48 runs with packet loss no row peaks above its `peak_rss_mb`; the closest is `silero` (299 against 300). On `ava` every row peaks above what the scheduler counts for the job (`rms-energy` 2,912 MB against 509), and on `simsamu` `rms-energy` does (469 against 454). The likely cause, read in the code and not measured: the driver holds the predictions and events of up to 256 files before it writes them (`run.py`), and `ava` (151 files, 13.6 million frames) and `simsamu` (61 files) are one such part each. The budgets of `silero` and `webrtc` are set again with the native 8 kHz rows ([harness spec](../spec/benchmark-harness.md#deferred)).

Largest measured peak memory of the runs of each row (all chunk sizes and datasets of the column), against the budget in its `system.toml`. `alkove-8k` ran only on `-native` datasets. The runs with packet loss are not in the table. The 8 kHz and telephone datasets ran on phobos; the base datasets ran on phobos except the ViT rows (workstation); `ava` and `simsamu` ran on the workstation except the Cue rows (phobos).

| Row | `peak_rss_mb` in `system.toml` (MB) | Largest, `librivad-medium` (MB) | Largest, `openvad-medium` (MB) | Largest, 8 kHz and telephone (MB) | Largest, `ava` (MB) | Largest, `simsamu` (MB) |
|---|---|---|---|---|---|---|
| webrtc-m0 | 300 | 296 | 236 | 292 | 1381 | 271 |
| webrtc-m1 | 300 | 309 | 237 | 294 | 1405 | 261 |
| webrtc-m2 | 300 | 302 | 238 | 292 | 1393 | 264 |
| webrtc-m3 | 300 | 293 | 232 | 289 | 1411 | 269 |
| Silero VAD 6.3 | 300 | 306 | 254 | 308 | 1473 | 272 |
| ten | 310 | 308 | 285 | 314 | 2095 | 355 |
| firered | 580 | 510 | 449 | 577 | 2985 | 383 |
| alkove | 300 | 250 | 199 | 282 | 1614 | 282 |
| alkove-8k | 300 | n/a | n/a | 281 | n/a | 281 |
| all-speech | 400 | 374 | 304 | 375 | 2488 | 414 |
| rms-energy | 400 | 393 | 338 | 396 | 2912 | 469 |
| pyannote | 810 | 805 | 759 | 824 | 1943 | 582 |
| marblenet | 980 | 937 | 927 | 970 | 2016 | 971 |
| librivad-vit | 710 | 706 | 614 | 701 | 3236 | 1171 |
| librivad-vit-concat | 710 | 703 | 616 | 706 | 3258 | 1183 |

## Reproduce

```
just bench-prepare librivad-medium
just bench-prepare openvad-medium
just bench-prepare <base>-8k           # also <base>-tel, <base>-tel5, <base>-8k-native, <base>-tel-native, for both base datasets
just fetch ava                         # and simsamu
just bench-prepare ava
just bench-prepare simsamu
just bench-prepare simsamu-8k-native
just bench-fetch <system>              # silero, firered, marblenet, pyannote, librivad-vit, librivad-vit-concat, alkove; ten and webrtc-m0 need no weights
just bench-prepare librivad-small      # bench-verify reads it
just bench-prepare librivad-small-8k-native
just bench-verify <system>             # each causal reference row
just bench --dataset <dataset>         # the eight datasets of the rows at 16 kHz, and <base>-tel5
just bench --system alkove-8k --dataset <dataset>   # the five native datasets
```

A bare `just bench` takes the two base datasets, every row at 16 kHz and both chunk sizes; here the rows ran on two machines ([Report fields](#report-fields)).
The weights are the pinned revisions in each `system.toml`; `pyannote` needs a Hugging Face login for the gated model.
A run id hashes the manifest SHA-256, the chunk size (none for a non-causal row), the sample rate, the row name and version, the weights SHA-256, the SHA-256 of the adapter's `uv.lock`, and the digests of the adapter's sources (`src/**/*.py` and `system.toml`) and of the driver's sources (`src/**/*.py`). It does not contain the commit, so any checkout with the same inputs reuses the runs.
The commits of the runs are in [Report fields](#report-fields).

The full tables are on the share, under `$OPENVAD_DATA_DIR/benchmarks/`:

- `results/<dataset>.md` and `.parquet` for the 13 datasets of the 202 runs and the two with packet loss: every stratum, both chunk sizes, AP, all intervals and the boundary counts.
- `runs/<system>/<run_id>/meta.json`: the report fields of each run.
- `prepared/<dataset>/manifest.parquet` and `labels.parquet`.

## Unverified

Each item below could not be confirmed from a log or file of the run, or was checked only in part. A claim above that rests on one of them carries the qualification given here.

- The results files carry no commit; each row has the SHA-256 of the scoring code (`scorer_sha256`), the same in all rows of the 13 files and of the two with packet loss.
- Whether the scheduler's memory guard held with the budgets that `silero`, `ten`, `webrtc-m1`, `webrtc-m2` and `pyannote` exceed, and with the peaks on `ava`, and that of `rms-energy` on `simsamu` (469 against 454 MB), above the scheduler's figure ([Runs and omissions](#runs-and-omissions)), was not checked.
- No results file has rows with reference `g0`, and `benchmarks/prepared/` holds no `labels-g0.parquet`; only Simsamu has collar rows. Whether the dataset lane writes the G = 0 sidecars as specified, and whether `COLLAR_S = 0.25` matches its collar, are not verified.
- VoxPopuli's place among the spontaneous sources is an assumption (results `.md`, Notes).
- The cause of the load average above 1.0 at the start of the runs (ranges in [Report fields](#report-fields)) was not determined; parallel jobs are an inference. No metric depends on it, because predictions are not timed.
- Machine facts read on 2026-12-12 (`energy_performance_preference`, `MemTotal`, `lscpu`, `smt/control` and the cache size of phobos; `MemTotal` of the workstation) are not run-time records; the run-time ones are in `meta.json`.
- Not recorded: the uv version at run time; the start of the workstation's `openvad-medium` prepare and its worker count; a workstation cache size for `openvad-medium`; the wall time of the `librivad-medium` no-op prepare rerun in any log (the session notes say 10 s, the rerun log has no timing line); whether a `target-cpu` was set in any shell (`meta.json` has no field for it).
- The 46 languages of `openvad-medium` are the spec figure (the manifest has no language column).

## Sources

Files and logs behind the numbers (the first four items lie outside the repository):

- `$OPENVAD_DATA_DIR/benchmarks/results/*.parquet` and `*.md`, `runs/*/*/meta.json`, `prepared/<dataset>/manifest.parquet` and `labels.parquet`, `models/<adapter>/`: results, runs and manifests read on 2026-12-24, those with packet loss on 2026-12-27.
- Workstation logs in `~/.local/state/openvad-bench/`: `data-measures.log`, `machine-state.log`, `prepare-librivad-medium*.log`, `refill-librivad-medium.log`, `cold-cache.log`, `verify-*.log`, `verify-summary.log`. `ava-simsamu.log` is a log of the session, not in the repository.
- Phobos logs in `~/logs/`: `campaign-2026-12-12.log`, `campaign-2026-12-22.log`, `cue-2026-12-23.log`, `rescore-2026-12-23.log`, `tel5-2026-12-24.log` (the runs with packet loss, read from a copy), `bench-openvad-medium.log` (the 518 s cache fill); `du -sb` and `stat` of its cache `/tmp/openvad-bench/openvad-medium`.
- The session notes of 2026-12-09 to 2026-12-13 and of 2026-12-22 (git-ignored, not published): the 10 s prepare rerun and the start of the first OpenVAD training.
- In the repository: `benchmarking/adapters/*/system.toml` and `README.md`, `benchmarking/driver/src/openvad_bench_driver/{machine,verify,digest}.py`, `benchmarking/bench/src/openvad_bench/{schedule,boundaries}.py`, `benchmarking/adapters/_template/measure_rss.sh`, the [benchmark harness spec](../spec/benchmark-harness.md), [ADR 0020](../adr/0020-evaluation-benchmarks.md) and [ADR 0022](../adr/0022-frame-labels.md).
