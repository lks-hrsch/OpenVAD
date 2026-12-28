# Hypothesis 1: training with the simulated phone line

Hypothesis 1 of [ADR 0004](../adr/0004-project-scope.md) is **not confirmed**, in either of two tests. It needs a 95 % interval above 0 for both real calls and simulated telephone audio.

- **Simulated telephone:** training with the simulated phone line (8 kHz, G.711 and packet loss) raises the F1 by 0.020 in the first test and by 0.026 in the second.
- **Real calls:** no gain is shown. The first interval [-0.068, +0.125] is wider than the gain on simulated audio and says nothing; the second [-0.051, +0.008] excludes a gain of the simulated size (+0.026).
- **The real calls can show little:** the group holds real conversations (CallHome) and simulated emergency calls with the caller's side behind a real telephone network (Simsamu). On Simsamu every checkpoint has a lower F1 than a detector that always says "speech", and on CallHome the checkpoints are barely above it ([Limit](#limit)).

| With minus without the line | First test: Small tier, 10,000 steps | Second test: Medium tier, 50,000 steps, random loudness |
| --- | --- | --- |
| Real calls: F1 at the threshold | +0.0285 [-0.0682, +0.1253] | -0.0218 [-0.0514, +0.0079] |
| Real calls: F1 at 0.5 | +0.0297 [-0.0714, +0.1309] | -0.0247 [-0.0533, +0.0040] |
| Real calls: AUC | -0.0032 [-0.0450, +0.0386] | -0.0078 [-0.0170, +0.0013] |
| Simulated telephone: F1 at the threshold | +0.0202 [+0.0114, +0.0290] | +0.0260 [+0.0195, +0.0325] |
| Simulated telephone: F1 at 0.5 | +0.0211 [+0.0104, +0.0317] | +0.0248 [+0.0208, +0.0288] |
| Simulated telephone: AUC | +0.0134 [+0.0088, +0.0180] | +0.0168 [+0.0148, +0.0188] |

"F1 at the threshold" decides: the F1 at one threshold per checkpoint, the best on our validation data. A difference is the mean over five pairs of runs, one per seed; a group is the mean over its datasets. The 95 % interval joins a bootstrap over the units (calls, clips, utterances) and a t interval over the five pairs.

The second test was chosen after the result of the first was read. Its [rule](https://github.com/lks-hrsch/OpenVAD/blob/8184653577bd219f55688c879f07b10843f74561/experiments/h1-repeat/rule.md) was committed before its first training. It stands beside the first result and does not replace it.

## Each dataset

F1 at the threshold as the mean over five seeds, with the lowest and the highest seed. The higher mean of a row is bold ([rule](../spec/benchmark-harness.md#scoring)); it does not say that the difference is clear of 0.

First test:

| Group | Dataset | F1 without the line | F1 with the line | Difference in F1 | Difference in AUC |
| --- | --- | --- | --- | --- | --- |
| Real | `simsamu` | 0.569 (0.430 to 0.671) | **0.629** (0.519 to 0.716) | +0.0597 [-0.1343, +0.2537] | -0.0030 [-0.0867, +0.0806] |
| Real | `openvad-medium`, CallHome rows | **0.976** (0.974 to 0.978) | 0.974 (0.973 to 0.975) | -0.0026 [-0.0057, +0.0002] | -0.0034 [-0.0128, +0.0059] |
| Simulated | `openvad-medium-tel` without CallHome | 0.836 (0.827 to 0.841) | **0.850** (0.846 to 0.851) | +0.0138 [+0.0061, +0.0214] | +0.0096 [+0.0044, +0.0147] |
| Simulated | `openvad-medium-tel5` without CallHome | 0.826 (0.819 to 0.832) | **0.847** (0.843 to 0.848) | +0.0204 [+0.0124, +0.0284] | +0.0135 [+0.0082, +0.0188] |
| Simulated | `librivad-medium-tel` | 0.888 (0.877 to 0.900) | **0.908** (0.906 to 0.913) | +0.0202 [+0.0091, +0.0313] | +0.0136 [+0.0085, +0.0187] |
| Simulated | `librivad-medium-tel5` | 0.878 (0.863 to 0.891) | **0.905** (0.901 to 0.911) | +0.0266 [+0.0131, +0.0401] | +0.0170 [+0.0118, +0.0221] |

Second test:

| Group | Dataset | F1 without the line | F1 with the line | Difference in F1 | Difference in AUC |
| --- | --- | --- | --- | --- | --- |
| Real | `simsamu` | **0.760** (0.723 to 0.798) | 0.717 (0.687 to 0.756) | -0.0433 [-0.1024, +0.0157] | -0.0145 [-0.0310, +0.0021] |
| Real | `openvad-medium`, CallHome rows | **0.977** (0.976 to 0.978) | **0.977** (0.975 to 0.978) | -0.0003 [-0.0028, +0.0022] | -0.0012 [-0.0058, +0.0034] |
| Simulated | `openvad-medium-tel` without CallHome | 0.842 (0.838 to 0.848) | **0.860** (0.858 to 0.862) | +0.0182 [+0.0141, +0.0223] | +0.0110 [+0.0084, +0.0135] |
| Simulated | `openvad-medium-tel5` without CallHome | 0.829 (0.824 to 0.835) | **0.856** (0.854 to 0.859) | +0.0274 [+0.0243, +0.0305] | +0.0184 [+0.0161, +0.0208] |
| Simulated | `librivad-medium-tel` | 0.894 (0.883 to 0.900) | **0.917** (0.913 to 0.923) | +0.0227 [+0.0097, +0.0358] | +0.0148 [+0.0114, +0.0182] |
| Simulated | `librivad-medium-tel5` | 0.876 (0.864 to 0.882) | **0.912** (0.908 to 0.919) | +0.0357 [+0.0213, +0.0500] | +0.0230 [+0.0197, +0.0264] |

- **Simulated telephone:** every dataset improves with every seed, in both tests.
- **CallHome:** in the first test F1 is lower with the line for all five seeds, by 0.003 on average, and the interval just includes 0; the second shows no difference.
- **Simsamu:** neither test shows a difference. In the second, F1 is lower with the line for four of the five seeds.

## Simsamu

Simsamu holds 61 simulated emergency calls by 14 intern speakers. Only the caller's side went through the telephone network, and from there through a phone loudspeaker into the microphone; the regulator speaks into the microphone directly ([datasets](datasets.md#simsamu)). [ADR 0004](../adr/0004-project-scope.md) counts it among the real calls for its telephone channel ([ADR 0020](../adr/0020-evaluation-benchmarks.md)). Its labels are speaker turns, so pauses inside a turn count as speech, which favours a detector that always says "speech".

**Spread between the seeds.** Across the ten checkpoints, F1 at the threshold runs from 0.430 to 0.716 in the first test and from 0.687 to 0.798 in the second. Within one arm, the lowest and the highest seed are 0.20 to 0.24 apart in the first test and 0.07 to 0.08 apart in the second. No number of the real group can be read without this spread.

**Loudness.** The 61 calls are about 15 dB quieter than the training clips of the Medium tier:

| Audio | 10 % of the files below | Median |
| --- | --- | --- |
| Simsamu, 61 calls | -43.5 dBFS | -36.8 dBFS |
| 1,500 training clips of the Medium tier | -28.5 dBFS | -21.7 dBFS |

1.7 % of these clips are quieter than the median call. The levels of the Small tier, on which the first test trained without random loudness, were not measured. The smaller spread of the second test fits the assumption that the low level was the reason. It does not prove it: tier, number of steps, packet loss and the clips that pick the exported weights changed as well. The spread of the arm without the line, which has no packet loss, shrank too (0.24 to 0.08), so packet loss cannot explain it there.

The levels are a one-off measurement with an uncommitted script. The level of a file is the 90th percentile of the RMS of its 32 ms frames. The calls were decoded to 16 kHz mono with ffmpeg; the clips were drawn at random from the Medium training cache.

**Against the baseline.** In the [baseline results](baseline-results.md), on the same calls (32 ms chunks, no collar):

- **F1:** all 20 checkpoints of the two arms (0.430 to 0.798) are below `all-speech` (0.893), which always says "speech", and Silero VAD 6.3 (0.911).
- **AUC:** 0.744 to 0.846 in the first test and 0.848 to 0.884 in the second, against 0.950 for Silero VAD 6.3 and 0.875 for `rms-energy`, which only reads the level of the last 20 ms. So the second test is level with `rms-energy` and below Silero VAD.

Our thresholds are tuned on validation data and the baseline's are defaults; AUC depends on neither.

## How it was measured

Both tests:

- Arms: `--packet-loss` (with the line) against `--no-phone-line`, log-mel, GRU, seeds 0 to 4. A third arm of the first test, the line without packet loss (seeds 0 to 2), enters no figure here.
- The arm without the line leaves out only the train-time step. Both arms keep the codec legs stored in the data (G.722, AMR-WB, Opus, and AMR-NB at 8 kHz) and the CallHome calls. In the training rows of the Medium tier, AMR-NB makes up 9.0 % of the time and CallHome 3.3 % (one-off count over the published rows of Medium; Small, of the first test, was not counted), so the tests measure what the line adds to about 12 % of narrowband audio, not training with the line against training without any telephone audio.
- With the line, 35 % of the wideband training samples (`p_narrow`, a placeholder of [ADR 0021](../adr/0021-telephone-channel-simulation.md)) and every AMR-NB sample pass through 8 kHz and G.711. Half of all samples except CallHome draw a packet loss rate above 0, at 16 kHz if they stay wideband. Other shares above 0 were not tried.
- "Both groups above 0" was committed before the first training of the two compared arms (`bbd0e208`), "F1 at the threshold decides" after those trainings and before the first prediction (owner, 2026-12-22).
- Thresholds: whole validation clips, those of the Small tier in both tests, committed with the rows before the first prediction. `--no-phone-line` changes the training audio only: validation keeps the simulated line for part of its clips in both arms, so the exported weights and the threshold of the arm without the line are chosen on such audio too.
- Chunks of 32 ms.
- The checkpoints are scored in FP32 in PyTorch only. The INT8 score that [ADR 0016](../adr/0016-int8-ptq-optional-pruning-cut.md) asks of compared models is missing, because nothing quantises the model yet.
- All result figures are one-off measurements: the code that made them is on the two branches below, not in this repository's `main`, and the result files are not committed.
- Each test trains and renders `tel5` with the packet loss of [ADR 0021](../adr/0021-telephone-channel-simulation.md) as of its training commits; the second has bursts fitted to the loss traces of the 2022 PLC Challenge.
- The scripts are on the branches `exp/h1` and `exp/h1-repeat`, which are never merged (owner, 2026-12-24): [first test](https://github.com/lks-hrsch/OpenVAD/tree/7585b927515253dd18e8bc200b98c571b9f08136/experiments/h1), [second test](https://github.com/lks-hrsch/OpenVAD/tree/8184653577bd219f55688c879f07b10843f74561/experiments/h1-repeat). `difference.sh` prints a group; one dataset is the same `openvad_bench difference` command with one `--benchmark`. The shared `tel5` datasets were rendered again on 2026-12-24, so the simulated group now stops with "no finished run". It gives identical tables with each test's kept `tel5` datasets (`experiments/h1/prepared-tel5`, `experiments/h1-repeat/prepared-tel5` in the data folder) linked in their place.

| Step | First test | Second test |
| --- | --- | --- |
| Runs | `small-logmel-gru-loss-s0` to `s4`, `small-logmel-gru-noline-s0` to `s4` | `medium-50k-loss-s0` to `s4`, `medium-50k-noline-s0` to `s4` |
| Training commit | `bbd0e208` (seeds 0 to 2), `6a4283f6` (seeds 3 and 4) | `e0b3db56` |
| Exported weights: best validation AUC on | the first 4 s of each clip | whole clips |
| Predictions | `simsamu` and `openvad-medium` on the workstation at `6dda2e53` (2026-12-22), the rest on phobos at `7585b927` (2026-12-23) | on phobos at `81846535` (2026-12-24) |

`medium-50k-noline-s4` is the only run of either test that was interrupted and resumed (step 36,083).

### Report fields

From the `meta.json` of the 120 benchmark runs (ten checkpoints on two real and four simulated datasets per test). Predictions are not timed.

| Field | Workstation (20 runs) | phobos (100 runs) |
| --- | --- | --- |
| CPU | AMD Ryzen 9 7900X, 12 cores | AMD Ryzen 7 7700X, 8 cores |
| Flags | avx2, fma, avx512f, avx512bw, avx512vl, avx512_vnni present | the same |
| Tier | n/a: the PyTorch model, not the engine | the same |
| Kernel | 6.18.68 | 6.12.120-production+truenas |
| Governor, boost | powersave, boost on | the same |
| Compute threads | 1 per process | the same |
| Pinning | one logical CPU per run | the same |
| Load average at the start (1 min) | 8.26 to 15.36 | 1.25 to 12.79 |
| Versions | Python 3.12.15, torch 2.14.1+cpu, numpy 2.5.5, safetensors 0.8.0 | the same |
| `target-cpu` | not recorded | the same |

## Limit

**The real calls can show little.** On [Simsamu](#simsamu) every checkpoint is below `all-speech`. On the CallHome rows 94.1 % of the scored frames are speech (407,335 of 432,833), so `all-speech` would have an F1 of 0.970, and the 20 checkpoints have 0.973 to 0.978. Both arms of both tests also train on real CallHome calls (band `narrow_native`: 474 of the 30,948 training rows of the Small tier, about 3 h; 2,426 of the 153,958 of Medium, about 15 h). "Without the line" is therefore not "without telephone audio", and CallHome is in-domain for both arms. The counts are one-off measurements from the benchmark's labels (without the unscored frames) and the training dataset's index.

**Interpolator.** `simsamu`, the simulated telephone datasets and the simulated phone line in training are upsampled with our own interpolator. CallHome's mirror delivers 16 kHz and does not document the upsampling. Neither test says how the models do behind any other interpolator, such as production's libsamplerate `sinc_best` ([ADR 0009](../adr/0009-native-16khz-and-one-resampler.md)).

Fearless Steps belongs to the real calls as well; it is not scored.
