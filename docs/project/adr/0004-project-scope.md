# 0004: Project scope

Status: Accepted (2026-10-30)

## Context

OpenVAD is a TU Dresden Master's thesis.
It must show how far a fully open voice activity detector gets on noisy telephone audio.
Open weights alone do not make a VAD reproducible: Silero VAD and TEN VAD publish weights only, and Alkove Cue (model card read 2026-12-11) is another open-weight, closed-recipe VAD: Apache-2.0 weights and engine, but its card names no paper, training data, labels or training code.

## Decision

- OpenVAD is a fully reproducible VAD: public data with documented labels, documented architecture, open training code and published weights.
  OpenVAD's own weights are published; datasets and third-party weights are never redistributed ([0024](0024-training-data-licence-policy.md)) (owner, 2026-11-04).
- Three research questions: (1) training data and labels, (2) model design and efficiency on CPU, (3) evaluation and generalisation against the reference VADs of [0003](0003-isolated-benchmark-adapters.md) on the benchmarks of [0020](0020-evaluation-benchmarks.md).
- One hypothesis per research question, written before the first training result (owner, 2026-12-22):
  1. Training with the simulated phone line (8 kHz, G.711 and packet loss) gives a higher F1 on the telephone benchmarks than training without it. It holds only if the real calls (Simsamu, the CallHome rows of the test set, and Fearless Steps once it is scored) and the simulated telephone conditions (`tel` and `tel5`) both improve: the mean difference over the benchmarks of each group has a 95 % interval above 0.
     - Result (2026-12-27): not confirmed in two tests: training with the line raises the F1 on simulated telephone audio but not demonstrably on real calls ([note](../notes/hypothesis-1.md)).
  2. The engine needs less time per second of audio than Silero VAD 6.3 on ONNX Runtime, both on one thread, at an F1 within 0.02 of it.
     - Amendment (owner, 2026-12-27), made after the baseline of the reference VADs and both tests of hypothesis 1 were read, with the F1 of their checkpoints on the two datasets named below: the margin stays 0.02.
       The F1 part is read at 32 ms chunks on LibriVAD medium and OpenVAD Medium (CallHome rows included) in the telephone condition, at the 16 kHz dev thresholds, not the condition's own, and holds if the lower bound of the 95 % interval of the paired difference (OpenVAD minus Silero VAD 6.3) is above -0.02 on each of the two (thresholds, CallHome and each: owner, 2026-12-28).
       Simsamu is reported and does not decide, because a detector that always says "speech" is less than 0.02 in F1 behind Silero VAD there ([baseline results](../notes/baseline-results.md), default thresholds, no collar).
       OpenVAD is the model of the headline results with all its seeds (at least 3), chosen on validation data only and named before its test predictions are read, as INT8 in the Rust engine (owner, 2026-12-28).
  3. From 16 kHz to telephone audio, OpenVAD loses less F1 than each causal reference VAD.
     - Amendment (owner, 2026-12-27), made after the baseline of the reference VADs and both tests of hypothesis 1 were read, and after an estimate that the checkpoints of the second test trained with the phone line would lose more F1 than WebRTC VAD (below): it is read against each causal reference VAD that outputs a probability: Silero VAD, TEN VAD, FireRedVAD and Alkove Cue as the row `alkove`.
       It is read at 32 ms chunks and the 16 kHz dev thresholds on LibriVAD medium and on OpenVAD Medium without its CallHome rows, from 16 kHz to the telephone condition, with one comparison per reference and dataset.
       It holds if the 95 % interval of the difference in F1 loss (reference minus OpenVAD) lies above 0 for every reference on each of the two (each: owner, 2026-12-28).
       WebRTC VAD and `alkove-8k` are reported beside it.
       The model of OpenVAD is that of hypothesis 2 (owner, 2026-12-28).
       The sentence above stays, and its outcome is reported as well, read the same way with one more reference, the WebRTC VAD mode of the highest F1 on dev. `alkove-8k` is not counted there either, because it has no 16 kHz run (owner, 2026-12-28).
       Reason for WebRTC VAD: it downsamples 16 kHz audio to 8 kHz itself, so the telephone condition removes little that it reads: its F1 changes by -0.0003 to +0.0033 over its four modes on LibriVAD medium and OpenVAD Medium at the default thresholds, CallHome rows included ([baseline results](../notes/baseline-results.md), table "From 16 kHz to the telephone").
       Reason for `alkove-8k`: it is fed 8 kHz audio only, so it has no 16 kHz run to lose from. It is the same model as `alkove` behind its own resampler, and the loss of `alkove` includes the effect of the OpenVAD interpolator on it: at the default thresholds its F1 on LibriVAD medium falls from 0.904 to 0.726, while `alkove-8k` reaches 0.890 on the telephone audio (same table; [harness spec](../spec/benchmark-harness.md)).
       The estimate, a one-off measurement: on OpenVAD Medium, CallHome rows included, at the 16 kHz validation threshold of each checkpoint, 32 ms chunks and no collar, the F1 of the five checkpoints changes by -0.006 to -0.010 from 16 kHz to telephone audio, that of WebRTC VAD by -0.0002 to +0.0033. The checkpoints have no 16 kHz run on LibriVAD medium.
- Causal, frame-wise streaming.
- Training in PyTorch; inference hand-written in Rust (weights as safetensors, no ONNX Runtime, see [0001](0001-no-onnx-in-engine.md) and [0002](0002-safetensors-weights.md)), with parity tests against PyTorch and Python bindings via PyO3; no C API.
- The final model runs in INT8 ([0016](0016-int8-ptq-optional-pruning-cut.md)) (owner, 2026-12-23). Further optimisation and a native 8 kHz model are optional extensions.
- Headline results use at least 3 seeds and bootstrap confidence intervals over bootstrap units (the speaker, call, clip or clean utterance of the [benchmark harness spec](../spec/benchmark-harness.md#datasets)), not over files (owner, 2026-12-04).
- Thresholds are chosen on dev only. The first baseline, run before the dev split is exported, scores every system at its default threshold instead (owner, 2026-12-04).
- Every system except the non-causal upper bounds runs causally through one streaming interface and is fed identical chunks: the harness pushes the same fixed chunk into every system and each adapter buffers internally to its model's native call size.
  Non-causal means needing the whole file; look-ahead is allowed and counts as algorithmic latency (owner, 2026-12-04).
  The labelled non-causal upper bounds are pyannote, LibriVAD ViT and NeMo MarbleNet; they run once on the whole file and none of them gets a speed figure (owner, 2026-12-04 and 2026-12-08).
  NeMo MarbleNet is among them because it has no streaming mode (owner, 2026-12-08).
  The OpenVAD resampler is used for every 8 and 16 kHz conversion; other rates in data preparation use ffmpeg ([0009](0009-native-16khz-and-one-resampler.md)) (owner, 2026-11-04) and outputs map onto the 10 ms grid ([spec](../spec/benchmark-predictions.md)).
- Algorithmic latency is reported per system, state is reset per file, and the speech prior is reported.
- The production voicebot runs on the company cluster. Machines and compute are listed in [build-and-hardware.md](../notes/build-and-hardware.md).

## Consequences

- Every later ADR works inside this scope.
- Which data may be trained on is set by [0024](0024-training-data-licence-policy.md); the sources are listed in [0018](0018-datasets.md).
- Benchmark and metric detail lives in [0020](0020-evaluation-benchmarks.md).

## Open questions

- Does "thresholds on dev only" cover the second operating point that Fearless Steps gets from its own official Dev split ([0020](0020-evaluation-benchmarks.md))?
- What is the rule for the time part of hypothesis 2: the chunk size, the kernel tier, and how clear the difference has to be?
