# 0003: Isolated benchmark adapters

Status: Accepted (2026-10-30)

## Context

The reference VADs have conflicting dependencies (pyannote, onnxruntime) and cannot share one environment.

## Decision

Each reference VAD runs as its own uv project under `benchmarking/adapters/<adapter>/`, with its own lock file. It is not a workspace member.
Each adapter pins the exact upstream version and documents the licence and upstream link.

A reference adapter may depend on one package of ours, the shared `benchmarking/driver` (the `Detector` protocol, the chunk loop and causal hold), and imports nothing else of ours; adapters and the front exchange data through files only, as defined in the [benchmark prediction spec](../spec/benchmark-predictions.md) and the [benchmark harness spec](../spec/benchmark-harness.md) (owner, 2026-12-04).
The driver and the front (`benchmarking/bench`) are workspace members.
Adapters read audio prepared offline and never import `openvad-rs`.
The adapter of our own model, `openvad`, also imports the canonical model package `inferencing/openvad` by path, because that model must not be duplicated; its source digest is part of the adapter's run ids (proposed).

Reference systems:

- WebRTC VAD, the lower bound: the `webrtcvad` 2.0.10 package (MIT; its vendored WebRTC C code is BSD-3-Clause), not the `webrtcvad-wheels` fork (owner, 2026-12-11). In the 8 kHz condition it is also planned to run natively as four rows on decimated audio, `webrtc8-m0` to `webrtc8-m3` (owner, 2026-12-11; not built yet, [harness spec](../spec/benchmark-harness.md#extensions-not-built)).
- Silero VAD 6.3, pinned (owner, 2026-12-04), and frozen: every number of the thesis uses 6.3, later releases are not adopted, and every table says "Silero VAD 6.3" (owner, 2026-12-11). Its threshold is tuned on dev for this exact version, because 6.3 is stricter than 6.2 at the same threshold (owner, 2026-12-10). The release notes call it "slightly stricter" and say to re-check a threshold tuned for 6.2. The repository's `LICENSE` at the tag v6.3 is MIT; the licence badge of its README, which the PyPI page shows, carries the stale alt text "CC BY-NC 4.0" over an image that reads MIT. In the 8 kHz condition Silero is planned to run twice (owner, 2026-12-11): `silero`, the 16 kHz model on the interpolated audio ([harness spec](../spec/benchmark-harness.md#systems)), and `silero-8k`, the native 8 kHz model with a 256-sample window (not built yet, [Extensions](../spec/benchmark-harness.md#extensions-not-built)). One `silero_vad.onnx` serves both rates (`utils_vad.py` at v6.3). There is no native telephone condition (owner, 2026-12-11).
- TEN VAD.
- FireRedVAD, the streaming model Stream-VAD only (owner, 2026-12-10).
- Alkove Cue 1 (`alkove-ai/alkove-cue-1`, Python package `alkove` 0.6.1) (owner, 2026-12-13): the voice activity head, run on raw input and not behind Alkove's isolation model Focus (the card says it is made to run behind it, yet reports raw-microphone numbers). Apache-2.0 weights, Rust engine and package, int8, 1.3 MB, 16 kHz only, steps of 480 samples (30 ms), output one step (30 ms) late, which the adapter declares as 30 ms look-ahead. It is another open-weight, closed-recipe VAD: the card names no paper, training data, labels or training code, and it compares its voice activity only with Silero VAD v6, measured by its author, without saying which 6.x release. Licences checked 2026-12-13: Apache-2.0 for the package and the weights, with no further term. In the 8 kHz and telephone conditions it gets the interpolated audio.
- NVIDIA Frame-VAD Multilingual MarbleNet v2.0 (owner, 2026-12-04): open architecture and training code, partly licensed training data (owner, 2026-12-10). It is a clearly labelled non-causal upper bound: it has no streaming mode, so it runs on the whole file (owner, 2026-12-08). The sentence on training code and data is qualified by a source check of 2026-12-11 (owner, 2026-12-11): the model card says only that NeMo is needed to train; the generic NeMo frame-level VAD training script and its MarbleNet config are public (Apache-2.0, NeMo v2.3.0), but no manifests, label generation or synthetic data of the v2.0 checkpoint were found, and that the script and config are its recipe is unverified. The card lists Fisher (LDC) and AISHELL-2 beside open corpora; the terms of both are not fetched, so "licensed" stands as "terms not fetched".
- pyannote segmentation-3.0, a clearly labelled non-causal upper bound.
- LibriVAD ViT-MFCC, `medium` training size (owner, 2026-12-04 and 2026-12-10): the fully open precedent, a non-causal upper bound labelled like pyannote. It runs as two rows, `librivad-vit` (the NonConcat checkpoint) and `librivad-vit-concat` (the Concat checkpoint) (owner, 2026-12-11). Licences, checked 2026-12-11: the code is MIT at the pinned commit; the Hugging Face dataset, which also holds the checkpoints, is CC BY-NC-SA 4.0, although the paper's dataset table (Table 6 of arXiv v2) says "Open source (MIT)".
- Two trivial references, all-speech and RMS energy (owner, 2026-12-10). The RMS energy reference is the fixed mapping of the [harness spec](../spec/benchmark-harness.md#systems) (owner, 2026-12-11).

OpenVAD itself (PyTorch and the Rust engine) runs through the same adapter interface.

TEN VAD has extra non-OSI conditions (Agora non-compete). Its adapter stays isolated and documents its licence, and its numbers are published (owner, 2026-12-22).

Datasets and third-party weights are never redistributed; see [0024](0024-training-data-licence-policy.md).

Not reference VADs:

- teensy-vad-v6 (Teensy, weights CC BY 4.0, native 8 kHz) is declined as an extra tiny reference (owner, 2026-12-11). Its card names its training data (LibriSpeech, MUSAN, AMI ambience) and code (MIT) and lists a Silero teacher; it is distilled from Silero, whose recipe is closed, and its card reports only its author's own benchmarks.
- RealtimeVAD (KoljaB, MIT, alpha; CHANGELOG head 0.1.1, read 2026-12-11) is Silero plus a rule that compares the audio level with the room's noise every 10 ms and emits an early `pause` event; a `resume` event can take it back, and `end` is Silero's own end. At most it is an optional post-processing rule, and the benchmark scores no post-processing ([0020](0020-evaluation-benchmarks.md#scoring)).

## Consequences

- Dependency conflicts stay inside one adapter.
- Every system is compared through the same files.
- Each adapter has its own lock file to maintain.
- Adapters share one driver, so one chunk loop and one causal hold serve every system; a change to the driver reruns every system, because its source digest is part of the run id.

## Open questions

- How does the Rust engine run through the adapter interface, given that adapters never import `openvad-rs`? Decided with the first OpenVAD adapter ([deferred in the harness spec](../spec/benchmark-harness.md#deferred)).

## References

- Silero VAD 6.3, released 2026-11-23: <https://github.com/snakers4/silero-vad/releases/tag/v6.3> and <https://github.com/snakers4/silero-vad/discussions/821>
- NVIDIA Frame-VAD Multilingual MarbleNet v2.0: <https://huggingface.co/nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0>
- NeMo v2.3.0 frame-level VAD training script and config: <https://github.com/NVIDIA/NeMo/blob/v2.3.0/examples/asr/speech_classification/speech_to_frame_label.py> and <https://github.com/NVIDIA/NeMo/blob/v2.3.0/examples/asr/conf/marblenet/marblenet_3x2x64_20ms.yaml>
- LibriVAD: paper <https://arxiv.org/abs/2512.17281> (Table 6 of v2), dataset and checkpoints <https://huggingface.co/datasets/LibriVAD/LibriVAD>
- FireRedVAD: <https://github.com/FireRedTeam/FireRedVAD>
- Alkove Cue: <https://huggingface.co/alkove-ai/alkove-cue-1>
- teensy-vad-v6: <https://huggingface.co/Teensy/teensy-vad-v6>
- RealtimeVAD: <https://github.com/KoljaB/RealtimeVAD>
