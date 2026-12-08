# 0003: Isolated benchmark adapters

Status: Accepted (2026-10-30)

## Context

The reference VADs have conflicting dependencies (pyannote, onnxruntime) and cannot share one environment.

## Decision

Each reference VAD runs as its own uv project under `benchmarking/adapters/<system>/`, with its own lock file. It is not a workspace member.
Each adapter pins the exact upstream version and documents the licence and upstream link.

An adapter may depend on one package of ours, the shared `benchmarking/driver` (the `Detector` protocol, the chunk loop and causal hold), and imports nothing else of ours; adapters and the front still exchange data through files only, as defined in the [benchmark prediction spec](../spec/benchmark-predictions.md) and the [benchmark harness spec](../spec/benchmark-harness.md) (owner, 2026-12-04).
The driver and the front (`benchmarking/bench`) are workspace members; the adapters are not.
Adapters read audio prepared offline and never import `openvad-rs`.

Reference systems:

- WebRTC VAD, the lower bound.
- Silero VAD v6, pinned at 6.3 (owner, 2026-12-04).
- TEN VAD.
- FireRedVAD.
- NeMo MarbleNet v2.0 (owner, 2026-12-04), a clearly labelled non-causal upper bound: it has no streaming mode, so it runs on the whole file (owner, 2026-12-08).
- pyannote, a clearly labelled non-causal upper bound.
- LibriVAD ViT, a clearly labelled non-causal upper bound (owner, 2026-12-04).

OpenVAD itself (PyTorch and the Rust engine) runs through the same adapter interface.

TEN VAD has extra non-OSI conditions (Agora non-compete). Its adapter stays isolated and documents its licence.

Datasets and third-party weights are never redistributed; see [0024](0024-training-data-licence-policy.md).

## Consequences

- Dependency conflicts stay inside one adapter.
- Every system is compared through the same files.
- Each adapter has its own lock file to maintain.
- Adapters share one driver, so one chunk loop and one causal hold serve every system; a change to the driver reruns every system, because its source digest is part of the run id.

## Open questions

- How does the Rust engine run through the adapter interface, given that adapters never import `openvad-rs`? Decided with the first OpenVAD adapter ([deferred in the harness spec](../spec/benchmark-harness.md#deferred)).
