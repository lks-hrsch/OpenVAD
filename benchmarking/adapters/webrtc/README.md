# webrtc

WebRTC VAD through `py-webrtcvad`; four rows, `webrtc-m0` to `webrtc-m3`, one per aggressiveness mode (3 is the most aggressive).
The output is 0 or 1, so the harness reports no AUC, AP, EER or minDCF for these rows.

## Upstream

| | |
|---|---|
| Project | https://github.com/wiseman/py-webrtcvad |
| Pin | `webrtcvad==2.0.10` (sdist only on PyPI, SHA-256 `f1bed2fb25b63fb7b1a55d64090c993c9c9167b28485ae0bcdd81cf6ede96aea`); needs a C compiler |
| Code licence | MIT (py-webrtcvad); the vendored WebRTC C sources are BSD-3-Clause |
| Weights | none: the decision logic is compiled into the wheel |
| Weights licence | none |

`webrtcvad` imports `pkg_resources` at import time; setuptools 82 removed it, so the adapter pins `setuptools==80.10.2`.

## What a pair means

The native frame is 30 ms (480 samples at 16 kHz), the longest the C code accepts. The adapter buffers the pushed chunks
and emits `(frame end, 1.0 or 0.0)` per 480 samples. The decision uses the current frame and state built from earlier
audio, including a hang-over after speech; no later audio, so `end_sample` is the frame end and `lookahead_ms` is 0
(`is_speech` takes exactly one frame).
A tail shorter than 480 samples is dropped; the causal hold carries the last decision over it.

## Default threshold

None: the output is 0 or 1. 0.5 is used, which thresholds it without loss.

## Parity with upstream

Checked on 2026-12-09 with `webrtcvad` 2.0.10 on three real `librivad-small` files (39,760, 258,901 and 273,400 samples).
The reference is a plain upstream loop: `webrtcvad.Vad(mode).is_speech` over consecutive 480-sample frames of the file's
16-bit samples. The adapter got each file read-only in chunks of 512, 320 and 97 samples, in each of the four modes: all
36 streams gave the same 0.0 or 1.0 as the loop at every frame (82, 539 and 569 frames). The cache holds the files as float32 WAV,
and every sample times 32768 is a whole number, so the adapter's int16 conversion returns the original samples exactly.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/webrtc --locked
uv run --project benchmarking/adapters/webrtc pytest benchmarking/adapters/webrtc
uv run --project benchmarking/adapters/webrtc ruff check benchmarking/adapters/webrtc
uv run --project benchmarking/adapters/webrtc ruff format --check benchmarking/adapters/webrtc
```

`just bench-verify webrtc-m0` (and `m1` to `m3`) runs the driver's end-sample test with chunk sizes 512, 320 and 97.

## Measured

Peak resident memory: 82.7 MB at most (2026-12-08; streaming `predict` on 11 `librivad-small` files, `webrtc-m0` and
`webrtc-m3` at chunks 512 and 320, 73.2 to 82.7 MB).
`peak_rss_mb` is 300 MB. The baseline runs on phobos (`docs/project/notes/baseline-results.md`) peak across `webrtc-m0` to
`m3` at 309 MB (`librivad-medium`), 238 MB (`openvad-medium`) and 294 MB (8 kHz and telephone conditions), so the budget
is 9 MB below the largest peak; it is set again with the native 8 kHz rows
([harness spec](../../../docs/project/spec/benchmark-harness.md#deferred)).

## Notes

On macOS the sdist needs the Xcode command-line tools; on a machine without a compiler the maintained binary fork
`webrtcvad-wheels` carries the same C code, but it is a different pin and needs the owner's approval first.
