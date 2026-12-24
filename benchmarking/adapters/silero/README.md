# silero

Silero VAD 6.3, ONNX model on ONNX Runtime, one row `silero`.

## Upstream

| | |
|---|---|
| Project | https://github.com/snakers4/silero-vad |
| Pin | tag v6.3 (commit `63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01`); ONNX Runtime `onnxruntime==1.32.0` |
| Code licence | MIT |
| Weights | `silero_vad.onnx`, 2,204,103 bytes, SHA-256 `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`, the same bytes as in the PyPI wheel `silero-vad` 6.3 |
| Weights licence | MIT |

The PyPI package `silero-vad` hard-depends on PyTorch (`onnxruntime` is only an extra), so this adapter does not install
it: it downloads the ONNX file from the pinned commit and re-implements `OnnxWrapper` (context and state handling) in numpy.

## What a pair means

One probability per 512-sample window (32 ms at 16 kHz). Every call gets the last 64 samples of the previous input as
context plus the 512 new samples, and a `(2, 1, 128)` state; the context and state start at zero. The model sees nothing
after the window, so `end_sample` is the window end and `lookahead_ms` is 0. The tail shorter than 512 samples is scored
zero-padded at `flush`, as upstream's `get_speech_timestamps` pads its last chunk, with `end_sample` = the file length.

## Default threshold

0.5: `get_speech_timestamps(threshold=0.5)` and `VADIterator(threshold=0.5)` in `src/silero_vad/utils_vad.py`; upstream's
docstring says '"lazy" 0.5 is pretty good for most datasets'.

The harness scores the raw probability at 0.5; upstream's `get_speech_timestamps` also applies an exit threshold of 0.35
(`threshold - 0.15`), `min_speech_duration_ms` 250, `min_silence_duration_ms` 100 and `speech_pad_ms` 30, which are not
applied here.

## Parity with upstream

Checked on 2026-12-08 with `silero-vad` 6.3, `onnxruntime` 1.32.0 and `torch` 2.11.0+cpu. The reference is the
probabilities recorded inside upstream's own `get_speech_timestamps` loop, with the model from
`load_silero_vad(onnx=True)`. The adapter got three real `librivad-small` files, and the first one again on the same
detector, as read-only chunks of 320, 512 and 97 samples followed by `flush`. All 12 comparisons were identical in their
float32 bytes, the zero-padded tail included. A separate run on 20 s of Gaussian noise matched `OnnxWrapper` bit for bit
over 625 windows.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
# NixOS only: uv's Python does not see the system certificates, so downloads fail without
# export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/silero --locked
uv run --project benchmarking/adapters/silero python -m openvad_bench_driver fetch --adapter openvad_adapter_silero --weights-dir "$OPENVAD_DATA_DIR/models/silero"
uv run --project benchmarking/adapters/silero pytest benchmarking/adapters/silero
uv run --project benchmarking/adapters/silero ruff check benchmarking/adapters/silero
uv run --project benchmarking/adapters/silero ruff format --check benchmarking/adapters/silero
```

`just bench-verify silero` runs the driver's end-sample test with chunk sizes 512, 320 and 97.

## Measured

Peak resident memory on 2026-12-08 (`measure_rss.sh silero silero 512 320`, streaming `predict` on 11 files of
`librivad-small`): 107.8 MB at chunk 512, 99.0 MB at chunk 320.
`peak_rss_mb` is 300 MB. The baseline runs on phobos (`docs/project/notes/baseline-results.md`) peak at 306 MB
(`librivad-medium`) and 254 MB (`openvad-medium`), so the budget is 6 MB below the largest peak; it is set again with
the native 8 kHz row ([harness spec](../../../docs/project/spec/benchmark-harness.md#deferred)).

## Notes

ONNX Runtime runs with one intra-op and one inter-op thread (the Silero speed baseline of the project).

`reset` refuses any rate but 16 kHz. Silero's native 8 kHz row (`silero-8k`, 256-sample window, 32-sample context) is
not built. The datasets it would read exist: the audio of the 8 kHz condition is prepared both upsampled to 16 kHz
(`<base>-8k`, which this adapter's row reads) and at 8 kHz (`<base>-8k-native`)
([harness spec](../../../docs/project/spec/benchmark-harness.md#native-8-khz-datasets)).
