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
`librivad-small`): 107.8 MB at chunk 512, 99.0 MB at chunk 320. `peak_rss_mb = 130` in `system.toml` is the larger peak
plus 20 percent, rounded up to 10 MB.

## Notes

ONNX Runtime runs with one intra-op and one inter-op thread (the Silero speed baseline of the project).
