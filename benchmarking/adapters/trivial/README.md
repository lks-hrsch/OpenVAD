# trivial

TODO one sentence: what the system is and which rows this adapter provides.

## Upstream

| | |
|---|---|
| Project | TODO link |
| Pin | TODO exact version or commit |
| Code licence | TODO |
| Weights | TODO source, revision, SHA-256 (or "none: embedded in the library") |
| Weights licence | TODO |

## What a pair means

TODO the native window and hop, what the probability describes, and therefore `end_sample` (one past the last
input sample the probability depends on) and `lookahead_ms` (how far `end_sample` lies past the end of the audio the
probability describes), each with its upstream source (paper section, model card line or code path).

## Default threshold

TODO the value and where upstream documents it, or "none documented: 0.5".

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
# NixOS only: uv's Python does not see the system certificates, so downloads fail without
# export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/trivial --locked
uv run --project benchmarking/adapters/trivial python -m openvad_bench_driver fetch --adapter openvad_adapter_trivial --weights-dir "$OPENVAD_DATA_DIR/models/trivial"
uv run --project benchmarking/adapters/trivial pytest benchmarking/adapters/trivial   # the path matters: without it the root configuration is used
uv run --project benchmarking/adapters/trivial ruff check benchmarking/adapters/trivial
uv run --project benchmarking/adapters/trivial ruff format --check benchmarking/adapters/trivial
```

`just bench-verify <row>` runs the driver's end-sample test (chunk sizes 512, 320 and 97) with the real weights.

## Measured

TODO peak resident memory (MB) from a streaming `predict` run on 10 files, and the date.

## Notes

TODO anything a person installing this must know.
