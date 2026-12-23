# openvad

Our own model, the canonical PyTorch module of [`inferencing/openvad`](../../../inferencing/openvad), streamed on the CPU. It provides the row `openvad-pytorch`: the name says that every number of it, the speed above all, is that of the PyTorch model and not of the Rust engine.

## Upstream

| | |
|---|---|
| Project | this repository |
| Pin | the model source (part of the run id) and one weights file |
| Code licence | MPL-2.0 |
| Weights | `$OPENVAD_DATA_DIR/models/openvad/model.safetensors`, written by a training run; not downloaded, not in Git |
| Weights licence | MPL-2.0 ([ADR 0024](../../../docs/project/adr/0024-training-data-licence-policy.md)) |

The adapter imports the model package by path and never copies it, the one exception to the rule that an adapter imports no other code of ours ([ADR 0003](../../../docs/project/adr/0003-isolated-benchmark-adapters.md)).

## What a pair means

The model takes a stride of 256 samples per call (window 512). Output k sees the audio before sample `256 (k + 1)` and nothing later (`OpenVAD.forward`), so `end_sample = 256 (k + 1)` and `lookahead_ms = 0`.
A tail shorter than a stride gives no pair, as in the offline forward pass.
The harness chunk is buffered, so every chunk size gives the same probabilities.

## Default threshold

0.5: none is tuned yet.

## Evaluating a checkpoint

No trained weights exist yet, so `weights_sha256` in `system.toml` and `WEIGHTS_SHA256` in `adapter.py` are zeros and every file is refused. To evaluate one:

1. `sha256sum $OPENVAD_DATA_DIR/runs/<name>/model.safetensors`
2. Write that hash into both places and commit. The hash comes first: with a file in place that is not the pinned one, a bare `just bench` plans the job and it fails.
3. `mkdir -p $OPENVAD_DATA_DIR/models/openvad && cp $OPENVAD_DATA_DIR/runs/<name>/model.safetensors $OPENVAD_DATA_DIR/models/openvad/`
4. `just bench-fetch openvad-pytorch` checks the file against the pin.

The run id covers the weights hash, the adapter, the driver, the lock and the source of `inferencing/openvad` (`model_source` in `system.toml`), so another file or a changed model never reuses stored predictions.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/openvad --locked
uv run --project benchmarking/adapters/openvad pytest benchmarking/adapters/openvad   # the path matters: without it the root configuration is used
uv run --project benchmarking/adapters/openvad ruff check benchmarking/adapters/openvad
uv run --project benchmarking/adapters/openvad ruff format --check benchmarking/adapters/openvad
```

The standard tests in `tests/openvad_adapter_openvad/adapter.py` need the pinned weights and skip without them; `just check-adapters` does not require them while the pin is zeros.
The other tests make their own seeded random weights.

`just bench-verify openvad-pytorch` runs the driver's end-sample test (chunk sizes 512, 320 and 97) with the real weights.

## Measured

Peak resident memory on 2026-12-22 (`measure_rss.sh openvad openvad-pytorch 512 320`, streaming `predict` on 10 files with the lengths of `librivad-small` files, synthetic audio and seeded random weights): 253.2 MB at chunk 512, 239.9 MB at chunk 320.
`peak_rss_mb` is 310 MB; measure again with the first trained checkpoint.
Both values were taken while a benchmark campaign loaded the machine; this affects time, not memory.

## Notes

The model package pins `torch==2.14.1`; the adapter takes the CPU wheels on Linux, and `override-dependencies` in `pyproject.toml` keeps the root workspace's CUDA index out of its lock.
The torch run time is one thread: `torch.set_num_threads(1)` and `torch.set_num_interop_threads(1)`.
