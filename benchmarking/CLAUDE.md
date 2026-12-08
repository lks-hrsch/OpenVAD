# benchmarking

- `bench/` (package `openvad_bench`: preparation, scheduling, scoring) and `driver/` (package `openvad_bench_driver`: the `Detector` protocol, chunk loop, causal hold, timer, writer) are uv workspace members, so their tests run in `just check`. Layout, commands and rules: the [benchmark harness spec](../docs/project/spec/benchmark-harness.md).
- Each adapter is its own uv project under `benchmarking/adapters/<adapter>/` with its own `uv.lock` and is not a workspace member ([ADR 0003](../docs/project/adr/0003-isolated-benchmark-adapters.md)). The root ruff and basedpyright skip `benchmarking/adapters`; each adapter runs `ruff check`, `ruff format --check` and its tests in its own environment.
- An adapter depends on the driver by path (`openvad-bench-driver = { path = "../../driver", editable = true }`) and imports no other code of ours. Adapters and the front exchange data through files only. The format is in the [benchmark prediction spec](../docs/project/spec/benchmark-predictions.md).
- "Identical chunks": the harness pushes the same fixed chunk (512 or 320 samples) into every adapter and each adapter buffers internally to its model's native call size. Outputs off the 10 ms grid are mapped by causal hold. Algorithmic latency (buffering delay plus look-ahead) is reported per system.
- Every system except the non-causal upper bounds (pyannote, LibriVAD ViT and NeMo MarbleNet, which run on the whole file) runs causally. Look-ahead is allowed and counts as algorithmic latency.
- Resampled audio comes from the offline data preparation script (the 8 and 16 kHz conversions use the one OpenVAD resampler via `openvad-rs`; other rates use ffmpeg, [ADR 0009](../docs/project/adr/0009-native-16khz-and-one-resampler.md)). Adapters read prepared files and never import `openvad-rs`. The upsampling per system is recorded in the metadata.
- ONNX Runtime is allowed here only. PyTorch adapters take CPU wheels from `https://download.pytorch.org/whl/cpu` in their own `[tool.uv.sources]`.
- Everything here runs on CPU, one thread per adapter process, pinned on Linux. Timing numbers come from the reference CPU only.
- `$OPENVAD_BENCH_CACHE` (default `/tmp/openvad-bench`) holds the cached audio as temporary local copies, never on the share; `just bench-prepare <dataset>` refills it after a reboot.
- Recipes: `just bench`, `just bench-prepare <dataset>`, `just bench-fetch <system>`, `just bench-verify <system>`.
- The TEN VAD adapter stays isolated: it has extra non-OSI conditions (Agora non-compete). Document its licence in the adapter.
- Never redistribute or commit third-party weights, data, predictions or per-file results. Scripts fetch them.
