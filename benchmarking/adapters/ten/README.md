# ten

TEN VAD through the `ten-vad` wheel, one row `ten`. **This adapter stays isolated** (ADR 0003): TEN VAD is not under a
plain OSI licence. Nothing outside `benchmarking/adapters/ten/` imports or vendors it.

## Upstream

| | |
|---|---|
| Project | https://github.com/TEN-framework/ten-vad |
| Pin | `ten-vad==1.0.6.10` (`ten_vad-1.0.6.10-py3-none-any.whl`, SHA-256 `63c7db943d432b6d641f51bc8d1931c68302aee2da8e6a92d2ff33aee3828150`); depends on numpy only |
| Code licence | Apache-2.0 with additional conditions (below) |
| Weights | embedded in `libten_vad` inside the wheel; nothing is downloaded |
| Weights licence | the same licence as the code |

## Licence conditions (Agora)

The licence is Apache-2.0 plus the following conditions, quoted from the `LICENSE` file inside the pinned wheel
(Copyright © 2025 Agora):

> The ten-vad is licensed pursuant to the Apache License v2.0(provided for your convenience below), with the following
> additional conditions. You may reproduce, prepare Derivative Works of, publicly display, publicly perform,
> sublicense, distribute, or otherwise make available (together, "Deploy") the ten-vad, for commercial or
> non-commercial purposes, provided that you agree to abide by the terms below:
>
> 1. You may not Deploy the ten-vad in a way that competes with Agora's offerings and/or that allows others to compete
>    with Agora's offerings, including without limitation enabling any third party to develop or deploy Applications.
> 2. You may Deploy the ten-vad solely to create and enable deployment of your Application(s) solely for your benefit
>    and the benefit of your direct End Users. If you prefer, you may include the following notice in the documentation
>    of your Application(s): "Powered by ten-vad".
> 3. Derivative Works of the ten-vad remain subject to this Open Source License.
> 4. "End Users" shall mean the end-users of your Application(s) who access the ten-vad solely to the extent necessary
>    to access and use the Application(s) you create or deploy using ten-vad.
> 5. "Application(s)" shall mean your software programs designed or developed by using the ten-vad or where deployment
>    is enabled by the ten-vad.
> 6. Note that the project contains derived code from other open source project with BSD-3-Clause and BSD-2-Clause
>    license, refer to the "NOTICES" file in the root directory for detailed information.

The wheel's `NOTICES` names code derived from LPCNet: `lpcnet_enc.c` (BSD-2-Clause) and LPCNet (BSD-3-Clause).

This benchmark runs the wheel on the owner's own machines to measure it and does not redistribute it.
TEN VAD is benchmarked and its adapter is part of the harness. Whether TEN numbers are published is not decided
yet; the owner decides it later.
Re-read the `LICENSE` of the pinned release before any change here.

## What a pair means

`TenVad(hop_size=256, threshold=0.5).process(hop)` takes exactly one hop of `int16` samples, here 256 (16 ms at 16 kHz),
and returns `(probability, flag)`; the flag is `probability > threshold` and is ignored. The adapter buffers the pushed
chunks to hops and emits `(hop end, probability)`.
The hop size is configurable: upstream's README names 160 and 256 samples as the optimised ones, and 256 is the wrapper
default.

- `end_sample` is the hop end: poisoning every sample after a hop end does not change that hop's probability (checked).
- `lookahead_ms` is 0: upstream documents no look-ahead.
- A tail shorter than one hop is dropped, as in upstream's `examples/test.py` (release commit `131e151`).

## Default threshold

0.5: upstream's README says "the default threshold of 0.5 is used to generate binary speech indicators" and that it needs
tuning for a use case; the wrapper default is `threshold=0.5`.

## Parity with upstream

Checked on 2026-12-08 with `ten-vad` 1.0.6.10. The reference is the loop of upstream's `examples/test.py` (release commit
`131e151`): a fresh `TenVad(256, 0.5)` per file over `len // 256` hops of `int16`. The adapter ran through the driver's
`stream_file` in chunks of 512, 320 and 97 samples, one detector reused over three `librivad-small` files (first, middle
and last manifest row). All 9 comparisons were identical in pair count, `end_sample` and probability. The samples of these
files are on the `int16` grid, so the adapter's conversion is lossless there.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/ten --locked
uv run --project benchmarking/adapters/ten pytest benchmarking/adapters/ten
uv run --project benchmarking/adapters/ten ruff check benchmarking/adapters/ten
uv run --project benchmarking/adapters/ten ruff format --check benchmarking/adapters/ten
```

`just bench-verify ten` runs the driver's end-sample test with chunk sizes 512, 320 and 97.

## Measured

Peak resident memory: 81.1 MB at most (2026-12-08; streaming `predict` on 11 `librivad-small` files, chunks 512 and 320,
72.9 to 81.1 MB).
On 2026-12-12 `peak_rss_mb` was raised from 100 to 310 MB: the largest `peak_rss_mb` in the `meta.json` of the first
baseline runs (`librivad-medium` and `openvad-medium`) was 302 MB on the workstation and 281 MB on phobos
(`docs/project/notes/baseline-results.md`), rounded up to 10 MB.

Speed figures for `ten` include the adapter's own work (float to `int16`, buffering, the return-code check): 5 to 10
percent over a bare `process` loop per hop at chunk 512 (3 to 8 microseconds on 66 to 82). Indicative only: 2026-12-08,
Ryzen 9 7900X, `powersave` governor, boost on, one pinned core, thread CPU time, best of 60, load average about 70.

## Notes

- 16 kHz only: `reset` refuses other rates, and upstream's README says other rates must be resampled to 16 kHz. The 8 kHz
  conditions are deferred in the [harness spec](../../../docs/project/spec/benchmark-harness.md).
- The upstream wrapper drops the return code of `ten_vad_process`. The adapter sets a ctypes `errcheck` on it, so a
  non-zero return code raises `RuntimeError`.
- Linux x86_64 needs `libc++.so.1` and `libc++abi.so.1`. `nix develop` provides them through the flake devShell.
  Without Nix, install them (Debian: `apt install libc++1`).
- On NixOS outside the devShell, numpy also needs `libstdc++`, so `libc++` alone is not enough. With a shell that
  already lists `libstdc++` in `LD_LIBRARY_PATH`, put `libc++` in FRONT of it and never replace the variable:
  `export LD_LIBRARY_PATH="$(nix build nixpkgs#llvmPackages.libcxx --no-link --print-out-paths)/lib:$LD_LIBRARY_PATH"`.
- The library starts no threads of its own (the thread count of the process is unchanged by `TenVad`).
