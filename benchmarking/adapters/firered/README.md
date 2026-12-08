# firered

FireRedVAD Stream-VAD, one row `firered`: a causal DFSMN (567,937 parameters, look-back order 20, look-ahead order 0)
with per-layer caches, on PyTorch CPU.

## Upstream

| | |
|---|---|
| Project | https://github.com/FireRedTeam/FireRedVAD, paper arXiv 2603.10420 |
| Pin | `fireredvad==0.0.2` (wheel SHA-256 `7aca392e5d6ab22add80f5920561928bf2cd4adc7474b6d20952257941a11cf5`), `torch==2.11.0` |
| Code licence | Apache-2.0 |
| Weights | Hugging Face `FireRedTeam/FireRedVAD` at revision `7990aaccc6b7aec1e527743bd30201f2c4a03b8c`, not gated: `Stream-VAD/model.pth.tar` (2,283,513 bytes, SHA-256 `ec88a8ae8ac5f004cdbd20c1eac4a9e9d12067c3d51ac5b141afa1f921fb59c9`) and `Stream-VAD/cmvn.ark` (1,311 bytes, SHA-256 `c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473`) |
| Weights licence | Apache-2.0 |

`model.pth.tar` is a pickle (`torch.load(weights_only=False)` inside upstream's `from_pretrained`). The adapter checks both
SHA-256 values before loading anything. Inside the 0.0.2 wheel `fireredvad.__version__` still says 0.0.1.

## What a pair means

Kaldi fbank (25 ms window, 10 ms shift, 80 mel bins, `snip_edges`, no dither, int16-scale samples) with the CMVN of
`cmvn.ark`, one model call per feature frame, as upstream's framewise streaming loop does (`bin/stream_vad.py`,
`vad_framewise`). The probability is the model's sigmoid output for that frame. Frame t covers samples
`[160 t, 160 t + 400)` and is emitted when its last sample has arrived: `end_sample = 160 t + 400`. `lookahead_ms = 0`:
the streaming model has look-ahead order 0 (paper section 4.3; `N2 = 0` in the checkpoint). A partial last window is
dropped, as upstream does.

The only state between frames is the model's per-layer look-back caches, which `reset` drops; the fbank is rebuilt on
every call.

## Default threshold

0.5: paper section 7.2 ("a fixed posterior threshold of 0.5 for all neural VAD models") and
`FireRedStreamVadConfig.speech_threshold = 0.5`. The upstream README and the `stream_vad.py` command line use 0.4, and
`set_mode` offers 0.3 to 0.9.

The harness scores the raw frame probability. Upstream's post-processor (paper section 4.4) applies its threshold to a
5-frame moving average and then runs a state machine (`min_speech_frame` 8, `min_silence_frame` 20, `pad_start_frame` 5,
`max_speech_frame` 2000); neither the smoothing nor the state machine is applied here. Its public result object also
rounds the probability to three decimals, which is why the adapter calls `audio_feat.extract` and `vad_model.forward`
itself.

## Parity with upstream

Checked on 2026-12-08 with `fireredvad` 0.0.2 and `torch` 2.11.0+cpu, by scratch scripts that are not committed. The
reference is upstream's own `vad_framewise` function, unmodified, with the unrounded probability recorded where it is
handed to the post-processor. Ten `librivad-small` files spread over the sorted cache, and the first one again on the
same detector, each as a 16-bit WAV copy for upstream (the cached files are float32 on the 16-bit grid, which
`sf.read(dtype="int16")` does not scale) and as read-only chunks of 320, 512 and 97 samples for the adapter. All 33
comparisons had the same frame count, the same `end_sample` values and exactly equal probabilities (18,047 frames per
chunk size). Upstream's chunkwise (10 frames) and full-file modes differ from both by at most 8.3e-7, since they run
many frames in one model call. On 20 s of Gaussian noise, `detect_full` equals the adapter's output rounded to three
decimals on all 1,998 frames.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
# NixOS only: uv's Python does not see the system certificates, so downloads fail without
# export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/firered --locked
uv run --project benchmarking/adapters/firered python -m openvad_bench_driver fetch --adapter openvad_adapter_firered --weights-dir "$OPENVAD_DATA_DIR/models/firered"
uv run --project benchmarking/adapters/firered pytest benchmarking/adapters/firered   # the path matters: without it the root configuration is used
uv run --project benchmarking/adapters/firered ruff check benchmarking/adapters/firered
uv run --project benchmarking/adapters/firered ruff format --check benchmarking/adapters/firered
```

`just bench-verify firered` runs the driver's end-sample test (chunk sizes 512, 320 and 97) with the real weights.

## Measured

Peak resident memory on 2026-12-08 (`measure_rss.sh firered firered 512 320`, streaming `predict` on 11 files of
`librivad-small`): 255.9 MB at chunk 512, 248.0 MB at chunk 320. `peak_rss_mb = 310` in `system.toml` is the larger peak
plus 20 percent, rounded up to 10 MB.

## Notes

One thread: `torch.set_num_threads(1)` and `torch.set_num_interop_threads(1)`.
