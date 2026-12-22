# alkove

Alkove Cue 1, the voice activity head of Alkove's `alkove-cue-1` model, run through the `alkove` Python package on the
raw input, one row `alkove`.

## Upstream

| | |
|---|---|
| Project | https://huggingface.co/alkove-ai/alkove-cue-1 (model card), https://github.com/alkove-ai/alkove (engine, core and the Python package), https://pypi.org/project/alkove/ |
| Pin | `alkove==0.6.4` (PyPI, uploaded 2026-12-20; sdist SHA-256 `164f159d386df13375f6f861a0bf97100d5cd413c84bcb687ef4e860c0d76831`, the wheels for Linux x86-64 and macOS arm64 are hashed in `uv.lock`); weights at Hugging Face revision `0b404bbf29f3480ad7539de8bcbf36ea4b89a5b5` |
| Code licence | Apache-2.0 (the package, its Rust engine and its core) |
| Weights | `alkove-cue-1.alk`, 1,334,468 bytes, SHA-256 `b5b7b3e239203eac95bb4510ae7a9c057e79959926dfb64665f46eccc1e4d3de`; the revision and hash that `alkove` 0.6.4 pins itself (`crates/core/models.json` of the sdist) |
| Weights licence | Apache-2.0 (card front matter and its "License" section: "Copyright 2026 Eddy Bordi, under the Apache License 2.0, for the weights and this card") |

Licences, read on 2026-12-13 from the repository `alkove-ai/alkove-cue-1` at the pinned revision and on 2026-12-22 from
the sdist: the `LICENSE` of both is the same Apache-2.0 text (identical SHA-256). The sdist's `NOTICE` adds only notices
of third-party parts: GTCRN (MIT; the base of Alkove's Focus model, not of Cue), the Unicode Character Database (Unicode
License v3; the text tables of the wake-word code) and PyO3 with the Rust standard library (Apache-2.0). There is no
non-compete or other extra term, unlike TEN VAD. The package depends on `numpy` alone, runs offline when it is given a
weights directory (`Models.load(..., dir=...)`, which this adapter does) and states "no server, no key, no telemetry".

Alkove Cue is an open-weight, closed-recipe VAD: the card names no paper, training data, labels or training code. The
card compares its voice activity only with Silero VAD v6, measured by its author, and does not say which 6.x release.

## What a pair means

Cue runs the model in steps of 480 samples (30 ms at 16 kHz) and keeps its own state from step to step. The adapter uses
the package's public streaming class, `alkove.Processor(models, cue=True, trace=True)`, whose `trace["cue"]` rows hold
the raw probability of the `vad` head, unrounded and with no state machine applied. Frame `n` (from 0) covers samples
`[480 n, 480 n + 480)` and its probability comes out of step `n + 1`, so `end_sample` is `480 (n + 2)` and
`lookahead_ms` is 30.0.

Sources of the 30 ms: the model card's table ("probability that someone is speaking, 1 step (30 ms) late"),
`alkove-cue-1.json` (`lag_steps` of the `vad` plan is 1, "steps of 30 ms after the audio") and `Cue::step` in
`crates/core/src/cue.rs` of `alkove` 0.6.4, which returns the frame of the step before. It is look-ahead and not only
a delayed output: on 2026-12-22, at chunk 512, replacing the audio from sample `480 (n + 1)` on changed probability `n`
(for n = 0, 1, 5, 10, 20 and 60), and replacing it from `480 (n + 2)` on did not. The standard test
`test_nothing_after_end_sample_changes_a_pair` pins that no probability uses audio past its `end_sample`.

`flush` emits nothing. The partial last step has no probability, and the frame still in the lag has none either, so the
causal hold gives the last frames of a file (at most 60 ms) the last emitted probability. `Processor.end` would score
zeros it pads on.

## Default threshold

0.7: the card's "Suggested decision" says "speech starts when `speech` reaches 0.7", and `SpeechParams.confidence` of
`alkove` 0.6.4 is 0.7 (`crates/core/src/cue.rs`: "tuned behind Focus on the VAD bench's streams"). Upstream ends speech
once the probability has stayed under 0.4 for 600 ms; the harness scores the raw probability at 0.7 and applies none of
that, as for Silero. The card tunes the decision behind Focus (7.75 % missed speech there, 6.95 % on the raw
microphone), so 0.7 is not tuned for this raw-input run.

## Parity with upstream

Checked on 2026-12-22 with `alkove` 0.6.4 on 60 steps of a speech clip (`enroll.wav`, a test fixture of upstream's
repository): the probabilities of the adapter's streaming path at the chunk sizes 512, 320, 160, 97 and 480 are bit for
bit the first 59 of the 66 that `alkove.process(models, pcm, cue=True, trace=True)` gives for the whole recording; its
last 7 rows come from the zeros that `process` appends at the end. Audio that has no power over 4 kHz (decimated to 8
kHz and interpolated back with the package's own resampler) also gave the same probabilities at 512 and at 97 samples.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
# NixOS only: uv's Python does not see the system certificates, so downloads fail without
# export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/alkove --locked
uv run --project benchmarking/adapters/alkove python -m openvad_bench_driver fetch --adapter openvad_adapter_alkove --weights-dir "$OPENVAD_DATA_DIR/models/alkove"
uv run --project benchmarking/adapters/alkove pytest benchmarking/adapters/alkove   # the path matters: without it the root configuration is used
uv run --project benchmarking/adapters/alkove ruff check benchmarking/adapters/alkove
uv run --project benchmarking/adapters/alkove ruff format --check benchmarking/adapters/alkove
```

`just bench-verify alkove` runs the driver's end-sample test (chunk sizes 512, 320 and 97) with the real weights.

## Measured

Peak resident memory on 2026-12-13 (`measure_rss.sh alkove alkove 512 320 160`, streaming `predict` on 11 files of
`librivad-small`): 100.1 MB at chunk 512, 94.5 MB at chunk 320, 95.2 MB at chunk 160.
Those are figures of `alkove` 0.6.1; on 2026-12-22 the package alone, over 20 synthetic files of 20 s, peaked at 39.1 MB
with 0.6.1 and 39.4 MB with 0.6.4.
`peak_rss_mb` is 300 MB: the largest `peak_rss_mb` in the `meta.json` of the workstation's alkove runs of 2026-12-13,
292.6 MB on `librivad-medium`, rounded up to 10 MB. The current runs that
`docs/project/notes/baseline-results.md` reports peak at 286.3 MB on `librivad-medium` and 240.4 MB on `openvad-medium`.

## Notes

- The row runs on the raw input, not behind Alkove's isolation model Focus. The card says Cue is made to run behind
  `alkove-focus-1` and also reports raw-microphone numbers. In the 8 kHz and telephone conditions it gets the
  interpolated 16 kHz audio like every other row at 16 kHz. Cue is 16 kHz only; `reset` refuses any other rate.
- Cue has an input stage of its own: `Cue::step` runs `Band::apply` (`crates/core/src/band.rs`) on every step. It keeps
  a running mean, over the frames of 256 samples whose mean square is above -65 dBFS, of the power over 4,625 Hz in dB
  of the total. It decides after 8 such frames (128 ms), and the mean covers at most about 62 frames (1 s). While the
  mean is under -78 dB it adds faint noise (high-passed over 4 kHz, about -45 dBFS, a fixed pseudo-random sequence) to
  the model's input, because the model "never heard a band empty over 4 kHz" and loses the voice there. The comment in
  `band.rs` puts a phone line brought to 16 kHz at -87 dB at most and wideband audio at -71 dB at least. The stage looks
  only at samples already received, so it adds no look-ahead, and its output is bit for bit the same at every chunk
  size. It does not fire on the benchmark's own renders: on 2026-12-13 the shipped `Band` (the sdist's `band.rs` with a
  test added in a scratch copy) ran over 10 files of `librivad-small` spread over the sorted manifest, as stored and as
  rendered for the 8 kHz and for the telephone condition, and its flag was never set on a render. The mean ended between
  -76.4 and -74.4 dB, 2 to 4 dB above the threshold, where the comment puts a phone line at -87 dB at most (the stored
  audio ended between -36.6 and -12.6 dB). Audio with less power over 4.6 kHz than these renders would trip it; other
  rendered audio, such as the native 8 kHz `simsamu`, was not measured.
- Threads: the engine's pool defaults to one thread (`THREADS` in `crates/engine/src/pool.rs`) and the Python package
  has no call to change it, so every row runs on the calling thread, as the standard test requires.
- Speed: the timed `push` includes the package's own work per call, which turns the result into Python objects (the
  echoed audio of the part, its speech and diagnostic lists and the trace dictionaries) next to the model.
- `Processor` has no reset: `reset` builds a new one over the shared, loaded model. A new one first runs 33 steps of
  zeros (one second) through the network, without a probability and without moving the frame count (`Cue::warm` in
  `cue.rs`, since `alkove` 0.6.3). Without them, Cue hears a voice that already talks at the start of the audio late: on
  11 cuts of upstream's `speech.wav` and `enroll.wav` in the middle of speech, the first probability of 0.7 or more
  came 60 to 120 ms into the file with 0.6.4 and 90 to 870 ms with 0.6.1 (2026-12-22).
- `alkove.Models.load(["cue"], dir=...)` reads the file from the weights directory and checks it against the hash that
  the package pins; it never goes to the network or to `~/.cache/alkove`.
