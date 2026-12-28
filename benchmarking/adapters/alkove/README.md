# alkove

Alkove Cue 1, the voice activity head of Alkove's `alkove-cue-1` model, run through the `alkove` Python package on the
raw input, in two rows: `alkove` is fed 16 kHz audio, `alkove-8k` 8 kHz audio that the package resamples itself.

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

`alkove-8k` passes its audio to `alkove.Processor(..., rate=8000)`, which resamples it to 16 kHz (`Resampler` in
`crates/core/src/resample.rs`, a windowed sinc of 24 taps, run `aligned`: output `k` lies on input position `k / 2`, so
no frame moves). Frame `n` covers samples `[240 n, 240 n + 240)` at 8 kHz. The last 16 kHz sample of step `n + 1` lies
between the input samples `240 (n + 2) - 1` and `240 (n + 2)`, and the filter reads 12 samples past the first of them,
so `end_sample` is `240 (n + 2) + 12`, `lookahead_ms` is 31.5 (30 ms and 1.5 ms of the resampler) and
`native_window_samples` is 240. The resampler returns that sample only once one more input sample has arrived, which the
driver counts as buffering (0.125 ms). `_placement.py` computes the positions of both rows, and its test checks them
against the package.

The latencies of the two rows are not like for like. The audio of `alkove` comes from the OpenVAD interpolator, whose
delay is the dataset's `resampler_delay_ms` (2.0625 ms, a column of its own) and not part of the row's latency;
`alkove-8k` carries the delay of its resampler in `lookahead_ms`, and its datasets have no `resampler_delay_ms`. To
compare the pair, add `resampler_delay_ms` to the latency of `alkove`: 60.1 ms (58 and 2.1) against 60 ms at chunks of
32 ms, 42.1 ms (40 and 2.1) against 50 ms at 20 ms. The two rows never stand in one results file; the baseline results
(`docs/project/notes/baseline-results.md`) put them in one table. Compare `alkove` in the
results of `<base>-8k` or `<base>-tel` with `alkove-8k` in those of `<base>-8k-native` or `<base>-tel-native`, and
`simsamu` with `simsamu-8k-native`; each pair has the same files, labels and bootstrap units.

The model's features leave out the last 40 samples (2.5 ms) of a step, so a probability does not react to the very end
of the audio before its `end_sample`, in either row; the declared figures count the whole step.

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
The probabilities of `alkove-8k` are bit for bit those of `alkove` on `alkove.resample(audio, 8000, 16000)`, which
`tests/openvad_adapter_alkove/_placement.py` pins in `just check-adapters`.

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

`just bench-verify alkove` runs the driver's end-sample test (chunk sizes 512, 320 and 97) with the real weights;
`just bench-verify alkove-8k` runs it on `librivad-small-8k-native` (256, 160 and 97 samples at 8 kHz). Both rows use
the one weights file. `alkove-8k` runs only on the native 8 kHz datasets (`<base>-8k-native`, `<base>-tel-native`,
`simsamu-8k-native`), so `just bench --system alkove-8k` needs a `--dataset`.

## Measured

Peak resident memory on 2026-12-22 (streaming `predict` on 6 files cut from upstream's `speech.wav` and `enroll.wav`):
83.1 MB for `alkove` at chunk 512, 76.4 MB for `alkove-8k` at chunk 160. The package alone peaks at 39.4 MB over 20
synthetic files of 20 s. In the benchmark runs of 2026-12-23 (phobos) `alkove` peaks at 282.2 MB and `alkove-8k` at
281.4 MB, except on `ava`, whose long recordings take every system over 1 GB (`alkove`: 1,614 MB). `peak_rss_mb` is
300 MB, from 292.6 MB on `librivad-medium` with `alkove` 0.6.1.

## Notes

- The row runs on the raw input, not behind Alkove's isolation model Focus. The card says Cue is made to run behind
  `alkove-focus-1` and also reports raw-microphone numbers. In the 8 kHz and telephone conditions `alkove` gets the
  interpolated 16 kHz audio like every other row at 16 kHz, and `alkove-8k` the same signal before the interpolation.
  `reset` refuses any rate but the row's.
- Cue has an input stage of its own: `Cue::step` runs `Band::apply` (`crates/core/src/band.rs`) on every step. It keeps
  a running mean, over the frames of 256 samples whose mean square is above -65 dBFS, of the power over 4,625 Hz in dB
  of the total. It decides after 8 such frames (128 ms), and the mean covers at most about 62 frames (1 s). While the
  mean is under -78 dB it adds faint noise (high-passed over 4 kHz, about -45 dBFS, a fixed pseudo-random sequence) to
  the model's input, because the model "never heard a band empty over 4 kHz" and loses the voice there. The comment in
  `band.rs` puts a phone line brought to 16 kHz at -87 dB at most and wideband audio at -71 dB at least. The stage looks
  only at samples already received, so it adds no look-ahead, and its output is bit for bit the same at every chunk
  size.
- How often that stage is on depends on the resampler, which is why there are two rows. Audio from the OpenVAD
  interpolator lies near the threshold. The shipped `Band` (the sdist's `band.rs` with a test added in a scratch copy)
  never fired on 10 files of `librivad-small` rendered for the 8 kHz and the telephone condition (2026-12-13; the mean
  ended between -76.4 and -74.4 dB). The other figures come from a numpy reimplementation (2026-12-22), not from the
  compiled code. On 10 files of `librivad-small`, taken and rendered the same way, it gives what the shipped `Band`
  gave: never on, and a mean that ends between -76.4 and -74.4 dB. It was on at some point in 58 of the 61 `simsamu`
  recordings, for a median of 2.1 % and at most 18.2 % of the sounding time, and on `speech.wav` and `enroll.wav` for
  0 % and 16 to 26 %. Behind Alkove's own resampler, as in `alkove-8k`, it is on for 95 to 99 % of the sounding time of
  the same 10 files, which is every frame after the first 7, and for 97 to 98 % of the two clips.
- The shipped `Band` agrees with the reimplementation where the stage is on. On 2026-12-23 the sdist's `band.rs`,
  compiled with `rustc` beside its `math.rs` and `js.rs` and given a printout per frame in a scratch copy, set the same
  flag as the reimplementation on every sounding frame of these, with running means within 1e-10 dB:
  - `simsamu/dj_2022_voisin_covid`, the recording with the largest share behind the OpenVAD interpolator: 11,642 frames
    of the 16 kHz audio, on for 18.2 %, the flag changing 86 times, and 11,632 frames of the audio of
    `simsamu-8k-native` through `alkove.resample`, on for 99.9 %;
  - `LibriSpeech/test-clean/Babble_noise/-5/1089-134686-0000` and
    `LibriSpeechConcat/test-clean/Transport_noise/5/908-31957-0006_+_0007` of `librivad-small`, the 8 kHz condition
    through `alkove.resample`: 652 and 913 frames, on for 98.9 % and 99.2 %.

  This runs the package's source, not the binary of its wheel, which does not give the flag out.
- Threads: the engine's pool defaults to one thread (`THREADS` in `crates/engine/src/pool.rs`) and the Python package
  has no call to change it, so every row runs on the calling thread, as the standard test requires.
- Speed: the timed `push` includes the package's own work per call, which turns the result into Python objects (the
  echoed audio of the part, its speech and diagnostic lists and the trace dictionaries) next to the model.
- `Processor` has no reset: `reset` builds a new one over the shared, loaded model. A new one first runs 33 steps of
  zeros (one second) through the network, without a probability and without moving the frame count (`Cue::warm` in
  `cue.rs`), so that Cue hears a voice that already talks at the start of the audio: on 11 cuts of upstream's
  `speech.wav` and `enroll.wav` in the middle of speech, the first probability of 0.7 or more came 60 to 120 ms into
  the file (2026-12-22). This runs in `reset`, which `--speed` does not time.
- `alkove.Models.load(["cue"], dir=...)` reads the file from the weights directory and checks it against the hash that
  the package pins; it never goes to the network or to `~/.cache/alkove`.
