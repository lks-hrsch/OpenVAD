# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Where Cue's probabilities lie in the audio the adapter is fed, in samples at that audio's rate."""

MODEL_RATE = 16_000
PHONE_RATE = 8_000  # resampled to MODEL_RATE by the package
STEP_MS = 30  # one model call, 480 samples at the model's rate
LAG_STEPS = 1  # `lag_steps` of the `vad` plan in alkove-cue-1.json: a probability comes out one step after its frame
# how far the package's resampler reads past an input position: half of its 24 taps (crates/core/src/resample.rs). It
# places its output on the input without a shift, so this is a wait and moves no frame
RESAMPLER_REACH = 12


def step_samples(rate: int) -> int:
    return STEP_MS * rate // 1000


def check_rate(rate: int) -> None:
    """Only these rates have a row; the reach of the package's resampler is another one at any other ratio."""
    if rate not in (MODEL_RATE, PHONE_RATE):
        raise ValueError(f"Alkove Cue has rows for {PHONE_RATE} and {MODEL_RATE} Hz audio, got {rate}")


def _reach(rate: int) -> int:
    check_rate(rate)
    return 0 if rate == MODEL_RATE else RESAMPLER_REACH


def end_sample(n: int, rate: int) -> int:
    """One past the last sample that the probability of frame `n` (from 0) reads: the end of the step after the frame,
    plus the resampler's reach."""
    return step_samples(rate) * (n + 1 + LAG_STEPS) + _reach(rate)


def lookahead_ms(rate: int) -> float:
    """From the end of a frame to its `end_sample`."""
    return 1000 * (LAG_STEPS * step_samples(rate) + _reach(rate)) / rate
