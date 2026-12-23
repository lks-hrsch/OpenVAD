# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Packet-loss concealment: what a telephone receiver plays when packets are missing.

`fill_zeros` plays silence, `conceal` repeats the last pitch period. The repetition works in the manner of ITU-T G.711
Appendix I, written from a description of the behaviour and not from any implementation. The appendix delays its output
to smooth the audio before a gap. This version adds no delay: it only smooths inside the gap and after it.
"""

import numpy as np


_SHORTEST_MS, _LONGEST_MS = 5, 15  # pitch periods, 200 to 66 Hz
_FULL_MS, _SILENT_MS = 10, 60  # the level falls between these two times after the start of a gap
_FADE_MS = 4


def _pitch_period(history: np.ndarray, shortest: int, longest: int) -> int:
    """The lag with the highest normalised autocorrelation of the part of `history` that follows its first `longest`
    samples; the shortest one if several tie, as in silence."""
    window = history[longest:]
    earlier = history[: len(history) - shortest]
    dots = np.correlate(earlier, window, "valid")[::-1]
    # The energy of `window` is the same for every lag, so it does not move the maximum.
    energies = np.correlate(earlier**2, np.ones_like(window), "valid")[::-1]
    return shortest + int(np.argmax(dots / np.sqrt(np.maximum(energies, np.finfo(np.float32).tiny))))


def _next_period(history: np.ndarray, ms: int) -> np.ndarray:
    """The last pitch period of `history`, its first quarter blended so that it continues the last sample."""
    period = _pitch_period(history, _SHORTEST_MS * ms, _LONGEST_MS * ms)
    cycle = history[-period:].copy()
    quarter = period // 4
    # The cycle starts where the sample one period ago went on, off by `step` from the last one. Every repetition
    # ends on that same last sample, so this one blend also closes the joins between repetitions.
    step = history[-1] - history[-period - 1]
    lo, hi = cycle.min(), cycle.max()
    cycle[:quarter] += step * np.arange(quarter, 0, -1) / (quarter + 1)
    # The blend of a rough join can pass the peak of what it blends. The last sample is within these limits, so the
    # clipped cycle still continues it.
    return np.clip(cycle, lo, hi)


def _gaps(lost: np.ndarray) -> np.ndarray:
    """First packet and end of every run of lost packets, shape (gaps, 2)."""
    return np.flatnonzero(np.diff(lost, prepend=False, append=False)).reshape(-1, 2)


def silent_frames(lost: np.ndarray) -> np.ndarray:
    """Which 10 ms frames `conceal` fills with silence, two per packet: those from 60 ms into a gap on, and all of a
    gap before any received packet. The packet after a gap fades in and is not silent."""
    silent = np.zeros(2 * len(lost), bool)
    for begin, end in 2 * _gaps(lost):
        silent[begin + _SILENT_MS // 10 if begin else 0 : end] = True
    return silent


def _packet_length(audio: np.ndarray, lost: np.ndarray, sample_rate: int) -> int:
    """The samples of a 20 ms packet, after a check of the rate and of one entry in `lost` per packet of `audio`."""
    if sample_rate not in (8000, 16000):
        raise ValueError(f"sample_rate must be 8000 or 16000, got {sample_rate}")
    packet = sample_rate // 50
    n_packets = -(-len(audio) // packet)
    if len(lost) != n_packets:
        raise ValueError(f"{len(audio)} samples are {n_packets} packets, but lost has {len(lost)}")
    return packet


def fill_zeros(audio: np.ndarray, lost: np.ndarray, sample_rate: int) -> np.ndarray:
    """`audio` with its lost 20 ms packets set to zero, as a new float32 array; the arguments are those of `conceal`.

    No caller yet: ADR 0021 holds it as the second concealment, of the test grid and of a later training.
    """
    packet = _packet_length(audio, lost, sample_rate)
    out = np.array(audio, np.float32)
    out[np.repeat(lost, packet)[: len(out)]] = 0
    return out


def conceal(audio: np.ndarray, lost: np.ndarray, sample_rate: int) -> np.ndarray:
    """`audio` with its lost 20 ms packets filled by repeating the last pitch period, as a new float32 array.

    `audio` is mono float32 at 8 or 16 kHz, `lost` holds one bool per packet, a last partial packet included. Lost
    samples are never used. A gap keeps its level for 10 ms and falls to zero at 60 ms; the first 4 ms received after
    it are cross-faded from the repetition. Loss before any received audio gives zeros. There is no delay: a sample
    of the output depends on no later sample of the input.
    """
    packet = _packet_length(audio, lost, sample_rate)
    ms = sample_rate // 1000
    out = np.array(audio, np.float32)
    fade_in = np.arange(1, _FADE_MS * ms + 1, dtype=np.float32) / (_FADE_MS * ms + 1)
    first_received = int(np.argmin(lost)) * packet if len(lost) else 0
    for begin, end in _gaps(lost) * packet:
        after = out[end : end + len(fade_in)]
        n = min(end, len(out)) - begin + len(after)
        # At least one packet was received before any gap but a leading one, so 20 ms of history is always there.
        history = out[max(first_received, begin - packet - _LONGEST_MS * ms) : begin]
        cycle = _next_period(history, ms) if begin else np.zeros(1, np.float32)
        level = np.clip((_SILENT_MS - np.arange(n) / ms) / (_SILENT_MS - _FULL_MS), 0, 1)
        repetition = np.resize(cycle, n) * level
        out[begin:end] = repetition[: n - len(after)]
        share = fade_in[: len(after)]
        after[:] = share * after + (1 - share) * repetition[n - len(after) :]
    return out
