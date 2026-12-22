# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The render rule of the `tel5` condition: the telephone render of `render.py` with packet loss and concealment on the
8 kHz signal after G.711.

It is a module of its own because the bytes of `render.py` are hashed into the digests of `8k` and `tel`. `conditions`
hashes this one, `packet_loss.py`, its `packet_loss_bursts.json` and `conceal.py` into the digest of `tel5` only.
"""

import numpy as np

from openvad_train.dataset import narrowband, packet_loss
from openvad_train.dataset.conceal import conceal
from openvad_train.dataset.g711 import alaw_roundtrip, mulaw_roundtrip, require_finite
from openvad_train.dataset.schema import _blake2_64


LOSS_RATE = 0.05
_ROUNDTRIP = {"A": alaw_roundtrip, "mu": mulaw_roundtrip}


def lost_packets(file_id: str, n_samples: int) -> np.ndarray:
    """Which 20 ms packets of a file of `n_samples` at 16 kHz are lost, one bool each, a last partial packet included.

    The rate is `LOSS_RATE`, the mean burst one draw per file from the mixture that training has for this rate. Seeded
    by `file_id` so scoring repeats, in a domain of its own, apart from the law draw of `render.mix_law`. A file that
    `render` returns as silence loses nothing.
    """
    n_packets = -(-n_samples // (16 * packet_loss.PACKET_MS))
    if n_samples <= narrowband.label_shift_samples():
        return np.zeros(n_packets, bool)
    rng = np.random.default_rng(_blake2_64("packet-loss-eval", file_id))
    mean_burst = packet_loss.draw_mean_burst(LOSS_RATE, rng)
    return packet_loss.burst_loss(n_packets, LOSS_RATE, rng, mean_burst, packet_loss.LONGEST_BURST)


def render(audio: np.ndarray, law: str, lost: np.ndarray) -> np.ndarray:
    """`render.render` of `audio` through `law` ("A" or "mu") with the packets `lost` concealed: the same alignment,
    length and silence for short audio, and bitwise the same result when nothing is lost."""
    if law not in _ROUNDTRIP:
        raise ValueError(f"unknown law {law!r}, expected one of {tuple(_ROUNDTRIP)}")
    require_finite(audio)  # before the short-audio return, which skips the filter's own check
    lag = narrowband.label_shift_samples()
    if len(audio) <= lag:
        if len(lost) != min(len(audio), 1):  # `conceal` checks longer audio
            raise ValueError(f"{len(audio)} samples need {min(len(audio), 1)} packets, but lost has {len(lost)}")
        return np.zeros(len(audio), np.float32)
    filtered = narrowband._through(audio, lambda narrow: conceal(_ROUNDTRIP[law](narrow), lost, 8000))
    return np.concatenate([filtered[lag:], np.zeros(lag, np.float32)])
