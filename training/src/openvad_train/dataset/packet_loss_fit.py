# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Fits the burst lengths of `packet_loss.py` to the training traces of the 2022 PLC Challenge (ADR 0021).

    python -I -m openvad_train.dataset.packet_loss_fit test_train.tar.gz

It reads the loss flags out of the archive as a stream, unpacks nothing, skips the archive's `test` folder, prints how
the models compare on clips the fit has not seen, and writes the fitted numbers alone to `packet_loss_bursts.json`.

A clip is one flag per 20 ms packet. Its own loss rate is taken as given, so the models differ in the bursts only.
"""

import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path
from typing import IO

import numpy as np
from scipy.optimize import minimize

from openvad_train.dataset.packet_loss import BURSTS_FILE, LONGEST_BURST, burst_loss


SOURCE = "https://github.com/microsoft/PLC-Challenge"
URL = (
    "https://crowdsourcedatapub.blob.core.windows.net/crowdsource-data/plc_challenge_data_downloads/plc2022/"
    "test_train.tar.gz"
)
PACKETS = 500  # 10 s, the length of nearly every clip; longer ones are cut
BINS = {0.01: (0.0, 0.02), 0.03: (0.02, 0.04), 0.05: (0.04, 0.075), 0.10: (0.075, 0.15), 0.20: (0.15, 0.30)}


def read_traces(stream: IO[bytes]) -> np.ndarray:
    """The loss flags of the archive's `train` clips, one row of `PACKETS` bools per clip in the order of their names.

    A flag other than 0 or 1 and a clip that is too short raise `ValueError`.
    """
    traces = {}
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            if member.name.startswith("test_train/train/") and member.name.endswith("_is_lost.txt"):
                file = archive.extractfile(member)
                flags = file.read().split() if file else []
                if len(flags) < PACKETS or not set(flags) <= {b"0", b"1"}:
                    raise ValueError(f"{member.name}: expected at least {PACKETS} flags of 0 or 1, got {len(flags)}")
                traces[member.name] = [flag == b"1" for flag in flags[:PACKETS]]
    return np.array([traces[name] for name in sorted(traces)], bool).reshape(-1, PACKETS)


def _stays_and_leaves(lost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per clip, how often a lost packet is followed by a lost and by a received one."""
    return (lost[:, :-1] & lost[:, 1:]).sum(1), (lost[:, :-1] & ~lost[:, 1:]).sum(1)


def fit_one(lost: np.ndarray) -> float:
    """The mean burst of a two-state chain, by maximum likelihood over the bursts of all clips."""
    stays, leaves = _stays_and_leaves(lost)
    return 1.0 + stays.sum() / leaves.sum()


def fit_two(lost: np.ndarray, rounds: int = 400) -> tuple[float, float, float]:
    """Two kinds of clips, each a two-state chain: the share of the short kind and the mean bursts of both, by EM over
    the bursts of all clips (not their gaps)."""
    stays, leaves = _stays_and_leaves(lost)
    share, means = 0.7, np.array([1.2, 4.0])
    for _ in range(rounds):
        stay, leave = np.log(1.0 - 1.0 / means), -np.log(means)
        log = np.log([[share], [1.0 - share]]) + stays * stay[:, None] + leaves * leave[:, None]
        weight = np.exp(log - np.logaddexp(*log))
        share = weight[0].mean()
        means = 1.0 + (weight * stays).sum(1) / (weight * leaves).sum(1)
    return float(share), *means.tolist()


def log_likelihood(lost: np.ndarray, mean_bad: float, p_lost: float = 1.0) -> np.ndarray:
    """Per clip, for a Gilbert-Elliott chain: bad periods of `mean_bad` packets on average that lose each packet with
    probability `p_lost`, no loss outside them, the clip's own loss rate as the stationary one. 1.0 is the two-state
    chain of `burst_loss`."""
    tiny = 1e-9
    in_bad = np.clip(lost.mean(1) / p_lost, tiny, 1.0 - tiny)
    enter, leave = np.clip(in_bad / (1.0 - in_bad) / mean_bad, tiny, 1.0 - tiny), 1.0 / mean_bad
    p_lost = min(p_lost, 1.0 - tiny)
    good, bad, total = 1.0 - in_bad, in_bad, np.zeros(len(lost))
    for t in range(lost.shape[1]):
        if t:
            good, bad = good * (1.0 - enter) + bad * leave, good * enter + bad * (1.0 - leave)
        good, bad = np.where(lost[:, t], 0.0, good), np.where(lost[:, t], p_lost, 1.0 - p_lost) * bad
        seen = good + bad
        total += np.log(seen)
        good, bad = good / seen, bad / seen
    return total


def fit_gilbert_elliott(lost: np.ndarray) -> tuple[float, float]:
    """The mean bad period and the loss probability in it, by maximum likelihood."""

    def numbers(x: np.ndarray) -> tuple[float, float]:
        return 1.0 + float(np.exp(x[0])), float(1.0 / (1.0 + np.exp(-x[1])))

    starts = ([1.0, 1.0], [3.0, -1.0])
    options = {"xatol": 1e-2, "fatol": 1e-3}
    fits = [
        minimize(lambda x: -log_likelihood(lost, *numbers(x)).mean(), x0, method="Nelder-Mead", options=options)
        for x0 in starts
    ]
    return numbers(min(fits, key=lambda fit: fit.fun).x)


def _bursts_and_gaps(clips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The lengths in packets of all bursts and of all gaps between two bursts of a clip."""
    bursts, gaps = [], []
    for lost in clips:
        edges = np.flatnonzero(np.diff(lost, prepend=False, append=False)).reshape(-1, 2)
        bursts.append(edges[:, 1] - edges[:, 0])
        gaps.append(edges[1:, 0] - edges[:-1, 1])
    return np.concatenate(bursts), np.concatenate(gaps)


def _shares(lengths: np.ndarray, limits: tuple[int, ...]) -> str:
    return "".join(f"{np.mean(lengths > n):8.3f}" for n in limits)


def fit_bin(lost: np.ndarray, rng: np.random.Generator) -> dict:
    """The numbers of one loss-rate bin: `short`, `long` and the share of the short kind from all clips.

    From a fit to one half of them, on the other half: every model's mean log-likelihood per clip, the lead of two
    chains over one with its 95% interval over clips, and the shares of long bursts and gaps in the traces and in calls
    drawn from each model with the cap of `packet_loss.py`. Prints the comparison.
    """
    first = rng.random(len(lost)) < 0.5
    seen, unseen = lost[first], lost[~first]
    one, (share, short, long), (bad, p_lost) = fit_one(seen), fit_two(seen), fit_gilbert_elliott(seen)

    def two(share: float, short: float, long: float) -> np.ndarray:
        kinds = np.log(share) + log_likelihood(unseen, short), np.log(1.0 - share) + log_likelihood(unseen, long)
        return np.logaddexp(*kinds)

    per_clip = {
        "one_chain": log_likelihood(unseen, one),
        "gilbert_elliott": log_likelihood(unseen, bad, p_lost),
        "two_chains": two(share, short, long),
    }
    held_out = {name: values.mean() for name, values in per_clip.items()}
    lead = per_clip["two_chains"] - per_clip["one_chain"]
    interval = 1.96 * lead.std(ddof=1) / math.sqrt(lead.size)
    rates = unseen.mean(1).tolist()

    def draw(rate: float, mean_burst: float) -> np.ndarray:
        return burst_loss(PACKETS, rate, rng, mean_burst, LONGEST_BURST)

    clips = {
        "traces": unseen,
        "one_chain": [draw(rate, one) for rate in rates],
        "gilbert_elliott": [draw(min(rate / p_lost, 0.5), bad) & (rng.random(PACKETS) < p_lost) for rate in rates],
        "two_chains": [draw(rate, short if rng.random() < share else long) for rate in rates],
    }
    lengths = {name: _bursts_and_gaps(np.array(drawn)) for name, drawn in clips.items()}
    print(f"{len(lost)} clips, mean rate {lost.mean():.3f}; bursts > 1, 3, 6, 10 | gaps > 2, 10, 50")
    for name, (burst, gap) in lengths.items():
        print(f"  {name:16s}{_shares(burst, (1, 3, 6, 10))} | {_shares(gap, (2, 10, 50))}")
    print("  held-out log-likelihood per clip:", ", ".join(f"{k} {v:.2f}" for k, v in held_out.items()))
    print(f"  two chains over one: {lead.mean():.2f} +- {interval:.3f}")
    share, short, long = fit_two(lost)
    return {
        "short_share": round(share, 2),
        "short": round(short, 2),
        "long": round(long, 2),
        "clips": len(lost),
        "held_out_log_likelihood": {name: round(float(value), 2) for name, value in held_out.items()},
        "two_chains_over_one": {"lead": round(float(lead.mean()), 2), "interval_95": round(float(interval), 3)},
        "bursts_over_120_ms": {name: round(float(np.mean(burst > 6)), 3) for name, (burst, _) in lengths.items()},
        "gaps_over_200_ms": {name: round(float(np.mean(gap > 10)), 3) for name, (_, gap) in lengths.items()},
    }


def main(archive: Path) -> None:
    with archive.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        lost = read_traces(file)
    rate, rng = lost.mean(1), np.random.default_rng(0)
    fits = {str(r): fit_bin(lost[(rate > low) & (rate <= high)], rng) for r, (low, high) in BINS.items()}
    BURSTS_FILE.write_text(
        json.dumps(
            {
                "source": SOURCE,
                "archive": {"url": URL, "bytes": archive.stat().st_size, "sha256": sha256},
                "files": "test_train/train/**/*_is_lost.txt, the first 500 packets of 20 ms of each",
                "clips": len(lost),
                "clips_fitted": sum(fit["clips"] for fit in fits.values()),
                "fit": "openvad_train.dataset.packet_loss_fit: per bin of the clips' loss rate two kinds of clips, each"
                " a two-state chain; short and long are the mean bursts in packets, short_share is the share of the"
                " clips of the short kind",
                "limits": "10 s segments of Teams calls, drawn in strata of longest burst and loss, so they hold more"
                " long bursts than normal calls, in the shares and in the means; at rates of 0.01 and 0.03 the long"
                " mean comes out too low, because a clip is sorted by its own loss",
                "bins": {str(r): bounds for r, bounds in BINS.items()},
                "rates": fits,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
