# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Condition datasets: the `8k`, `tel` and `tel5` renders of a 16 kHz benchmark file, and the 8 kHz signal inside the
first two (`8k-native` and `tel-native`), for the rows that are fed 8 kHz audio.

The rule that shapes the audio is in `render.py`, for `tel5` (telephone with 5 % packet loss) in `render_loss.py`: it
advances the linear-phase resampler's output by its lag (`label_shift_samples()` = 66 samples, 4.125 ms: 33 from the
decimator, 33 from the interpolator), so the labels line up exactly and the file keeps its length. This module chooses
the law per condition, hashes the rule into the digest and builds the datasets. The decimation half of the lag is the
channel; the interpolator's half is what the system sees as latency, reported once as `RESAMPLER_DELAY_MS`.

A native render is every second sample of the 16 kHz one. The interpolator copies its input, so these samples are the
decimator's output (after G.711) bit for bit, and both renders hold the same signal and the same zero tail.
"""

import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from openvad_bench import render as render_rule
from openvad_bench import render_loss
from openvad_bench.datasets import INTERPOLATE_2X, RESAMPLER_DELAY_KEY, UPSAMPLING_KEY
from openvad_bench.derived import FILLED, Built, build
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import _read_cached
from openvad_bench_driver import samples_sha256
from openvad_bench_driver.digest import file_sha256
from openvad_rs import GROUP_DELAY_16K, half_band_taps
from openvad_train.dataset import conceal, g711, narrowband, packet_loss
from openvad_train.dataset.labels import SAMPLE_RATE


CONDITIONS = ("8k", "tel", "tel5")  # stored at 16 kHz; "16k" is the base itself
NATIVE_CONDITIONS = {"8k-native": "8k", "tel-native": "tel"}  # stored at 8 kHz -> the 16 kHz render it is cut from
NATIVE_RATE = SAMPLE_RATE // 2
# the first sample of a native render: `render` holds the copies of the interpolator's input at its odd indices, so
# sample j of a native file is what the base has at 2 j + 1, half an 8 kHz sample (0.0625 ms) early
NATIVE_OFFSET = 1
RESAMPLER_DELAY_MS = GROUP_DELAY_16K / 16  # 2.0625: the interpolator's delay, the system's latency
# "A" or "mu": one G.711 law for every file; None: the 0.9 / 0.1 mix, seeded per file. Changed in this source only,
# never at run time: spawn workers re-import this module, so a value set in the parent by code reaches the digest but
# not the workers.
TEL_LAW: str | None = "A"
# the sources that shape the audio; render.py holds the rule (lag advance, zero tail, law map). This module is not
# hashed: the law setting is its own digest line, the rest is dataset plumbing
TRANSFORM_FILES = (Path(narrowband.__file__), Path(g711.__file__), Path(render_rule.__file__))
# the sources that shape the audio of `tel5` only: never add them to `TRANSFORM_FILES`, the `8k` and `tel` digests
# would move and their finished runs would be stale
LOSS_FILES = (Path(render_loss.__file__), Path(packet_loss.__file__), packet_loss.BURSTS_FILE, Path(conceal.__file__))


def law_of(condition: str, file_id: str) -> str:
    """The G.711 law a file's `condition` render goes through: "none" for `8k`, "A" or "mu" for `tel` and `tel5`. A
    native render has the law of the render it is cut from.

    With `TEL_LAW = None` the law is the training mix's one draw, seeded by `file_id` so scoring repeats.
    """
    condition = NATIVE_CONDITIONS.get(condition, condition)
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}, expected one of {(*CONDITIONS, *NATIVE_CONDITIONS)}")
    if condition == "8k":
        return "none"
    if TEL_LAW is None:
        return render_rule.mix_law(file_id)
    if TEL_LAW not in render_rule._U_OF_LAW:
        raise ValueError(f"unknown telephone law {TEL_LAW!r}, expected one of {tuple(render_rule._U_OF_LAW)} or None")
    return TEL_LAW


def render(audio: np.ndarray, condition: str, file_id: str, lost: np.ndarray | None = None) -> np.ndarray:
    """The `condition` render of `audio`, aligned to it: a new float32 array of the input's length, for a native
    condition of half of it, rounded down.

    `law_of` runs first, so an unknown condition or law setting is an error for short audio too. The rule is
    `render.render`, for `tel5` `render_loss.render` with the loss pattern `lost`, which no other condition takes.
    """
    law = law_of(condition, file_id)
    if (lost is not None) != (condition == "tel5"):
        raise ValueError(f"{file_id}: a loss pattern is wanted exactly for tel5, the condition is {condition}")
    rendered = render_rule.render(audio, law) if lost is None else render_loss.render(audio, law, lost)
    return rendered[NATIVE_OFFSET::2].copy() if condition in NATIVE_CONDITIONS else rendered


def openvad_rs_version() -> str:
    return version("openvad-rs")


def taps_sha256() -> str:
    """The resampler's coefficients: a rebuilt wheel with other taps changes the audio without changing its version."""
    return hashlib.sha256(half_band_taps().tobytes()).hexdigest()


def condition_digest(base: str, condition: str) -> str:
    """SHA-256 hex over the inputs of a `condition` render of the prepared dataset `base`.

    It covers the base manifest's bytes (file ids and sample hashes, so the audio), the condition, the law setting, the
    bytes of the three `TRANSFORM_FILES` (`narrowband.py`, `g711.py`, `render.py`), the openvad-rs version and the
    resampler's taps, for `tel5` alone the bytes of the `LOSS_FILES` and the loss rate, and for a native condition alone
    `NATIVE_OFFSET`. Code reached only through those files (for example `schema._blake2_64` behind `eval_seed`) is not
    hashed. Editing a comment in a hashed file changes the digest too: it says "these files", not "this behaviour".
    The bytes of this module are not hashed: an edit of it moves a digest only through the law line, so the `8k` digest
    ignores the law setting, which has no meaning for that render.
    """
    # law_of validates the condition and the fixed law; `base` is a dummy file id, the per-file mix is handled here
    mixed = TEL_LAW is None and condition in ("tel", "tel5", "tel-native")
    law = f"mix{narrowband._P_ALAW}" if mixed else law_of(condition, base)
    manifest = prepared_dir(base) / "manifest.parquet"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} is missing: run `just bench-prepare {base}` first")
    lines = [
        f"base_manifest={file_sha256(manifest)}",
        f"condition={condition}",
        f"law={law}",
        *(f"transform={path.name}:{file_sha256(path)}" for path in TRANSFORM_FILES),
        f"openvad_rs={openvad_rs_version()}",
        f"taps={taps_sha256()}",
    ]
    if condition == "tel5":
        lines += [
            *(f"loss={path.name}:{file_sha256(path)}" for path in LOSS_FILES),
            f"loss_rate={render_loss.LOSS_RATE}",
        ]
    if condition in NATIVE_CONDITIONS:
        lines.append(f"native_offset={NATIVE_OFFSET}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def split(dataset: str) -> tuple[str, str]:
    """The base dataset and the condition of a condition dataset: `openvad-medium-8k` is `("openvad-medium", "8k")`."""
    conditions = (*CONDITIONS, *NATIVE_CONDITIONS)
    for condition in conditions:
        base = dataset.removesuffix(f"-{condition}")
        if base and base != dataset:
            return base, condition
    raise ValueError(f"{dataset!r} is not a condition dataset: expected <base>-<condition>, condition in {conditions}")


def read_base(base: str, row: dict) -> np.ndarray:
    """The cached audio of the prepared base's manifest row `row`, held to its `sha256`."""
    path = cache_dir() / row["path"]
    audio = _read_cached(path, SAMPLE_RATE)
    if audio is None:
        raise FileNotFoundError(f"{path}: the base audio is missing or unreadable; run: just bench-prepare {base}")
    if samples_sha256(audio) != row["sha256"]:
        raise ValueError(f"{path}: the base audio differs from the manifest; run: just bench-prepare {base}")
    return audio


def _render_item(job: tuple[str, str, dict]) -> Built:
    """Render one base file (`job` is the base, the condition and the base manifest row); module level for the pool."""
    base, condition, row = job
    audio = read_base(base, row)
    file_id = row["file_id"]
    record = {k: v for k, v in row.items() if k not in FILLED} | {"law": law_of(condition, file_id)}
    lost = None
    if condition == "tel5":
        lost = render_loss.lost_packets(file_id, len(audio))  # drawn once: the column is about the audio's own pattern
        record["lost_share"] = float(lost.mean()) if lost.size else 0.0
    return Built(audio=render(audio, condition, file_id, lost), record=record)  # the labels are copied, not made


def prepare(dataset: str, workers: int) -> None:
    """Build the condition dataset `dataset` (`<base>-<condition>`) from the cached audio of its prepared base.

    Every manifest column of the base is kept, `path` and `sha256` are the render's and `law` is new; `tel5` adds
    `lost_share`, the realised share of the file's packets that are lost. The labels are the base's bytes:
    `render` keeps the length and the alignment. A native dataset is stored at 8 kHz, with half the `n_samples`; it was
    never upsampled, so its manifest has no `upsampling` and no resampler delay.
    """
    base, condition = split(dataset)
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    manifest_path = prepared_dir(base) / "manifest.parquet"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} is missing: run `just bench-prepare {base}` first")
    native = condition in NATIVE_CONDITIONS
    # ascending file_id: the positional contract of `derived.build`
    rows = pl.read_parquet(manifest_path).sort("file_id").iter_rows(named=True)
    build(
        dataset,
        condition_digest(base, condition),
        [(base, condition, row) for row in rows],
        _render_item,
        workers,
        metadata={} if native else {UPSAMPLING_KEY: INTERPOLATE_2X, RESAMPLER_DELAY_KEY: repr(RESAMPLER_DELAY_MS)},
        extra_schema={"law": pl.String} | ({"lost_share": pl.Float64} if condition == "tel5" else {}),
        labels_from=prepared_dir(base) / "labels.parquet",
        rate=NATIVE_RATE if native else SAMPLE_RATE,
    )
