# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Condition datasets: the `8k` and `tel` renders of a 16 kHz benchmark file.

The resampler is linear-phase, so `narrowband` returns audio that lags its input by `label_shift_samples()` = 66
samples (4.125 ms): 33 from the decimator, 33 from the interpolator. `render` advances the filtered audio by that lag,
so the labels line up exactly and the file keeps its length. The decimation half is the channel; the interpolator's
half is what the system sees as latency, reported once as `RESAMPLER_DELAY_MS`.
"""

import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from openvad_bench.derived import FILLED, Built, build
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import _read_cached
from openvad_bench_driver import samples_sha256
from openvad_bench_driver.digest import file_sha256
from openvad_rs import GROUP_DELAY_16K, half_band_taps
from openvad_train.dataset import g711, narrowband


CONDITIONS = ("8k", "tel")  # "16k" is the base itself; "8k-native" is not rendered here
STOPBAND_EDGE_HZ = 4500  # stopband edge of the half-band filter: the transition band is 3500 to 4500 Hz, above it 70 dB
RESAMPLER_DELAY_MS = GROUP_DELAY_16K / 16  # 2.0625: the interpolator's delay, the system's latency
# "A" or "mu": one G.711 law for every file; None: the 0.9 / 0.1 mix, seeded per file. Changed in this source only,
# never at run time: spawn workers re-import this module and the digest hashes this file, so a value set in the parent
# by code reaches the digest but not the workers.
TEL_LAW: str | None = "A"
_U_OF_LAW = {"A": 0.0, "mu": 1.0}  # the draw `narrowband._telephone` reads: below `narrowband._P_ALAW` is A-law
# conditions.py itself: its render rule (lag advance, zero tail, law map) shapes the audio
TRANSFORM_FILES = (Path(narrowband.__file__), Path(g711.__file__), Path(__file__))


def law_of(condition: str, file_id: str) -> str:
    """The G.711 law a file's `condition` render goes through: "none" for `8k`, "A" or "mu" for `tel`.

    With `TEL_LAW = None` the law is the training mix's one draw, seeded by `file_id` so scoring repeats.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}, expected one of {CONDITIONS}")
    if condition == "8k":
        return "none"
    if TEL_LAW is None:
        u = np.random.default_rng(narrowband.eval_seed(file_id)).random()
        return "A" if u < narrowband._P_ALAW else "mu"
    if TEL_LAW not in _U_OF_LAW:
        raise ValueError(f"unknown telephone law {TEL_LAW!r}, expected one of {tuple(_U_OF_LAW)} or None")
    return TEL_LAW


def render(audio: np.ndarray, condition: str, file_id: str) -> np.ndarray:
    """The `condition` render of `audio`, aligned to it: a new float32 array of the input's length.

    A file not longer than the lag renders as silence, since every output sample would lie past its end.
    """
    law = law_of(condition, file_id)  # validates the condition and, for tel, the law setting, short audio included
    g711.require_finite(audio)  # before the short-audio return, which skips the filter's own check
    lag = narrowband.label_shift_samples()
    if len(audio) <= lag:
        return np.zeros(len(audio), np.float32)
    x = np.ascontiguousarray(audio, np.float32)
    filtered = narrowband.resample_only(x) if law == "none" else narrowband._telephone(x, _U_OF_LAW[law])
    return np.concatenate([filtered[lag:], np.zeros(lag, np.float32)])


def openvad_rs_version() -> str:
    return version("openvad-rs")


def taps_sha256() -> str:
    """The resampler's coefficients: a rebuilt wheel with other taps changes the audio without changing its version."""
    return hashlib.sha256(half_band_taps().tobytes()).hexdigest()


def condition_digest(base: str, condition: str) -> str:
    """SHA-256 hex over the inputs of a `condition` render of the prepared dataset `base`.

    It covers the base manifest's bytes (file ids and sample hashes, so the audio), the condition, the law setting, the
    bytes of the three `TRANSFORM_FILES`, the openvad-rs version and the resampler's taps. Code reached only through
    those files (for example `schema._blake2_64` behind `eval_seed`) is not hashed. Editing a comment in a transform
    file changes the digest too: it says "these files", not "this behaviour". The `8k` digest ignores the law settings,
    since that render has no law.
    """
    # law_of validates the condition and the fixed law; `base` is a dummy file id, the per-file mix is handled here
    law = f"mix{narrowband._P_ALAW}" if condition == "tel" and TEL_LAW is None else law_of(condition, base)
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
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def split(dataset: str) -> tuple[str, str]:
    """The base dataset and the condition of a condition dataset: `openvad-medium-8k` is `("openvad-medium", "8k")`."""
    base, _, condition = dataset.rpartition("-")
    if not base or condition not in CONDITIONS:
        raise ValueError(
            f"{dataset!r} is not a condition dataset: expected <base>-<condition>, condition in {CONDITIONS}"
        )
    return base, condition


def _render_item(job: tuple[str, str, dict]) -> Built:
    """Render one base file (`job` is the base, the condition and the base manifest row); module level for the pool."""
    base, condition, row = job
    path = cache_dir() / row["path"]
    audio = _read_cached(path)
    if audio is None:
        raise FileNotFoundError(f"{path}: the base audio is missing or unreadable; run: just bench-prepare {base}")
    if samples_sha256(audio) != row["sha256"]:
        raise ValueError(f"{path}: the base audio differs from the manifest; run: just bench-prepare {base}")
    file_id = row["file_id"]
    record = {k: v for k, v in row.items() if k not in FILLED} | {"law": law_of(condition, file_id)}
    return Built(audio=render(audio, condition, file_id), record=record)  # the labels are copied, not made


def prepare(dataset: str, workers: int) -> None:
    """Build the condition dataset `dataset` (`<base>-8k` or `<base>-tel`) from the cached audio of its prepared base.

    Every manifest column of the base is kept, `path` and `sha256` are the render's and `law` is new. The labels are
    the base's bytes: `render` keeps the length and the alignment.
    """
    base, condition = split(dataset)
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    manifest_path = prepared_dir(base) / "manifest.parquet"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} is missing: run `just bench-prepare {base}` first")
    # ascending file_id: the positional contract of `derived.build`
    rows = pl.read_parquet(manifest_path).sort("file_id").iter_rows(named=True)
    build(
        dataset,
        condition_digest(base, condition),
        [(base, condition, row) for row in rows],
        _render_item,
        workers,
        metadata={"upsampling": "interpolate_2x", "resampler_delay_ms": repr(RESAMPLER_DELAY_MS)},
        extra_schema={"law": pl.String},
        labels_from=prepared_dir(base) / "labels.parquet",
    )
