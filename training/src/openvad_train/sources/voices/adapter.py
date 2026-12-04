# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""VOiCES devkit: every far-field re-recording of a LibriSpeech utterance, labelled by the utterance's alignment.

Adapter contract: `MFA_ALIGNED`, `RESPLIT_UNIT`, `REPORTS`, `RESERVES_SPEAKERS`, `clips(raw, languages, report)` and
`timings(raw, clips)`. `raw` is `datasets/raw/voices`.
The devkit ships the source audio (`source-16k`), so the delay between a re-recording and its source is measured on
the files, and the LibriSpeech alignments of `datasets/raw/librispeech-alignments` (Zenodo 2619474, labels only)
are shifted by it. The distractor-only noise recordings (`distant-16k/distractors`) are not used.
"""

import csv
import io
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags

from openvad_train.dataset.cutting import rebase
from openvad_train.dataset.labels import SAMPLE_RATE, apply_gap_rule
from openvad_train.dataset.schema import Clip, Split, Timing
from openvad_train.dataset.textgrid import parse_textgrid
from openvad_train.sources.swc.adapter import assign_splits


SOURCE = "voices"
CUTTING = None
# Never moves: its speakers come from LibriSpeech, whose splits stay (ADR 0018).
RESPLIT_UNIT = None
MFA_ALIGNED = False
REPORTS = True
# An as-is source adds no augmented row, so a reserved speaker would feed no talker pool and be lost. Not every file is
# kept: `clips` drops a recording that the devkit delay table does not list or whose measured lag disagrees with it.
RESERVES_SPEAKERS = False
RAW_PREFIX = Path("datasets/raw/voices")
LICENCE = "CC BY 4.0"
LANGUAGE = "en"
DEVKIT = "VOiCES_devkit"
ALIGNMENTS = "librispeech-alignments"
# Where each speaker's LibriSpeech utterances come from (ADR 0018): `dev-clean` speakers are dropped, `train-clean-100`
# speakers are train only because LibriVAD has their speech, `train-clean-360` speakers are split 80/10/10.
DROPPED_DATASET = "dev-clean"
TRAIN_ONLY_DATASET = "train-clean-100"
SPLIT_DATASET = "train-clean-360"
# The far recordings lag their source by up to 0.5 s (954 of the devkit's 18,432 are between 0.25 and 0.5 s), so
# that is the window; a peak outside it is a wrong peak. Every measured lag is also checked against the devkit's table.
MAX_DELAY_S = 0.5
# A measured lag may differ from `references/time_values.csv` by this many samples (1 ms at 16 kHz).
TABLE_TOLERANCE_SAMPLES = 16
_THREADS = 16

_NAME = re.compile(r"Lab41-SRI-VOiCES-rm\d-\w+-sp(?P<speaker>\d+)-ch(?P<chapter>\d+)-sg(?P<segment>\d+)-")


def _read_mono(wav: Path) -> tuple[np.ndarray, int]:
    # One request for the whole file: libsndfile's many small reads cost a round trip each over the share.
    audio, rate = sf.read(io.BytesIO(wav.read_bytes()), dtype="float32", always_2d=True)
    return audio.mean(axis=1), rate


def _lag_samples(noisy: np.ndarray, source: np.ndarray, rate: int) -> int:
    corr = correlate(noisy, source, mode="full", method="fft")
    lags = correlation_lags(len(noisy), len(source), mode="full")
    near = np.abs(lags) <= MAX_DELAY_S * rate
    return int(lags[near][np.argmax(corr[near])])


def _speaker_datasets(root: Path) -> dict[str, str]:
    """Speaker ID (four digits) to the LibriSpeech set the speaker is from."""
    lines = (root / "references/Lab41-SRI-VOiCES-speaker-gender-dataset.tbl").read_text().splitlines()[1:]
    return {fields[0]: fields[2] for line in lines if len(fields := line.split()) == 3}


def _devkit_lags(root: Path, names: set[str]) -> dict[str, int]:
    """The lag in samples of each wanted recording from the devkit's `references/time_values.csv`, which covers the
    whole release (998,400 rows) and has the opposite sign to ours.
    """
    with (root / "references/time_values.csv").open(newline="") as f:
        return {
            r["noisy_filename"]: -int(float(r["peak cc loc (samples)"]))
            for r in csv.DictReader(f)
            if r["noisy_filename"] in names
        }


def clips(raw: Path, languages: set[str] | None = None, report: dict | None = None) -> Iterator[Clip]:
    """One clip per re-recording in the devkit's two index files, whole. The splits follow the speakers'
    LibriSpeech sets and so depend only on the devkit: the 224 `train-clean-360` speakers are split by speaker
    over their hours, as SWC splits readers. A speaker's re-recordings all go to one split.

    The delay of every recording is measured here, and a recording whose lag differs from the devkit's table by
    more than `TABLE_TOLERANCE_SAMPLES`, or that the table does not list, is dropped: a wrong lag would shift its
    labels without any error. `report` counts them as `delay_disagrees_with_devkit` and `no_devkit_delay`.
    """
    if languages is not None and LANGUAGE not in languages:
        return
    root = raw / DEVKIT
    datasets = _speaker_datasets(root)
    rows = []
    for index in ("train_index.csv", "test_index.csv"):
        with (root / "references" / index).open(newline="") as f:
            rows += [r for r in csv.DictReader(f) if r["filename"].startswith("distant-16k/speech/")]
    hours: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        speaker = f"{int(r['speaker']):04d}"
        if datasets[speaker] == SPLIT_DATASET:
            hours[speaker][LANGUAGE] += int(r["noisy_length"]) / int(r["noisy_sr"]) / 3600
    split_of = assign_splits(hours)
    candidates = []
    for r in rows:
        speaker = f"{int(r['speaker']):04d}"
        origin = datasets[speaker]
        if origin == DROPPED_DATASET:
            continue
        if origin not in (TRAIN_ONLY_DATASET, SPLIT_DATASET):
            raise ValueError(f"VOiCES speaker {speaker} is from {origin!r}, which ADR 0018 has no rule for")
        split: Split = "train" if origin == TRAIN_ONLY_DATASET else split_of[speaker]
        candidates.append(
            Clip(
                clip_id=Path(r["filename"]).stem,
                source=SOURCE,
                language=LANGUAGE,
                speaker=speaker,
                split=split,
                path=(RAW_PREFIX / DEVKIT / r["filename"]).as_posix(),
                offset_s=0.0,
                duration_s=int(r["noisy_length"]) / int(r["noisy_sr"]),
                licence=LICENCE,
                transcript=None,
            )
        )
    table = _devkit_lags(root, {Path(c.path).relative_to(RAW_PREFIX / DEVKIT).as_posix() for c in candidates})
    lags = _lags_samples(raw, candidates)
    dropped: Counter[str] = Counter()
    for clip in candidates:
        listed = table.get(Path(clip.path).relative_to(RAW_PREFIX / DEVKIT).as_posix())
        if listed is None:
            dropped["no_devkit_delay"] += 1
        elif abs(lags[clip.clip_id] - listed) > TABLE_TOLERANCE_SAMPLES:
            dropped["delay_disagrees_with_devkit"] += 1
        else:
            yield clip
    if report is not None:
        report.update({reason: dropped[reason] for reason in ("delay_disagrees_with_devkit", "no_devkit_delay")})


@cache
def _source_words(textgrid: Path) -> list[tuple[int, int]]:
    """The word intervals of one LibriSpeech utterance in ms; the words tier is empty text for silence."""
    tiers = parse_textgrid(textgrid.read_text(encoding="utf-8"))
    return [(round(a * 1000), round(b * 1000)) for a, b, text in tiers["words"] if text.strip()]


def _name_parts(clip: Clip) -> tuple[str, str, str]:
    """The speaker, chapter and segment digits of a recording's name."""
    match = _NAME.search(clip.clip_id)
    if match is None:
        raise ValueError(f"{clip.clip_id}: not a VOiCES recording name")
    return match["speaker"], match["chapter"], match["segment"]


def _source_wav(raw: Path, clip: Clip) -> Path:
    speaker, chapter, segment = _name_parts(clip)
    devkit_split = "test" if "/speech/test/" in clip.path else "train"
    name = f"Lab41-SRI-VOiCES-src-sp{speaker}-ch{chapter}-sg{segment}.wav"
    return raw / DEVKIT / "source-16k" / devkit_split / f"sp{speaker}" / name


# Lags measured in this process by (raw, clip ID): `clips` measures all, and `timings` of the same run reuses them.
_MEASURED: dict[tuple[str, str], int] = {}


def _lags_samples(raw: Path, clips: list[Clip]) -> dict[str, int]:
    """The lag of each recording behind its source in samples. A source is read once for all its recordings (the
    devkit has 32 of each), and sources are handled in parallel.
    """
    by_source: dict[Path, list[Clip]] = defaultdict(list)
    for clip in clips:
        if (str(raw), clip.clip_id) not in _MEASURED:
            by_source[_source_wav(raw, clip)].append(clip)

    def measure(item: tuple[Path, list[Clip]]) -> dict[str, int]:
        source_wav, group = item
        source, source_rate = _read_mono(source_wav)
        out = {}
        for clip in group:
            noisy, rate = _read_mono(raw / Path(clip.path).relative_to(RAW_PREFIX))
            if rate != source_rate or rate != SAMPLE_RATE:
                raise ValueError(f"{clip.path} is {rate} Hz and {source_wav} {source_rate} Hz, not {SAMPLE_RATE} Hz")
            out[clip.clip_id] = _lag_samples(noisy, source, rate)
        return out

    with ThreadPoolExecutor(_THREADS) as pool:
        for lags in pool.map(measure, by_source.items()):
            _MEASURED.update({(str(raw), clip_id): lag for clip_id, lag in lags.items()})
    return {clip.clip_id: _MEASURED[str(raw), clip.clip_id] for clip in clips}


def timings(raw: Path, clips: Iterable[Clip]) -> Iterator[Timing]:
    """The source utterance's words, shifted by the measured delay and cut to the recording."""
    clips = list(clips)
    datasets = _speaker_datasets(raw / DEVKIT)
    lags = _lags_samples(raw, clips)
    for clip in clips:
        speaker, chapter, segment = _name_parts(clip)
        grid = (
            raw.parent
            / ALIGNMENTS
            / datasets[speaker]
            / str(int(speaker))
            / str(int(chapter))
            / f"{int(speaker)}-{int(chapter)}-{int(segment):04d}.TextGrid"
        )
        delay_ms = round(lags[clip.clip_id] * 1000 / SAMPLE_RATE)
        shifted = [(s + delay_ms, e + delay_ms) for s, e in _source_words(grid)]
        speech = apply_gap_rule(rebase(shifted, 0, round(clip.duration_s * 1000)), 0)
        yield Timing(clip.clip_id, "word", speech, [], None, "voices:librispeech-alignments")
