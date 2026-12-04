# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A synthetic SWC tree shaped like the real one (see docs/project/notes/datasets.md), for the SWC and index tests."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf


# Words are (start_ms, end_ms), or None for a token the aligner left untimed.
ARTICLE_WORDS = [
    (100, 300),
    None,
    (450, 600),
    (700, 800),
]


def _swc(words: list[tuple[int, int] | None], boilerplate: bool) -> str:
    tokens = "".join(
        '<t text="w"><n pronunciation="w" /></t>' if w is None else f'<t text="w"><n start="{w[0]}" end="{w[1]}" /></t>'
        for w in words
    )
    extra = '<extra><s><t text="intro"><n /></t></s><s><t text="outro"><n /></t></s></extra>' if boilerplate else ""
    return (
        "<article><meta /><d>"
        f"{extra}"
        f'<ignored><s><t text="image"><n /></t></s></ignored><p><s>{tokens}<t text="." /></s></p>'
        "</d></article>"
    )


def add_article(
    raw: Path,
    language: str,
    name: str,
    reader: str | None,
    *,
    article_reader: str | None = None,
    seconds: float = 2.0,
    words=ARTICLE_WORDS,
    swc=True,
    boilerplate=True,
    parts: tuple[float, ...] | None = None,
    rate: int = 16000,
    tails: dict[str, float] | None = None,
) -> None:
    folder = raw / language / name
    folder.mkdir(parents=True)
    # An article in several parts has audio1.ogg, audio2.ogg ... and no audio.ogg.
    audio = {"audio.ogg": seconds} if parts is None else {f"audio{i}.ogg": d for i, d in enumerate(parts, 1)}
    # `tails` names files whose last seconds are digital silence after real audio, as the padded SWC files are; every
    # other file is all zeros, which is what the tests that do not look at audio need.
    for name_, length in audio.items():
        samples = np.zeros(int(rate * length))
        real = len(samples) - int(rate * (tails or {}).get(name_, 0.0))
        if real < len(samples):
            samples[:real] = np.random.default_rng(0).uniform(-0.5, 0.5, real)
        sf.write(folder / name_, samples, rate, format="OGG", subtype="VORBIS")
    info = {"article_parsed": {"reader": article_reader}, "audio_file_parsed": {"reader": reader}}
    (folder / "info.json").write_text(json.dumps(info))
    (folder / "audiometa.txt").write_text("{{self|cc-by-sa-3.0}}")
    if swc:
        (folder / "aligned.swc").write_text(_swc(words, boilerplate))


def make_swc_tree(raw: Path) -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "manifest.json").write_text(json.dumps({"dataset": "swc", "tree_sha256": "f" * 64}))
    add_article(raw, "english", "Aaa", "[[User:Jcb|Jcb]]")
    add_article(raw, "english", "Bbb", "jcb")
    add_article(raw, "german", "Ccc", "Zed Q")
    add_article(raw, "german", "Ddd", "Zed_Q")
    add_article(raw, "dutch", "Eee", "zed q")
    add_article(raw, "dutch", "Fff", "Other", swc=False)
    return raw
