# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Rule-based lexicons for languages with an acoustic model and no lexicon (ADR 0025, spec section `align`).

The route is Epitran. No XPF code is run, because its licence is not verified; the VoxCommunis
lexicons that XPF produced are used as shipped. A lexicon is only useful if its phones
are ones the acoustic model knows, so `build_lexicon` takes the model's phone inventory (`model_phones`) and leaves
out every word with a phone outside it. No phone mapping is applied: whether a language's Epitran segmentation fits
its model is what the quality bar and the failure rule judge, and a mapping would hide the mismatch.
"""

import importlib
import importlib.metadata
import json
import unicodedata
import zipfile
from collections.abc import Callable, Collection, Iterable
from pathlib import Path


# Epitran's code for each language on the Epitran route in `mfa_models.tsv`. The
# six after `rw` are the languages the owner put on the Epitran route (2026-11-20); the share of their out-of-vocabulary
# tokens whose phones fit the model is bn 94.7%, ky 98.1%, uz 97.1%, mn 99.1%, ta 95.3% and it 86.5%
# (docs/project/notes/mfa-model-coverage.md). A language without a code gets a trained G2P model instead
# (`models`), except Belarusian, Kabyle, Kazakh and Cantonese, which have none, so a word their lexicon lacks stays
# `spn`.
EPITRAN_CODES = {
    "ca": "cat-Latn",
    "nl": "nld-Latn",
    "rw": "kin-Latn",
    "bn": "ben-Beng",
    "ky": "kir-Cyrl",
    "uz": "uzb-Latn",
    "mn": "mon-Cyrl-bab",
    "ta": "tam-Taml",
    "it": "ita-Latn",
}

SYNC_COMMAND = "uv sync --all-packages --group align"


class ModelMetaError(RuntimeError):
    """An acoustic model zip has no `meta.json`, so it has no phone inventory to read."""


class EpitranMissingError(RuntimeError):
    """Epitran is not installed: it lives in the `align` dependency group, which `uv sync` does not install."""


def zip_member(z: zipfile.ZipFile, name: str) -> str | None:
    """The entry of a model zip that is the file `name`, never the `__MACOSX/._name` resource fork a Mac adds."""
    return next((n for n in z.namelist() if n.rsplit("/", 1)[-1] == name and not n.startswith("__MACOSX/")), None)


def model_phones(acoustic: Path) -> frozenset[str]:
    """The phone inventory in the `meta.json` of a downloaded MFA acoustic model (a zip)."""
    with zipfile.ZipFile(acoustic) as z:
        meta = zip_member(z, "meta.json")
        if meta is None:
            raise ModelMetaError(f"{acoustic} has no meta.json: not an MFA acoustic model")
        return frozenset(json.loads(z.read(meta))["phones"])


def _epitran(language: str) -> Callable[[str], list[str]]:
    if language not in EPITRAN_CODES:
        raise ValueError(f"no Epitran code for language {language!r}; have {sorted(EPITRAN_CODES)}")
    try:
        epitran = importlib.import_module("epitran")
    except ImportError as e:
        raise EpitranMissingError(f"Epitran is not installed: run `{SYNC_COMMAND}`") from e
    return epitran.Epitran(EPITRAN_CODES[language]).trans_list


def _is_punctuation(item: str) -> bool:
    return all(unicodedata.category(c).startswith("P") for c in item)


def epitran_release() -> str:
    """The installed Epitran's version, for the provenance of a lexicon it built."""
    return importlib.metadata.version("epitran")


def build_lexicon(
    words: Iterable[str],
    language: str,
    phones: Collection[str] | None = None,
    transliterate: Callable[[str], list[str]] | None = None,
    left_out: list[str] | None = None,
) -> dict[str, str]:
    """Word to its space-separated phones, the line format of an MFA dictionary.

    `phones` is the acoustic model's inventory (`model_phones`); a word with a phone outside it is not in the result
    and is appended to `left_out` when that list is given, so the caller can count the words lost to a phone set that
    does not match. A word with no phones at all is skipped without being counted. `transliterate` replaces Epitran
    (a word to its list of phones), for tests.

    Epitran passes punctuation through as if it were a phone (the `'` of Catalan `l'home`, the `-` of
    `cinquanta-sis`), so every item made of punctuation alone is dropped before the inventory check; the word keeps
    its written form as the key, which is what MFA looks up first. A bare combining mark is not punctuation and
    stays (Catalan `cançó`), so with a model inventory such a word is left out, as it should be.
    """
    transliterate = transliterate or _epitran(language)
    lexicon: dict[str, str] = {}
    for word in dict.fromkeys(words):
        pron = [p for p in transliterate(word) if not _is_punctuation(p)]
        if not pron:
            continue
        if phones is not None and not all(p in phones for p in pron):
            if left_out is not None:
                left_out.append(word)
            continue
        lexicon[word] = " ".join(pron)
    return lexicon
