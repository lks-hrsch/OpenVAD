# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""`mfa_models.tsv`: the one list of languages the MFA sources are indexed and aligned in, with their models.

`status` is `downloaded` (used in a real run), `listed` (name and version are in the mfa-models release index but the
model was not downloaded), `external` (chosen, but hosted outside mfa-models on Hugging Face or GitHub: the release is
that repository's revision and the files are placed by hand under `models/mfa/<kind>/<name>/<release>/`, or trained by
OpenVAD, `<language>_openvad`, which `dataset train-model` places there). Every language has a model (ADR 0025), so
no status stands for an undecided language, and a row with any other status is refused. A row without a dictionary
needs an Epitran code for its language; a row with both gets its dictionary and, for the words it lacks, a rule-based
lexicon from Epitran (`align`).

A word the dictionary lacks goes to one fallback (owner, 2026-11-20): Epitran where the language has a code
(`lexicon.EPITRAN_CODES`), else the row's G2P model. An official row keeps the G2P of its release; an external row
with a word-level lexicon and no Epitran code names `<language>_openvad` (except Belarusian and Kabyle, below), a G2P
model that the `train-g2p` stage trains once on the shipped dictionary alone and places under
`models/mfa/g2p/<language>_openvad/<version>/`. Cantonese has a
character-level lexicon, from which no G2P can generalise, so it has none. Belarusian and Kabyle (external rows) and
Kazakh (an official row whose release has none) name none either, so a word that these three lexicons lack stays `spn`.
"""

import csv
import dataclasses
from pathlib import Path

from openvad_train.dataset.lexicon import EPITRAN_CODES


MODELS_TSV = Path(__file__).with_name("mfa_models.tsv")
OPENVAD_G2P_SUFFIX = "_openvad"  # a G2P model the `train-g2p` stage trains, never one of mfa-models
OPENVAD_G2P_VERSION = "1"  # a new shipped dictionary or training recipe trains a new version
STATUSES = frozenset({"downloaded", "listed", "external"})


def is_trained_g2p(name: str | None) -> bool:
    return name is not None and name.endswith(OPENVAD_G2P_SUFFIX)


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    language: str
    acoustic: str
    acoustic_version: str
    dictionary: str
    dictionary_version: str
    g2p: str | None
    g2p_version: str | None
    status: str
    note: str


def load_models(path: Path = MODELS_TSV) -> dict[str, ModelSpec]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    models = {}
    for r in rows:
        if None in r.values():  # a short row, such as one whose empty last cell an editor trimmed
            raise ValueError(f"{path.name}: row {r['language']!r} has fewer cells than the header")
        spec = ModelSpec(**{**r, "g2p": r["g2p"] or None, "g2p_version": r["g2p_version"] or None})
        if spec.status not in STATUSES:
            raise ValueError(f"{path.name}: {spec.language} has status {spec.status!r}, not one of {sorted(STATUSES)}")
        if not (spec.acoustic and spec.acoustic_version):
            raise ValueError(f"{path.name}: {spec.language} needs an acoustic model and a version")
        if is_trained_g2p(spec.g2p) and not spec.dictionary:
            raise ValueError(f"{path.name}: {spec.language}: a trained G2P model needs a dictionary to train on")
        if not spec.dictionary and spec.language not in EPITRAN_CODES:
            raise ValueError(f"{path.name}: {spec.language} needs a dictionary or an Epitran code for a lexicon")
        if bool(spec.g2p) != bool(spec.g2p_version):
            raise ValueError(f"{path.name}: {spec.language} has a G2P model without a version or the reverse")
        models[spec.language] = spec
    return models


def spec_for(models: dict[str, ModelSpec], language: str) -> ModelSpec:
    spec = models.get(language)
    if spec is None:
        raise ValueError(f"no row for language {language!r} in {MODELS_TSV.name}; have {sorted(models)}")
    return spec


def indexed_languages(languages: set[str] | None) -> set[str]:
    """The languages an MFA source adapter indexes: those with a row in the table, narrowed to `languages` when
    that is given. A source language without a row, such as Common Voice's Persian, has no MFA model (ADR 0018) and
    is left out.
    """
    table = set(load_models())
    return table if languages is None else table & languages
