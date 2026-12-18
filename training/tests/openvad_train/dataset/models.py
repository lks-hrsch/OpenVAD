# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import dataclasses
from importlib import resources
from pathlib import Path

import pytest

from openvad_train.dataset.lexicon import EPITRAN_CODES
from openvad_train.dataset.models import (
    OPENVAD_G2P_VERSION,
    ModelSpec,
    indexed_languages,
    is_trained_g2p,
    load_models,
    spec_for,
)


def _table(tmp_path, **cells):
    """A one-row table holding a valid `de` row with `cells` replaced, and its path."""
    row = {
        "language": "de",
        "acoustic": "german_mfa",
        "acoustic_version": "3.0.0",
        "dictionary": "german_mfa",
        "dictionary_version": "3.0.0",
        "g2p": "",
        "g2p_version": "",
        "status": "downloaded",
        "note": "note",
    } | cells
    assert row.keys() == {f.name for f in dataclasses.fields(ModelSpec)}
    path = tmp_path / "models.tsv"
    path.write_text("\t".join(row) + "\n" + "\t".join(row.values()) + "\n")
    return path


def test_models_table_ships_with_the_package_and_loads():
    packaged = resources.files("openvad_train.dataset").joinpath("mfa_models.tsv")
    assert packaged.is_file()
    models = load_models(Path(str(packaged)))
    assert models == load_models()
    assert {"en", "de", "fr", "es", "it", "nl", "pl", "pt", "ja", "zh", "kk"} <= models.keys()


def test_a_short_row_is_refused(tmp_path):
    table = _table(tmp_path)
    table.write_text(table.read_text().replace("\tdownloaded\tnote", "\tnote"))  # the last cell is missing
    with pytest.raises(ValueError, match="fewer cells"):
        load_models(table)


def test_an_official_g2p_is_kept_with_its_release():
    models = load_models()
    assert (models["de"].g2p, models["de"].g2p_version) == ("german_mfa", "3.0.0")
    ru = models["ru"]  # all three at 2.0.0a: the 3.1.0 G2P emits a phone its acoustic model lacks
    assert (ru.acoustic, ru.dictionary, ru.g2p) == ("russian_mfa",) * 3
    assert (ru.acoustic_version, ru.dictionary_version, ru.g2p_version) == ("2.0.0a",) * 3


def test_italian_and_dutch_get_their_out_of_vocabulary_words_from_epitran_not_a_g2p():
    models = load_models()
    assert models["it"].g2p is None  # Epitran ita-Latn closes its lexicon
    assert EPITRAN_CODES["nl"] == "nld-Latn"  # its out-of-vocabulary words get a rule-based pronunciation


def test_the_rows_used_in_a_real_run_are_downloaded():
    downloaded = {lang for lang, m in load_models().items() if m.status == "downloaded"}
    assert downloaded == {
        "bg",
        "bs",
        "cs",
        "de",
        "en",
        "es",
        "fr",
        "ha",
        "hr",
        "ja",
        "kk",
        "ko",
        "pl",
        "pt",
        "ru",
        "sr",
        "sv",
        "sw",
        "th",
        "tr",
        "uk",
        "vi",
        "zh",
        "zh-TW",
    }


def test_spec_for_names_a_language_without_a_row():
    with pytest.raises(ValueError, match="no row for language 'xx'"):
        spec_for(load_models(), "xx")


REVISION = "54d61df1ca273798563e1a48ef9d781ad2a04bc9"


@pytest.mark.parametrize(
    ("language", "acoustic", "dictionary", "epitran", "decided"),
    [
        ("rw", "rw_epi_acoustic17", "", True, "2026-11-10"),  # Epitran kin-Latn builds its lexicon
        ("be", "be_xpf_acoustic17", "be_xpf_lexicon17", False, "2026-11-10"),  # no Epitran code for Belarusian
        ("kab", "kab_vxc_acoustic20", "kab_vxc_lexicon20", False, "2026-11-13"),  # Epitran fits 7% of its word types
        ("nl", "nl_epi_acoustic16", "nl_epi_lexicon17", True, "2026-11-13"),  # Epitran for the out-of-vocabulary words
    ],
)
def test_a_voxcommunis_row_without_a_g2p_has_its_model_and_lexicon(language, acoustic, dictionary, epitran, decided):
    spec = spec_for(load_models(), language)
    assert (spec.acoustic, spec.acoustic_version, spec.status) == (acoustic, REVISION, "external")
    assert (spec.dictionary, spec.dictionary_version, spec.g2p) == (dictionary, REVISION if dictionary else "", None)
    assert (language in EPITRAN_CODES) == epitran
    assert "CC0" in spec.note
    assert decided in spec.note


def test_a_decided_row_without_a_dictionary_needs_an_epitran_code(tmp_path):
    no_dictionary = {"dictionary": "", "dictionary_version": "", "status": "external"}
    with pytest.raises(ValueError, match="xx needs a dictionary or an Epitran code"):
        load_models(_table(tmp_path, language="xx", **no_dictionary))
    assert load_models(_table(tmp_path, language="rw", **no_dictionary))["rw"].dictionary == ""


def test_indexed_languages_are_the_tables_rows_open_ones_included_narrowed_by_the_request():
    table = set(load_models())
    assert indexed_languages(None) == table
    assert "ca" in table  # indexed; its row is the self-trained `ca_openvad`
    assert not table & {"fa", "ur", "ar", "mhr", "lzz", "kbd", "ady", "qu"}  # ADR 0018's eight have no model
    assert {"kab", "rw", "be", "yue", "zh-TW"} <= table  # Kabyle is not Kabardian; they have rows, so their hours count
    assert indexed_languages({"de", "kab", "xx"}) == {"de", "kab"}


def test_every_language_any_source_can_have_on_disk_has_a_row():
    from openvad_train.sources.commonvoice import adapter as commonvoice
    from openvad_train.sources.commonvoice.fetch import CV_LOCALES
    from openvad_train.sources.fleurs import adapter as fleurs
    from openvad_train.sources.fleurs.fetch import FLEURS_LANGS
    from openvad_train.sources.mls import adapter as mls
    from openvad_train.sources.voxpopuli.fetch import VOXPOPULI_LANGS

    needed = {commonvoice.language_of(locale) for locale in CV_LOCALES}
    needed |= {fleurs._language(d) for d in FLEURS_LANGS} | set(mls.LANGUAGE.values()) | set(VOXPOPULI_LANGS)
    assert needed <= set(load_models())


# Owner rulings of 2026-11-20 (Q22, Q24, Q26, Q34): the official trios, the VoxCommunis rows, Cantonese and Italian.
OFFICIAL = {
    "bg": ("bulgarian_mfa", "3.0.0", "bulgarian_mfa", "3.0.0", "bulgarian_mfa", "2.0.0a"),
    "cs": ("czech_mfa", "3.3.0", "czech_mfa", "3.3.0", "czech_mfa", "3.3.0"),
    "uk": ("ukrainian_mfa", "3.0.0", "ukrainian_mfa", "3.0.0", "ukrainian_mfa", "3.0.0"),
    "hr": ("serbocroatian_mfa", "3.3.0", "serbocroatian_mfa", "3.3.0", "serbocroatian_croatian_mfa", "3.3.0"),
    "bs": ("serbocroatian_mfa", "3.3.0", "serbocroatian_mfa", "3.3.0", "serbocroatian_croatian_mfa", "3.3.0"),
    "sr": ("serbocroatian_mfa", "3.3.0", "serbocroatian_mfa", "3.3.0", "serbocroatian_serbian_mfa", "3.3.0"),
    "zh-TW": ("mandarin_mfa", "3.0.0", "mandarin_taiwan_mfa", "3.0.0", "mandarin_taiwan_mfa", "3.0.0"),
}
VOXCOMMUNIS = {
    "ab": ("ab_xpf_acoustic16", "ab_xpf_lexicon17"),
    "ba": ("ba_xpf_acoustic16", "ba_xpf_lexicon17"),
    "bn": ("bn_epi_acoustic17", "bn_epi_lexicon17"),
    "cv": ("cv_xpf_acoustic17", "cv_xpf_lexicon17"),
    "cy": ("cy_cvu_acoustic20", "cy_cvu_lexicon20"),
    "el": ("el_xpf_acoustic16", "el_xpf_lexicon16"),
    "et": ("et_cvu_acoustic20", "et_cvu_lexicon20"),
    "eu": ("eu_xpf_acoustic17", "eu_xpf_lexicon17"),
    "fi": ("fi_cvu_acoustic20", "fi_cvu_lexicon20"),
    "gn": ("gn_xpf_acoustic17", "gn_xpf_lexicon17"),
    "hsb": ("hsb_xpf_acoustic17", "hsb_xpf_lexicon17"),
    "hu": ("hu_xpf_acoustic17", "hu_xpf_lexicon17"),
    "hy": ("hy-AM_xpf_acoustic17", "hy-AM_xpf_lexicon17"),
    "ka": ("ka_xpf_acoustic16", "ka_xpf_lexicon17"),
    "kmr": ("kmr_epi_acoustic17", "kmr_epi_lexicon17"),
    "ky": ("ky_epi_acoustic17", "ky_epi_lexicon17"),
    "lg": ("lg_vxc_acoustic20", "lg_vxc_lexicon20"),
    "mn": ("mn_epi_acoustic19", "mn_epi_lexicon19"),
    "ro": ("ro_xpf_acoustic17", "ro_xpf_lexicon17"),
    "ta": ("ta_epi_acoustic17", "ta_epi_lexicon17"),
    "tt": ("tt_xpf_acoustic20", "tt_xpf_lexicon20"),
    "ug": ("ug_xpf_acoustic17", "ug_xpf_lexicon17"),
    "uz": ("uz_epi_acoustic17", "uz_epi_lexicon17"),
    "it": ("it_vxc_acoustic17", "italian"),
}
# The six languages the owner put on the Epitran route (Q34, step 2).
EPITRAN = {"bn", "ky", "uz", "mn", "ta", "it"}
HK_CANTONESE = "fb454ed8efbf5ef47904365e3b869d2b0a403877"


@pytest.mark.parametrize("language", sorted(OFFICIAL))
def test_an_official_row_is_its_mfa_trio_with_its_own_g2p_and_names_the_licence_question(language):
    spec = spec_for(load_models(), language)
    trio = (spec.acoustic, spec.acoustic_version, spec.dictionary, spec.dictionary_version, spec.g2p, spec.g2p_version)
    assert trio == OFFICIAL[language]
    assert spec.status == "downloaded"
    assert language not in EPITRAN_CODES
    assert "ADR 0024" in spec.note


@pytest.mark.parametrize("language", sorted(VOXCOMMUNIS))
def test_a_voxcommunis_row_has_its_model_and_lexicon_and_epitran_or_a_trained_g2p(language):
    spec = spec_for(load_models(), language)
    assert (spec.acoustic, spec.dictionary) == VOXCOMMUNIS[language]
    assert (spec.acoustic_version, spec.dictionary_version, spec.status) == (REVISION, REVISION, "external")
    assert "CC0" in spec.note
    if language in EPITRAN:
        assert language in EPITRAN_CODES
        assert spec.g2p is None
    else:
        assert language not in EPITRAN_CODES
        assert (spec.g2p, spec.g2p_version) == (f"{language}_openvad", OPENVAD_G2P_VERSION)


def test_cantonese_is_the_hkcantonese_model_with_its_character_lexicon_and_no_g2p():
    """No G2P generalises from a character-level lexicon, so an unseen character becomes `spn` (owner, 2026-11-20)."""
    spec = spec_for(load_models(), "yue")
    assert (spec.acoustic, spec.acoustic_version) == ("acoustic_model_cv19_v3", HK_CANTONESE)
    assert (spec.dictionary, spec.dictionary_version) == ("cv19_val_lexicon_v3", HK_CANTONESE)
    assert (spec.g2p, spec.g2p_version, spec.status) == (None, None, "external")
    assert "yue" not in EPITRAN_CODES
    assert "MIT" in spec.note
    assert "spn" in spec.note


def test_a_trained_g2p_needs_the_dictionary_it_is_trained_on(tmp_path):
    table = _table(
        tmp_path,
        language="xx",
        dictionary="",
        dictionary_version="",
        g2p="xx_openvad",
        g2p_version="1",
        status="external",
    )
    with pytest.raises(ValueError, match="xx: a trained G2P model needs a dictionary"):
        load_models(table)


def test_a_g2p_model_is_trained_by_openvad_only_when_its_name_ends_in_the_suffix():
    assert is_trained_g2p("xx_openvad")
    assert not is_trained_g2p("german_mfa")
    assert not is_trained_g2p(None)


def test_no_row_has_both_an_epitran_code_and_a_trained_g2p():
    for language, spec in load_models().items():
        assert not (is_trained_g2p(spec.g2p) and language in EPITRAN_CODES), language


@pytest.mark.parametrize("cells", [("", "3.0.0"), ("german_mfa", "")], ids=["no_model", "no_version"])
def test_a_row_needs_an_acoustic_model_and_its_version(tmp_path, cells):
    table = _table(tmp_path, acoustic=cells[0], acoustic_version=cells[1])
    with pytest.raises(ValueError, match="de needs an acoustic model and a version"):
        load_models(table)


@pytest.mark.parametrize("status", ["open", ""])
def test_a_row_with_a_status_the_table_does_not_know_is_refused(tmp_path, status):
    """No row is `open` (ADR 0025), so a stray one is a mistake, not a gap."""
    with pytest.raises(
        ValueError, match=rf"de has status '{status}', not one of \['downloaded', 'external', 'listed'\]"
    ):
        load_models(_table(tmp_path, status=status))


@pytest.mark.parametrize("cells", [("german_mfa", ""), ("", "3.0.0")], ids=["no_version", "no_model"])
def test_a_g2p_model_and_its_version_come_together(tmp_path, cells):
    table = _table(tmp_path, g2p=cells[0], g2p_version=cells[1])
    with pytest.raises(ValueError, match="de has a G2P model without a version or the reverse"):
        load_models(table)
