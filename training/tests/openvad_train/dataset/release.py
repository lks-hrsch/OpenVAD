# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import dataclasses
import hashlib
import json
import os
import re
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from openvad_train.dataset import index, release
from openvad_train.dataset.config import FULL, SLICE, work_dir
from openvad_train.raw import cache_dir, take_share_lock


CFG = dataclasses.replace(SLICE, name="release-test", sources=("fake", "other", "asis"), languages=None)


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    for name in ("fake", "other"):
        monkeypatch.setitem(index.SOURCES, name, SimpleNamespace(MFA_ALIGNED=True, SOURCE=name))
    monkeypatch.setitem(index.SOURCES, "asis", SimpleNamespace(MFA_ALIGNED=False, SOURCE="asis"))
    return tmp_path


def words_root(cfg=CFG) -> Path:
    return work_dir(cfg) / "words"


def make_source(cfg, source, languages=("de", "en"), batches=2) -> Path:
    """One source's align output with distinct bytes per file, the released kinds and the unreleased ones."""
    base = words_root(cfg) / source
    for language in languages:
        (base / language / "dropped").mkdir(parents=True)
        for b in range(batches):
            (base / language / f"{b:05d}.parquet").write_bytes(f"words {source} {language} {b}".encode())
            (base / language / "dropped" / f"{b:05d}.parquet").write_bytes(f"drops {source} {language} {b}".encode())
        (base / language / "rules.json").write_text(f'{{"rules": "{language}"}}')
        (base / language / "state.json").write_text(json.dumps({"batches": [f"digest{b}" for b in range(batches)]}))
        (base / language / "calibration.json").write_text("{}")  # not released
        (base / language / "lexicon.dict").write_text("a b c")  # not released (ADR 0024 decision 7)
        (base / language / "00002.parquet.tmp").write_bytes(b"cut short")
    (base / "dropped.parquet").write_bytes(b"union")  # derived from the drop tables
    (base / "align-timing.json").write_text("{}")  # machine timings
    (base / "manifest.json").write_text(json.dumps({"stage": "align", "languages": {key: {} for key in languages}}))
    index_dir = work_dir(cfg) / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"language": list(languages) * 3}).write_parquet(index_dir / f"{source}.parquet")
    return base


@pytest.fixture
def tree(data):
    for source in ("fake", "other"):
        make_source(CFG, source)
    return words_root()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_released_files_are_the_word_and_drop_tables_rules_state_and_the_align_manifest(tree):
    listed = release.released_files(tree, ["fake"])
    assert listed == sorted(listed)
    assert listed == [
        "fake/de/00000.parquet",
        "fake/de/00001.parquet",
        "fake/de/dropped/00000.parquet",
        "fake/de/dropped/00001.parquet",
        "fake/de/rules.json",
        "fake/de/state.json",
        "fake/en/00000.parquet",
        "fake/en/00001.parquet",
        "fake/en/dropped/00000.parquet",
        "fake/en/dropped/00001.parquet",
        "fake/en/rules.json",
        "fake/en/state.json",
        "fake/manifest.json",
    ]
    assert release.released_files(tree, ["fake", "other"]) == sorted(
        release.released_files(tree, ["fake"]) + release.released_files(tree, ["other"])
    )


def test_a_source_without_a_words_folder_has_no_released_files(tree):
    assert release.released_files(tree, ["asis"]) == []


def test_the_digest_is_over_a_sha256sum_listing_sorted_by_path():
    files = {"b/x": "2" * 64, "a/y": "1" * 64}
    listing = f"{'1' * 64}  a/y\n{'2' * 64}  b/x\n"
    assert release.release_digest(files) == hashlib.sha256(listing.encode()).hexdigest()
    assert release.release_digest(dict(reversed(files.items()))) == release.release_digest(files)
    assert release.release_digest({**files, "a/y": "3" * 64}) != release.release_digest(files)
    assert release.release_digest({"a/z": "1" * 64, "b/x": "2" * 64}) != release.release_digest(files)


def test_at_most_eight_files_are_read_at_once(tree, monkeypatch):
    live, peak, lock = 0, 0, threading.Lock()
    real = release.file_hash

    def counting(path, algo):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        try:
            return real(path, algo)
        finally:
            with lock:
                live -= 1

    monkeypatch.setattr(release, "file_hash", counting)
    for i in range(40):
        (tree / "fake" / f"extra{i}.bin").write_bytes(os.urandom(1 << 16))
    release.hash_files(tree, [f"fake/extra{i}.bin" for i in range(40)])
    assert 1 <= peak <= 8


# ------------------------------------------------------------------------------------------------ align-release


def test_write_release_lists_every_released_file_with_its_hash_and_returns_the_release_hash(tree):
    digest = release.write_release(CFG)
    written = json.loads((tree / "release.json").read_text())
    files = release.released_files(tree, ["fake", "other"])
    assert list(written["files"]) == files
    assert written["files"] == {p: sha(tree / p) for p in files}
    assert written["release_sha256"] == digest == release.release_digest(written["files"])


def test_write_release_changes_no_table(tree):
    before = {p: (sha(p), p.stat().st_mtime_ns) for p in tree.rglob("*") if p.is_file()}
    release.write_release(CFG)
    after = {p: (sha(p), p.stat().st_mtime_ns) for p in tree.rglob("*") if p.is_file() and p.name != "release.json"}
    assert after == before


def test_write_release_leaves_out_a_source_that_is_not_aligned_by_mfa(tree):
    make_source(CFG, "asis")
    release.write_release(CFG)
    assert not any(p.startswith("asis/") for p in json.loads((tree / "release.json").read_text())["files"])


def test_write_release_refuses_while_an_align_lock_is_held_and_writes_nothing(tree):
    cache_dir().mkdir(parents=True, exist_ok=True)
    lock = take_share_lock(f"align-{CFG.name}-fake-de")  # this process holds it: a live holder
    try:
        with pytest.raises(release.ReleaseError, match=rf"align-{CFG.name}-fake-de.*pid {os.getpid()}"):
            release.write_release(CFG)
    finally:
        lock.unlink()
    assert not (tree / "release.json").exists()


def test_a_stale_align_lock_does_not_stop_a_release(tree):
    cache_dir().mkdir(parents=True, exist_ok=True)
    stale = cache_dir() / f"align-{CFG.name}-fake.fetching"
    stale.write_text(f"host={socket.gethostname()} pid=999999999")
    release.write_release(CFG)
    assert (tree / "release.json").is_file()
    assert not stale.exists()


def test_the_lock_of_another_build_does_not_stop_a_release(tree):
    cache_dir().mkdir(parents=True, exist_ok=True)
    lock = take_share_lock("align-openvad-slice-fake-de")
    try:
        release.write_release(CFG)
    finally:
        lock.unlink()
    assert (tree / "release.json").is_file()


def test_write_release_refuses_a_language_with_tables_that_the_align_manifest_does_not_judge(tree):
    (tree / "fake" / "manifest.json").write_text(json.dumps({"languages": {"de": {}}}))
    with pytest.raises(release.ReleaseError, match=r"fake.*\ben\b.*not judge"):
        release.write_release(CFG)
    assert not (tree / "release.json").exists()


def test_write_release_refuses_a_language_that_is_begun_and_has_no_table_yet(tree):
    begun = tree / "fake" / "fr"
    begun.mkdir()
    (begun / "state.json").write_text("{}")
    with pytest.raises(release.ReleaseError, match=r"fake.*\bfr\b.*not judge"):
        release.write_release(CFG)


def test_write_release_refuses_an_index_language_that_no_align_run_judged(tree):
    pl.DataFrame({"language": ["de", "en", "ru"]}).write_parquet(work_dir(CFG) / "index" / "fake.parquet")
    with pytest.raises(release.ReleaseError, match=r"fake.*\bru\b.*neither judged"):
        release.write_release(CFG)
    assert not (tree / "release.json").exists()


def test_an_index_language_that_is_held_out_is_not_missing(tree):
    pl.DataFrame({"language": ["de", "en", "it"]}).write_parquet(work_dir(CFG) / "index" / "fake.parquet")
    (tree / "fake" / "manifest.json").write_text(json.dumps({"languages": {"de": {}, "en": {}}}))
    release.write_release(dataclasses.replace(CFG, held_out={"it": "owner hold"}))
    assert (tree / "release.json").is_file()


def test_the_skipped_languages_of_an_older_manifest_judge_nothing(tree):
    pl.DataFrame({"language": ["de", "en", "ru"]}).write_parquet(work_dir(CFG) / "index" / "fake.parquet")
    (tree / "fake" / "manifest.json").write_text(
        json.dumps({"languages": {"de": {}, "en": {}}, "skipped_languages": {"ru": "open: no model decided"}})
    )
    with pytest.raises(release.ReleaseError, match=r"fake.*\bru\b.*neither judged"):
        release.write_release(CFG)


def test_write_release_refuses_a_source_without_an_align_manifest(tree):
    (tree / "fake" / "manifest.json").unlink()
    with pytest.raises(release.ReleaseError, match=r"fake.*no align manifest"):
        release.write_release(CFG)


def test_write_release_refuses_a_source_without_word_tables(tree):
    for table in (tree / "other").glob("*/*.parquet"):
        table.unlink()
    with pytest.raises(release.ReleaseError, match=r"other.*no words tables"):
        release.write_release(CFG)
    assert not (tree / "release.json").exists()


def test_every_unfinished_batch_of_every_language_is_named_and_nothing_is_written(tree):
    (tree / "fake" / "de" / "00001.parquet").unlink()  # the manifest of an earlier run still judges `de`
    (tree / "other" / "en" / "00000.parquet").unlink()
    with pytest.raises(release.ReleaseError, match=r"not finished") as error:
        release.write_release(CFG)
    assert "fake/de: 1 of 2 batches, first 00001" in str(error.value)
    assert "other/en: 1 of 2 batches, first 00000" in str(error.value)
    assert not (tree / "release.json").exists()


def test_a_language_that_did_not_calibrate_has_a_state_and_no_tables_and_is_finished(tree):
    # `_calibrate` returned no rules: the state was written, no batch was ever aligned.
    for table in [*(tree / "fake" / "en").glob("*.parquet"), *(tree / "fake" / "en" / "dropped").glob("*.parquet")]:
        table.unlink()
    (tree / "fake" / "en" / "rules.json").unlink()
    release.write_release(CFG)
    assert "fake/en/state.json" in json.loads((tree / "release.json").read_text())["files"]


def test_an_unreadable_state_is_refused_not_trusted(tree):
    (tree / "fake" / "de" / "state.json").write_text("not json")
    with pytest.raises(release.ReleaseError, match=r"fake/de/state\.json"):
        release.write_release(CFG)


def test_write_release_refuses_the_tables_of_a_held_out_language_and_names_them(tree):
    held = dataclasses.replace(CFG, held_out={"en": "owner hold"})
    with pytest.raises(release.ReleaseError, match=r"held-out.*fake/en.*other/en"):
        release.write_release(held)
    assert not (tree / "release.json").exists()


def test_write_release_refuses_the_tables_of_a_held_out_pair_for_its_source_only(tree):
    held = dataclasses.replace(CFG, held_out_pairs={"fake/en": "over the bar"})
    with pytest.raises(release.ReleaseError, match=r"held-out.*fake/en") as error:
        release.write_release(held)
    assert "other/en" not in str(error.value)
    assert not (tree / "release.json").exists()


def test_an_index_language_held_out_as_a_pair_is_not_missing_in_that_source_only(tree):
    pl.DataFrame({"language": ["de", "en", "it"]}).write_parquet(work_dir(CFG) / "index" / "fake.parquet")
    with pytest.raises(release.ReleaseError, match=r"fake.*\bit\b.*neither judged"):
        release.write_release(dataclasses.replace(CFG, held_out_pairs={"other/it": "over the bar"}))
    release.write_release(dataclasses.replace(CFG, held_out_pairs={"fake/it": "over the bar"}))
    assert (tree / "release.json").is_file()


def test_a_configured_release_that_the_tables_no_longer_match_stops_the_write(tree):
    frozen = release.write_release(CFG)
    (tree / "fake" / "de" / "00000.parquet").write_bytes(b"changed")
    pinned = dataclasses.replace(CFG, alignment_release=frozen)
    before = (tree / "release.json").read_text()
    with pytest.raises(release.ReleaseError, match=rf"expects {frozen}"):
        release.write_release(pinned)
    assert (tree / "release.json").read_text() == before


def test_a_configured_release_that_the_tables_match_is_written_again(tree):
    frozen = release.write_release(CFG)
    assert release.write_release(dataclasses.replace(CFG, alignment_release=frozen)) == frozen


# ------------------------------------------------------------------------------------------------ plan's check


@pytest.fixture
def frozen(tree):
    return dataclasses.replace(CFG, alignment_release=release.write_release(CFG))


def test_tables_that_match_the_configured_release_pass_and_the_record_names_it(frozen):
    record = release.check_release(frozen, ["fake", "other"])
    assert record == {
        "enforced": True,
        "release_sha256": frozen.alignment_release,
        "read_sha256": frozen.alignment_release,
        "sources": ["fake", "other"],
        "files": 26,
    }


def test_a_plan_of_one_source_hashes_only_its_files_and_records_the_digest_of_what_it_read(frozen, tree):
    (tree / "other" / "de" / "00000.parquet").write_bytes(b"changed after the release")  # not planned: not read
    record = release.check_release(frozen, ["fake"])
    assert (record["enforced"], record["release_sha256"], record["sources"], record["files"]) == (
        True,
        frozen.alignment_release,
        ["fake"],
        13,
    )
    assert record["read_sha256"] != frozen.alignment_release
    assert record["read_sha256"] == release.release_digest(
        {p: v for p, v in json.loads((tree / "release.json").read_text())["files"].items() if p.startswith("fake/")}
    )


@pytest.mark.parametrize(
    "name", ["fake/de/00000.parquet", "fake/en/dropped/00001.parquet", "fake/de/rules.json", "fake/manifest.json"]
)
def test_a_changed_released_file_is_refused_by_name(frozen, tree, name):
    (tree / name).write_bytes(b"one byte moved")
    with pytest.raises(release.ReleaseError, match=rf"changed since the release.*{re.escape(name)}"):
        release.check_release(frozen, ["fake"])


def test_a_missing_released_file_is_refused_by_name(frozen, tree):
    (tree / "fake" / "en" / "00001.parquet").unlink()
    with pytest.raises(release.ReleaseError, match=r"missing.*fake/en/00001\.parquet"):
        release.check_release(frozen, ["fake"])


def test_an_extra_table_is_refused_by_name(frozen, tree):
    (tree / "fake" / "de" / "00002.parquet").write_bytes(b"a batch the release does not list")
    with pytest.raises(release.ReleaseError, match=r"not in the release.*fake/de/00002\.parquet"):
        release.check_release(frozen, ["fake"])


def test_a_whole_language_that_the_release_lacks_is_refused(frozen, tree):
    (tree / "fake" / "fr").mkdir()
    (tree / "fake" / "fr" / "00000.parquet").write_bytes(b"x")
    with pytest.raises(release.ReleaseError, match=r"not in the release.*fake/fr/00000\.parquet"):
        release.check_release(frozen, ["fake"])


def test_files_the_release_leaves_out_do_not_matter(frozen, tree):
    (tree / "fake" / "dropped.parquet").write_bytes(b"rebuilt, with other bytes")
    (tree / "fake" / "align-timing.json").write_text('{"runs": [1]}')
    (tree / "fake" / "de" / "calibration.json").write_text('{"changed": true}')
    (tree / "fake" / "de" / "lexicon.dict").write_text("another lexicon")
    release.check_release(frozen, ["fake"])


@pytest.mark.parametrize("text", ["not json", "{}", '{"files": ["a"]}', '{"files": null}', "[]"])
def test_a_malformed_release_file_is_a_release_error_and_not_a_traceback(frozen, tree, text):
    (tree / "release.json").write_text(text)
    with pytest.raises(release.ReleaseError, match=r"release\.json is not a release file"):
        release.check_release(frozen, ["fake"])


def test_a_stamp_moves_when_a_released_table_is_added_removed_rewritten_or_touched(tree):
    def stamp():
        return release.release_stamp(CFG, ["fake"])

    before = stamp()
    assert before == stamp()
    table = tree / "fake" / "de" / "00000.parquet"
    stat = table.stat()
    os.utime(table, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    touched = stamp()
    assert touched != before
    table.write_bytes(table.read_bytes() + b"0")
    rewritten = stamp()
    assert rewritten != touched
    (tree / "fake" / "de" / "00002.parquet").write_bytes(b"new batch")
    added = stamp()
    assert added != rewritten
    (tree / "fake" / "de" / "00002.parquet").unlink()
    table.unlink()
    assert stamp() != added


def test_a_stamp_ignores_what_is_not_released_and_what_other_sources_do(tree):
    before = release.release_stamp(CFG, ["fake"])
    (tree / "fake" / "dropped.parquet").write_bytes(b"rebuilt by an align run")
    (tree / "other" / "de" / "00000.parquet").write_bytes(b"another source")
    assert release.release_stamp(CFG, ["fake"]) == before


def test_assert_unchanged_names_the_files_that_moved(tree):
    before = release.release_stamp(CFG, ["fake"])
    release.assert_unchanged(CFG, ["fake"], before)
    (tree / "fake" / "en" / "00001.parquet").write_bytes(b"rewritten")
    (tree / "fake" / "de" / "00002.parquet").write_bytes(b"new")
    with pytest.raises(release.ReleaseError, match=r"changed while.*fake/de/00002\.parquet.*fake/en/00001\.parquet"):
        release.assert_unchanged(CFG, ["fake"], before)


def test_a_missing_release_file_is_refused_and_says_where_it_belongs(frozen, tree):
    (tree / "release.json").unlink()
    with pytest.raises(release.ReleaseError, match=r"release\.json.*is missing"):
        release.check_release(frozen, ["fake"])


def test_a_release_file_whose_list_is_not_the_configured_release_is_refused(frozen, tree):
    written = json.loads((tree / "release.json").read_text())
    written["files"]["fake/de/00000.parquet"] = "0" * 64  # a hash edited to match a changed table
    (tree / "release.json").write_text(json.dumps(written))
    with pytest.raises(release.ReleaseError, match=r"lists release [0-9a-f]{64}, the configuration expects"):
        release.check_release(frozen, ["fake"])


def test_a_set_mismatch_stops_before_any_table_is_hashed(frozen, tree, monkeypatch):
    (tree / "fake" / "de" / "00000.parquet").unlink()
    monkeypatch.setattr(release, "hash_files", lambda *a: pytest.fail("hashed before the file set was checked"))
    with pytest.raises(release.ReleaseError, match="missing"):
        release.check_release(frozen, ["fake"])


def test_a_long_list_of_offenders_is_cut_short_with_a_count(frozen, tree):
    for i in range(30):
        (tree / "fake" / "de" / f"{i + 10:05d}.parquet").write_bytes(b"x")
    with pytest.raises(release.ReleaseError, match=r"30 files not in the release.*and 20 more"):
        release.check_release(frozen, ["fake"])


def test_without_a_configured_release_the_digest_of_what_was_read_is_recorded_and_nothing_is_enforced(tree):
    record = release.check_release(CFG, ["fake", "other"])
    files = {p: sha(tree / p) for p in release.released_files(tree, ["fake", "other"])}
    assert record == {
        "enforced": False,
        "release_sha256": None,
        "read_sha256": release.release_digest(files),
        "sources": ["fake", "other"],
        "files": 26,
    }


def test_without_a_configured_release_no_release_file_is_needed_and_changed_tables_pass(tree):
    release.write_release(CFG)
    (tree / "fake" / "de" / "00000.parquet").write_bytes(b"re-aligned")
    assert release.check_release(CFG, ["fake"])["enforced"] is False


def test_the_cli_writes_the_release_and_prints_its_hash(tree, capsys, monkeypatch):
    monkeypatch.setattr(release, "CONFIGS", {"full": CFG})
    release.main(["--config", "full"])
    assert (json.loads((tree / "release.json").read_text()))["release_sha256"] in capsys.readouterr().out


def test_the_cli_turns_a_refusal_into_an_exit_with_the_message(tree, monkeypatch):
    monkeypatch.setattr(release, "CONFIGS", {"full": CFG})
    (tree / "fake" / "manifest.json").unlink()
    with pytest.raises(SystemExit, match="no align manifest"):
        release.main(["--config", "full"])


def test_the_cli_takes_the_full_configuration_only(capsys):
    with pytest.raises(SystemExit):
        release.main(["--config", "slice"])


def test_the_full_configuration_has_exactly_the_sources_of_adr_0024_decision_7_to_release():
    assert release.mfa_sources(FULL) == [
        "common-voice",
        "mls",
        "fleurs",
        "voxpopuli",
        "speech-commands",
    ]
