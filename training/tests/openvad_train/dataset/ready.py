# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import json
import struct
import zipfile
import zlib
from types import SimpleNamespace

import pytest

from align_support import textgrid
from openvad_train.dataset import align, ready
from openvad_train.dataset.config import CONFIGS, SLICE, work_dir
from openvad_train.dataset.handcheck import handcheck_dir, manual_dir
from openvad_train.dataset.parquet_io import write_parquet
from openvad_train.dataset.schema import Timing
from openvad_train.raw import data_dir, raw_dir, write_manifest
from openvad_train.sources.voxcommunis import fetch as voxcommunis


WORDS = [(300, 900), (1200, 1600)]  # the gap is 300 ms, so G = 200 ms leaves it open
DURATION_MS = 2000
N_SAMPLES = DURATION_MS * 16
FRAMES = DURATION_MS // 10


def _words_grid(words_ms, *, cleanup=True):
    """A TextGrid of the VoxCommunis kind (silence is an empty text) or, without `cleanup`, the `<eps>` kind."""
    return textgrid([(a / 1000, b / 1000, "w") for a, b in words_ms], DURATION_MS / 1000, cleanup)


def _speech_grid(speech_ms):
    """A hand label: one `speech` tier."""
    cells, at = [], 0
    for a, b in speech_ms:
        if a > at:
            cells.append((at, a, ""))
        cells.append((a, b, "speech"))
        at = b
    if at < DURATION_MS:
        cells.append((at, DURATION_MS, ""))
    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        f"xmin = 0\nxmax = {DURATION_MS / 1000}\ntiers? <exists>\nsize = 1\nitem []:",
        '    item [1]:\n        class = "IntervalTier"\n        name = "speech"',
        f"        xmin = 0\n        xmax = {DURATION_MS / 1000}\n        intervals: size = {len(cells)}",
    ]
    for i, (a, b, t) in enumerate(cells, 1):
        lines.append(f"        intervals [{i}]:\n            xmin = {a / 1000}\n            xmax = {b / 1000}")
        lines.append(f'            text = "{t}"')
    return "\n".join(lines) + "\n"


class World:
    """A build `ready-test` with words tables, VoxCommunis archives, a hand-label store and the archive manifest."""

    def __init__(self, monkeypatch, tmp_path):
        monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path / "data"))
        self.monkeypatch = monkeypatch
        archives: dict[str, str] = {}  # only the languages of the test, not the 35 of the fetch
        monkeypatch.setattr(voxcommunis, "VOXCOMMUNIS_ARCHIVES", archives)
        monkeypatch.setattr(ready, "VOXCOMMUNIS_ARCHIVES", archives)
        self.cfg = dataclasses.replace(SLICE, name="ready-test", sources=("common-voice",), languages=None)
        monkeypatch.setitem(CONFIGS, self.cfg.name, self.cfg)
        self.index: dict[str, dict] = {}

    def archive(self, language, grids: dict[str, str], compression=zipfile.ZIP_STORED):
        self.monkeypatch.setitem(voxcommunis.VOXCOMMUNIS_ARCHIVES, language, f"{language}_xpf_textgrids17_acoustic17")
        path = voxcommunis.archive_path(language)
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", compression) as z:
            for clip, text in grids.items():
                z.writestr(f"{clip}.TextGrid", text)

    def table(self, language, rows: dict[str, tuple[list, list]], source="common-voice"):
        timings = [
            Timing(clip, "word", speech, mask, {"loglik": -1.0, "duration_ms": DURATION_MS}, "p")
            for clip, (speech, mask) in rows.items()
        ]
        directory = work_dir(self.cfg) / "words" / source / language
        directory.mkdir(parents=True)
        asyncio.run(write_parquet({directory / "00000.parquet": align._table(timings)}))

    def hand(self, name, language, clip, speech_ms, *, source="common-voice"):
        """A clip labelled by LHI; our labels for it come from the words tables of the build."""
        self.index[name] = {
            "source": source,
            "language": language,
            "clip_id": clip,
            "n_samples": N_SAMPLES,
        }
        user = manual_dir() / "LHI"
        user.mkdir(parents=True, exist_ok=True)
        (manual_dir() / "index.json").write_text(json.dumps({"clips": self.index}), encoding="utf-8")
        (user / f"{name}.TextGrid").write_text(_speech_grid(speech_ms), encoding="utf-8")

    def fetched(self):
        """The manifest that the fetch writes last."""
        write_manifest(raw_dir("voxcommunis"), {"revision": "rev"})

    def run(self, **options):
        self.fetched()
        return ready.run_ready_compare(self.cfg, **options)


@pytest.fixture
def world(monkeypatch, tmp_path):
    return World(monkeypatch, tmp_path)


def _markdown(world) -> str:
    return (handcheck_dir(world.cfg) / "ready-report.md").read_text()


def _one_clip(world, ready_ms, ours_ms=WORDS, hand_ms=WORDS, *, cleanup=True, mask=()):
    """One language, `xx`, with a hand clip and the same clip in the table and the archive."""
    world.archive("xx", {"c1": _words_grid(ready_ms, cleanup=cleanup)})
    world.table("xx", {"c1": (ours_ms, list(mask))})
    world.hand("h0001", "xx", "c1", hand_ms)
    return world.run()


# ---------------------------------------------------------------------------------------------------- accuracy


def test_a_clip_scored_against_itself_agrees_in_full_with_no_offset(world):
    report = _one_clip(world, WORDS)
    xx = report["accuracy"]["per_language"]["xx"]
    for side in ("ready", "ours"):
        assert xx[side]["frame_agreement"] == 1.0
        assert xx[side]["frames"] == FRAMES
        assert xx[side]["onsets"]["within_20_ms"] == xx[side]["offsets"]["within_20_ms"] == 1.0
    assert xx["paired"]["difference"] == 0.0
    assert (xx["paired"]["ready_better"], xx["paired"]["ours_better"], xx["paired"]["equal"]) == (0, 0, 1)
    agreement = report["agreement"]["per_language"]["xx"]
    assert agreement["frame_agreement"] == 1.0
    assert (agreement["median_first_onset_ms"], agreement["median_last_offset_ms"]) == (0, 0)
    assert agreement["flags"] == []


def test_the_empty_and_the_eps_silence_of_a_grid_give_the_same_labels(world):
    shifted = [(260, 900), (1200, 1600)]
    plain = _one_clip(world, shifted, cleanup=True)
    world.archive("xx", {"c1": _words_grid(shifted, cleanup=False)})
    assert ready.run_ready_compare(world.cfg) == plain


def test_a_shifted_onset_is_a_signed_offset_and_costs_frames_in_the_agreement(world):
    report = _one_clip(world, [(260, 900), (1200, 1600)])  # VoxCommunis starts 40 ms before ours and the hand label
    agreement = report["agreement"]["per_language"]["xx"]
    assert agreement["median_first_onset_ms"] == -40
    assert agreement["median_last_offset_ms"] == 0
    assert agreement["frame_agreement"] == (FRAMES - 4) / FRAMES
    assert agreement["onsets_within_20_ms"] == 0.5  # the second onset is exact, the first is 40 ms off
    assert agreement["onsets_within_50_ms"] == 1.0
    xx = report["accuracy"]["per_language"]["xx"]
    assert xx["ready"]["frame_agreement"] == (FRAMES - 4) / FRAMES
    assert xx["ours"]["frame_agreement"] == 1.0
    assert xx["paired"]["difference"] == -4 / FRAMES
    assert xx["paired"]["ours_better"] == 1


def test_the_last_offset_is_taken_at_the_last_run_and_the_first_onset_at_the_first(world):
    # VoxCommunis ends the last word 100 ms late and starts the first one on time, so the first run differs in neither.
    agreement = _one_clip(world, [(300, 900), (1200, 1700)])["agreement"]["per_language"]["xx"]
    assert agreement["median_first_onset_ms"] == 0
    assert agreement["median_last_offset_ms"] == 100


def test_the_side_that_is_closer_to_the_hand_label_wins_the_paired_difference(world):
    world.archive("xx", {"c1": _words_grid(WORDS)})
    world.table("xx", {"c1": ([(300, 1000), (1200, 1600)], [])})  # ours runs 100 ms past the hand label
    world.hand("h0001", "xx", "c1", WORDS)
    paired = world.run()["accuracy"]["per_language"]["xx"]["paired"]
    assert paired["difference"] == 10 / FRAMES
    assert (paired["ready_better"], paired["ours_better"]) == (1, 0)


def test_the_frames_a_clip_masks_are_left_out_of_both_sides(world):
    # VoxCommunis speaks 100 ms past ours, all of it inside the masked stretch
    report = _one_clip(world, [(300, 1000), (1200, 1600)], ours_ms=WORDS, mask=[(850, 1150)])
    xx = report["accuracy"]["per_language"]["xx"]
    assert xx["ready"]["frames"] == xx["ours"]["frames"] == FRAMES - 30
    assert xx["ready"]["frame_agreement"] == xx["ours"]["frame_agreement"] == 1.0


def test_a_hand_clip_the_archive_lacks_is_counted_and_not_an_error(world):
    world.archive("xx", {"c1": _words_grid(WORDS)})
    world.table("xx", {"c1": (WORDS, []), "c2": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    world.hand("h0002", "xx", "c2", WORDS)
    report = world.run()
    xx = report["accuracy"]["per_language"]["xx"]
    assert (xx["hand_labelled"], xx["not_in_archive"], xx["ready"]["clips"]) == (2, 1, 1)
    assert report["agreement"]["per_language"]["xx"]["not_in_archive"] == 1
    assert "Hand clips without a usable archive member: xx 1 missing, 0 unreadable.\n" in _markdown(world)


def _data_start(path, member):
    """Where the data of `member` of the zip at `path` starts, after its local header."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member)
    lengths = path.read_bytes()[info.header_offset + 26 : info.header_offset + 30]
    name_length, extra_length = struct.unpack("<HH", lengths)
    return info.header_offset + 30 + name_length + extra_length


def _damage(path, member):
    """Flip bytes inside the deflate stream of `member` of the zip at `path`, leaving the central directory intact."""
    raw = bytearray(path.read_bytes())
    start = _data_start(path, member) + 10
    for i in range(start, start + 60):
        raw[i] ^= 0xFF
    path.write_bytes(raw)


def _unparsable_member(world):
    world.archive("xx", {"c1": _words_grid(WORDS), "c2": "File type = broken"})


def _damaged_deflate_member(world):
    world.archive("xx", {"c1": _words_grid(WORDS), "c2": _words_grid(WORDS)}, zipfile.ZIP_DEFLATED)
    path = voxcommunis.archive_path("xx")
    _damage(path, "c2.TextGrid")
    with pytest.raises(zlib.error), zipfile.ZipFile(path) as z:  # zipfile lets it out, as itself
        z.read("c2.TextGrid")


def _bad_checksum_member(world):
    world.archive("xx", {"c1": _words_grid(WORDS), "c2": _words_grid(WORDS)})
    path = voxcommunis.archive_path("xx")
    raw = bytearray(path.read_bytes())
    raw[_data_start(path, "c2.TextGrid")] ^= 0x01  # the text stays ASCII, so only the checksum is wrong
    path.write_bytes(raw)
    with pytest.raises(zipfile.BadZipFile, match="Bad CRC-32"), zipfile.ZipFile(path) as z:
        z.read("c2.TextGrid")


@pytest.mark.parametrize("damage", [_unparsable_member, _damaged_deflate_member, _bad_checksum_member])
def test_a_damaged_member_is_counted_and_leaves_the_totals(world, damage):
    damage(world)
    world.table("xx", {"c1": (WORDS, []), "c2": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    world.hand("h0002", "xx", "c2", WORDS)
    report = world.run()
    assert report["accuracy"]["per_language"]["xx"]["unreadable"] == 1
    assert report["accuracy"]["per_language"]["xx"]["ours"]["clips"] == 1
    assert report["agreement"]["per_language"]["xx"]["unreadable"] == 1
    assert report["agreement"]["per_language"]["xx"]["compared"] == 1
    assert "Hand clips without a usable archive member: xx 0 missing, 1 unreadable.\n" in _markdown(world)


def test_a_labelled_clip_without_a_voxcommunis_set_is_counted_by_source_and_language(world):
    world.archive("xx", {"c1": _words_grid(WORDS)})
    world.table("xx", {"c1": (WORDS, [])})
    world.table("xx", {"m1": (WORDS, [])}, source="mls")
    world.table("de", {"d1": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    world.hand("h0002", "de", "d1", WORDS)  # Common Voice, but no German archive
    world.hand("h0003", "xx", "m1", WORDS, source="mls")  # an archive of the language, but Common Voice only
    report = world.run()
    assert report["accuracy"]["no_ready_set"] == {"common-voice/de": 1, "mls/xx": 1}
    assert list(report["accuracy"]["per_language"]) == ["xx"]
    expected = "2 labelled clips have no VoxCommunis set (source/language): common-voice/de 1, mls/xx 1.\n"
    assert expected in _markdown(world)


def test_a_clip_nobody_labelled_is_not_scored(world):
    world.archive("xx", {"c1": _words_grid(WORDS), "c2": _words_grid(WORDS)})
    world.table("xx", {"c1": (WORDS, []), "c2": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    world.hand("h0002", "xx", "c2", [])  # a TextGrid with no text: not labelled yet
    assert world.run()["accuracy"]["per_language"]["xx"]["hand_labelled"] == 1


def test_a_clip_that_our_tables_lack_is_left_out_and_counted(world):
    world.archive("xx", {"c1": _words_grid(WORDS)})
    world.table("xx", {"c9": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    report = world.run()
    assert report["accuracy"]["left_out"] == {"xx": 1}
    assert report["accuracy"]["per_language"] == {}
    assert report["accuracy"]["all"]["paired"] is None
    assert 'Left out, not in the words tables of `ready-test`: {"xx": 1}.\n' in _markdown(world)


# ------------------------------------------------------------------------------------------ the paired difference


def test_the_interval_of_identical_clips_is_the_difference_itself():
    paired = ready.paired_difference([(100, 100, 90)] * 5)
    assert paired == {
        "clips": 5,
        "difference": 0.1,
        "ci95": [0.1, 0.1],
        "ready_better": 5,
        "ours_better": 0,
        "equal": 0,
    }


def test_the_interval_is_seeded_and_holds_the_difference_when_the_clips_differ():
    rows = [(100, 99, 95), (100, 90, 97), (150, 140, 120), (80, 80, 80), (120, 115, 118), (90, 70, 60)]
    first = ready.paired_difference(rows)
    assert first == ready.paired_difference(rows)
    assert first is not None
    low, high = first["ci95"]
    assert low < first["difference"] < high
    assert (first["ready_better"], first["ours_better"], first["equal"]) == (3, 2, 1)


def test_one_clip_has_no_interval_and_no_clip_has_no_difference():
    assert ready.paired_difference([(100, 99, 95)])["ci95"] is None  # pyright: ignore[reportOptionalSubscript]
    assert ready.paired_difference([(100, 99, 95), (100, 90, 97)])["ci95"] is not None  # pyright: ignore[reportOptionalSubscript]
    assert ready.paired_difference([]) is None
    assert ready.paired_difference([(0, 0, 0)]) is None  # a clip with no frame left to compare


# ---------------------------------------------------------------------------------------------------- agreement


def test_the_sample_is_capped_and_a_function_of_the_clips_alone():
    ids = [f"c{i}" for i in range(20)]
    drawn = ready._sample("xx", ids, 5)
    assert len(drawn) == 5
    assert drawn == ready._sample("xx", list(reversed(ids)), 5)
    assert drawn != ready._sample("yy", ids, 5)
    assert sorted(ready._sample("xx", ids, 0)) == sorted(ids)


def test_the_agreement_part_compares_the_capped_sample(world):
    ids = [f"c{i}" for i in range(12)]
    world.archive("xx", {c: _words_grid(WORDS) for c in ids})
    world.table("xx", {c: (WORDS, []) for c in ids})
    world.hand("h0001", "xx", "c0", WORDS)
    assert world.run(per_language=5)["agreement"]["per_language"]["xx"]["compared"] == 5
    assert ready.run_ready_compare(world.cfg, per_language=0)["agreement"]["per_language"]["xx"]["compared"] == 12


def test_a_language_below_90_percent_or_with_a_late_median_offset_is_flagged(world):
    shifted = [(400, 1000), (1300, 1700)]  # 100 ms late throughout
    world.archive("xx", {"c1": _words_grid(shifted)})
    world.archive("yy", {"c2": _words_grid(WORDS)})
    world.archive("zz", {})
    world.table("xx", {"c1": (WORDS, [])})
    world.table("yy", {"c2": (WORDS, [])})
    world.hand("h0001", "yy", "c2", WORDS)
    agreement = world.run()["agreement"]
    assert agreement["flagged"] == ["xx"]
    assert agreement["per_language"]["xx"]["flags"] == [
        "frame agreement below 90%",
        "median first onset offset beyond 30 ms",
        "median last offset offset beyond 30 ms",
    ]
    assert agreement["no_words_tables"] == ["zz"]
    assert agreement["per_language"]["yy"]["flags"] == []


def test_a_clip_where_one_side_has_no_speech_has_no_offset(world):
    agreement = _one_clip(world, [])["agreement"]["per_language"]["xx"]  # VoxCommunis hears no word, ours has two
    assert agreement["offset_clips"] == 0
    assert agreement["median_first_onset_ms"] is agreement["median_last_offset_ms"] is None


def test_a_figure_exactly_at_a_threshold_is_not_flagged():
    at = {"frame_agreement": 0.9, "median_first_onset_ms": 30, "median_last_offset_ms": -30}
    assert ready._flags(at) == []
    assert ready._flags({"frame_agreement": None, "median_first_onset_ms": None, "median_last_offset_ms": None}) == []
    assert len(ready._flags({**at, "frame_agreement": 0.89, "median_last_offset_ms": -31})) == 2


def test_the_languages_option_limits_the_agreement_part_and_an_unknown_one_is_an_error(world):
    world.archive("xx", {"c1": _words_grid(WORDS)})
    world.archive("yy", {"c2": _words_grid(WORDS)})
    world.table("xx", {"c1": (WORDS, [])})
    world.table("yy", {"c2": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    assert list(world.run(languages=["yy"])["agreement"]["per_language"]) == ["yy"]
    with pytest.raises(ValueError, match="no VoxCommunis archive for nn"):
        ready.run_ready_compare(world.cfg, languages=["yy", "nn"])


def _aligned_with(world, models):
    """The align manifest of the build, with what `align` records of the models it used for `xx`."""
    write_manifest(work_dir(world.cfg) / "words" / "common-voice", {"languages": {"xx": {"models": models}}})


def _models_column(world):
    report = ready.run_ready_compare(world.cfg)
    return report["agreement"]["per_language"]["xx"]["model"], report["accuracy"]["per_language"]["xx"]["model"]


def test_a_language_whose_model_made_the_archive_is_marked_the_same(world):
    _one_clip(world, WORDS)
    _aligned_with(world, {"acoustic": {"name": "xx_xpf_acoustic17", "release": "2.0.0"}})
    assert _models_column(world) == ("same", "same")
    _aligned_with(world, {"acoustic": {"name": "xx_mfa", "release": "3.0.0"}})
    assert _models_column(world) == ("other", "other")


def test_the_model_of_the_manifest_wins_over_the_current_tsv_and_the_tsv_fallback_says_so(world):
    _one_clip(world, WORDS)
    world.monkeypatch.setattr(ready, "load_models", lambda: {"xx": SimpleNamespace(acoustic="xx_xpf_acoustic17")})
    # The table was made with another model before the tsv moved to the archive's model: not the same.
    _aligned_with(world, {"acoustic": {"name": "xx_old", "release": "2.0.0"}})
    assert _models_column(world) == ("other", "other")
    # No model in the manifest: the tsv answers and the row says so.
    _aligned_with(world, None)
    assert _models_column(world) == ("same (tsv)", "same (tsv)")
    world.monkeypatch.setattr(ready, "load_models", lambda: {"xx": SimpleNamespace(acoustic="xx_mfa")})
    assert _models_column(world) == ("other (tsv)", "other (tsv)")


# ---------------------------------------------------------------------------------------------------- the report


def _files():
    return {p for p in data_dir().rglob("*") if p.is_file()}


def test_the_stage_writes_the_json_and_the_markdown_and_nothing_else(world):
    world.archive("xx", {"c1": _words_grid(WORDS)})
    world.table("xx", {"c1": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    world.fetched()
    before = _files()
    report = ready.run_ready_compare(world.cfg)
    assert _files() - before == {
        handcheck_dir(world.cfg) / "ready-report.json",
        handcheck_dir(world.cfg) / "ready-report.md",
    }
    assert json.loads((handcheck_dir(world.cfg) / "ready-report.json").read_text()) == report
    assert before <= _files()  # nothing that was there changed its name
    assert report["voxcommunis"]["revision"] == "rev"
    assert len(report["voxcommunis"]["tree_sha256"]) == 64


def test_the_markdown_has_both_tables_and_the_languages_for_the_owner(world):
    world.archive("xx", {"c1": _words_grid([(400, 1000), (1300, 1700)])})
    world.table("xx", {"c1": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    world.run()
    text = (handcheck_dir(world.cfg) / "ready-report.md").read_text()
    assert text.startswith("# Ready-made TextGrids against our MFA labels (build `ready-test`)")
    assert "## Accuracy against the hand labels" in text
    assert "## Agreement on the languages with words tables" in text
    assert "| xx | other (tsv) | 1 of 1 |" in text
    assert "| Language | Model | Compared | Not in archive | Unreadable |" in text
    assert "only the clips that passed our drop rules" in text
    assert "For the owner: xx." in text
    assert "\u2014" not in text  # the repo never uses the em dash


def test_a_rerun_with_the_same_inputs_writes_the_same_report_and_a_changed_one_keeps_the_old(world):
    first = _one_clip(world, WORDS)
    path = handcheck_dir(world.cfg) / "ready-report.json"
    text = path.read_text()
    assert ready.run_ready_compare(world.cfg) == first
    assert path.read_text() == text
    assert not list(path.parent.glob("ready-report.*.json"))
    world.archive("xx", {"c1": _words_grid([(260, 900), (1200, 1600)])})
    ready.run_ready_compare(world.cfg)
    assert path.read_text() != text
    (backup,) = path.parent.glob("ready-report.*.json")
    assert backup.read_text() == text


def test_an_unfinished_fetch_is_an_error_before_anything_is_read(world):
    world.archive("xx", {"c1": _words_grid(WORDS)})  # the zips are there, the manifest is not
    with pytest.raises(FileNotFoundError, match=r"manifest\.json"):
        ready.run_ready_compare(world.cfg)
    assert not handcheck_dir(world.cfg).exists()


def test_a_negative_sample_size_is_an_error_not_a_silent_cut(world, capsys):
    with pytest.raises(SystemExit):
        ready.main(["--config", "ready-test", "--per-language", "-1"])
    assert "--per-language must be 0 or more" in capsys.readouterr().err
    assert not handcheck_dir(world.cfg).exists()


def test_the_stage_prints_the_table_and_where_it_wrote(world, capsys):
    world.archive("xx", {"c1": _words_grid(WORDS)})
    world.table("xx", {"c1": (WORDS, [])})
    world.hand("h0001", "xx", "c1", WORDS)
    world.fetched()
    ready.main(["--config", "ready-test", "--per-language", "3", "--languages", "xx"])
    out = capsys.readouterr().out
    assert "| xx | other (tsv) |" in out
    assert f"wrote {handcheck_dir(world.cfg) / 'ready-report.json'}" in out
