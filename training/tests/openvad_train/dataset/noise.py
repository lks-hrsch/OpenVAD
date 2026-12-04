# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import csv
import dataclasses
import json
import threading
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from demand_support import make_demand_tree
from noise_support import make_musan_tree, make_wham_tree, record_frames, spare_read, talker
from openvad_train.dataset import noise as noise_module
from openvad_train.dataset.codecs import DecodeError
from openvad_train.dataset.config import DEMAND_CATEGORIES
from openvad_train.dataset.mix import rms
from openvad_train.dataset.noise import (
    DEMAND_SCENE_SPLIT,
    MIN_SEGMENT_N,
    MUSAN_CATEGORIES,
    OPEN_LANGUAGES,
    NoisePool,
    Segment,
    TalkerPool,
    build_babble,
    build_ssn,
    category_of_demand,
    demand_scenes,
    fit_lpc,
    mix_competing,
    musan_noise_categories,
    talker_offset,
    wham_split,
)
from openvad_train.sources.musan.fetch import musan_licences
from rir_support import make_rir_tree


@pytest.fixture
def demand_tree(tmp_path):
    return make_demand_tree(tmp_path / "demand")


SPLITS = ("train", "validation", "test")


def test_demand_scene_categories():
    assert category_of_demand("DKITCHEN") == "domestic"
    assert category_of_demand("SPSQUARE") == "street"
    assert category_of_demand("TBUS") == "transport"
    with pytest.raises(ValueError, match="scene"):
        category_of_demand("XYZ")


def test_the_scene_table_gives_each_category_one_scene_to_each_split():
    assert {split: demand_scenes(split) for split in SPLITS} == {
        "train": ("DWASHING", "NFIELD", "OHALLWAY", "PCAFETER", "SPSQUARE", "TCAR"),
        "validation": ("DKITCHEN", "NPARK", "OOFFICE", "PRESTO", "STRAFFIC", "TBUS"),
        "test": ("DLIVING", "NRIVER", "OMEETING", "PSTATION", "SCAFE", "TMETRO"),
    }
    assert len(DEMAND_SCENE_SPLIT) == 18
    for split in SPLITS:
        assert Counter(category_of_demand(s) for s in demand_scenes(split)) == dict.fromkeys(DEMAND_CATEGORIES, 1)
    with pytest.raises(ValueError, match="split"):
        demand_scenes("dev")


@pytest.mark.parametrize("split", SPLITS)
def test_pool_draws_a_scene_of_the_split_and_any_of_its_channels(demand_tree, split):
    pool = NoisePool(demand_tree)
    for category in DEMAND_CATEGORIES:
        draws = [pool.draw(category, split, np.random.default_rng(i)) for i in range(200)]
        [scene] = [s for s in demand_scenes(split) if category_of_demand(s) == category]
        assert {d.file.parent.name for d in draws} == {scene}
        assert {d.channel for d in draws} == set(range(1, 17))
        assert all(0 <= d.offset_n < 1600 and d.file.name == f"ch{d.channel:02d}.wav" for d in draws)


def test_no_scene_of_the_noise_is_shared_by_two_splits(demand_tree):
    pool = NoisePool(demand_tree)
    scenes = {
        split: {
            pool.draw(category, split, np.random.default_rng(i)).file.parent.name
            for category in DEMAND_CATEGORIES
            for i in range(300)
        }
        for split in SPLITS
    }
    # The 16 channels of a scene are one recording, so a scene in two splits would share its content.
    for a, b in combinations(SPLITS, 2):
        assert scenes[a].isdisjoint(scenes[b])
    assert all(len(scenes[split]) == 6 for split in SPLITS)


def test_a_scene_missing_for_a_split_is_an_error_not_a_smaller_pool(tmp_path):
    root = make_demand_tree(tmp_path / "demand", [s for s in DEMAND_SCENE_SPLIT if s != "SCAFE"])
    pool = NoisePool(root)
    assert pool.draw("street", "train", np.random.default_rng(0)).file.parent.name == "SPSQUARE"
    # The share was fetched without SCAFE and its manifest is complete, so the plain fetch would do nothing: the message
    # must send the operator to the steps in data/README.md, which touch the markers before removing the manifest.
    with pytest.raises(
        ValueError, match=r"SCAFE.*remove the manifest only after touching the markers.*data/README\.md"
    ):
        pool.draw("street", "test", np.random.default_rng(0))


def test_a_scene_that_is_not_in_the_table_is_rejected(tmp_path):
    root = make_demand_tree(tmp_path / "demand", [*DEMAND_SCENE_SPLIT, "DBATHROOM"])
    with pytest.raises(ValueError, match="DBATHROOM"):
        NoisePool(root)


def test_pool_rejects_unknown_or_empty_category(tmp_path):
    pool = NoisePool(musan=make_musan_tree(tmp_path / "musan"))  # none of MUSAN's noise is Office
    with pytest.raises(ValueError, match="no noise in category"):
        pool.draw("office", "train", np.random.default_rng(0))
    with pytest.raises(ValueError, match="category"):
        pool.draw("music", "train", np.random.default_rng(0))
    with pytest.raises(ValueError, match="split"):
        pool.draw("nature", "dev", np.random.default_rng(0))


def test_pool_reads_each_header_once(demand_tree, monkeypatch):
    reads = []
    real_info = sf.info
    monkeypatch.setattr(sf, "info", lambda file: reads.append(file) or real_info(file))
    pool = NoisePool(demand_tree)
    draws = [pool.draw("transport", "test", np.random.default_rng(i)) for i in range(40)]
    assert len(reads) == len(set(reads))
    assert {d.file for d in draws} <= set(reads)
    assert draws[0] == NoisePool(demand_tree).draw("transport", "test", np.random.default_rng(0))  # caching keeps draws


def test_the_musan_table_has_one_row_for_every_noise_file_of_the_licence_table():
    noise_files = {f for f in musan_licences() if f.startswith("noise-")}
    with MUSAN_CATEGORIES.open() as f:
        listed = [row[0] for row in csv.reader(f, delimiter="\t")][1:]
    assert len(listed) == len(set(listed))
    assert set(listed) == noise_files == set(musan_noise_categories())


def test_musan_files_only_join_categories_that_are_drawn_from_files():
    # Babble and SSN are built from reserved speakers, and City is WHAM!, so no MUSAN file can belong to them.
    assert set(musan_noise_categories().values()) <= {*DEMAND_CATEGORIES, "unused"}
    assert any(c != "unused" for c in musan_noise_categories().values())


def test_a_musan_table_row_with_an_unknown_category_is_refused_naming_it(tmp_path, monkeypatch):
    table = tmp_path / "musan_noise_categories.tsv"
    table.write_text("file\tcategory\nnoise-free-sound-0000\tunused\nnoise-free-sound-0001\tbabble\n")
    monkeypatch.setattr(noise_module, "MUSAN_CATEGORIES", table)
    with pytest.raises(ValueError, match="unknown category 'babble'"):
        musan_noise_categories()


def test_wham_split_refuses_an_unknown_split():
    with pytest.raises(ValueError, match="split"):
        wham_split("dev")


@pytest.mark.parametrize(("split", "folder"), [("train", "tr"), ("validation", "cv"), ("test", "tt")])
def test_city_noise_is_a_wham_file_of_the_split_and_one_of_its_channels(tmp_path, split, folder):
    pool = NoisePool(wham=make_wham_tree(tmp_path / "wham"))
    draws = [pool.draw("city", split, np.random.default_rng(i)) for i in range(60)]
    assert {d.file.parent.name for d in draws} == {folder}
    assert {d.channel for d in draws} == {0, 1}
    assert all(d.stereo and 0 <= d.offset_n < 1600 for d in draws)
    assert {d.source_id(tmp_path) for d in draws} >= {f"wham/wham_noise/{folder}/{folder}000.wav#0"}


def test_the_test_split_of_wham_never_reaches_train_or_validation(tmp_path):
    pool = NoisePool(wham=make_wham_tree(tmp_path / "wham"))
    ids = [
        pool.draw("city", s, np.random.default_rng(i)).source_id(tmp_path)
        for i in range(200)
        for s in ("train", "validation")
    ]
    assert not any("/tt/" in i for i in ids)


def test_city_needs_wham():
    with pytest.raises(ValueError, match="WHAM"):
        NoisePool().draw("city", "train", np.random.default_rng(0))


def test_a_musan_category_draws_its_files_in_proportion_to_their_duration(tmp_path):
    # The scene of the split has 1600 samples and the MUSAN files 160: the four domestic MUSAN files hold 640 of 2240.
    pool = NoisePool(make_demand_tree(tmp_path / "demand"), musan=make_musan_tree(tmp_path / "musan"))
    draws = [pool.draw("domestic", "test", np.random.default_rng(i)) for i in range(3000)]
    musan = [d for d in draws if "musan" in d.file.parts]
    assert len(musan) / len(draws) == pytest.approx(640 / 2240, abs=0.03)
    assert {d.channel for d in musan} == {0}
    assert all(0 <= d.offset_n < 160 and not d.stereo for d in musan)
    ids = {musan_noise_categories()[d.file.stem] for d in musan}
    assert ids == {"domestic"}
    assert {d.file.parent.name for d in draws if "musan" not in d.file.parts} == {"DLIVING"}
    assert {d.channel for d in draws if "musan" not in d.file.parts} == set(range(1, 17))


def test_musan_is_shared_by_every_split(tmp_path):
    pool = NoisePool(musan=make_musan_tree(tmp_path / "musan"))
    for split in ("train", "validation", "test"):
        assert {pool.draw("nature", split, np.random.default_rng(i)).file for i in range(200)} == {
            pool.draw("nature", "train", np.random.default_rng(i)).file for i in range(200)
        }


def test_a_musan_file_that_is_missing_is_an_error_at_construction(tmp_path):
    root = make_musan_tree(tmp_path / "musan")
    next(root.glob("musan/noise/sound-bible/*.wav")).unlink()
    with pytest.raises(FileNotFoundError, match="MUSAN is incomplete"):
        NoisePool(musan=root)


def test_a_draw_is_a_function_of_the_rng_and_not_of_the_listing_order(tmp_path, monkeypatch):
    def draws(name):
        trees = {"demand": make_demand_tree, "wham": make_wham_tree, "musan": make_musan_tree}
        pool = NoisePool(**{k: make(tmp_path / name / k) for k, make in trees.items()})
        got = [pool.draw(c, "train", np.random.default_rng(i)) for c in ("domestic", "city") for i in range(30)]
        # The scene directory is part of the comparison: every DEMAND scene has a ch01.wav.
        return [(d.file.relative_to(tmp_path / name), d.channel, d.offset_n) for d in got]

    a = draws("a")
    with monkeypatch.context() as m:  # the order of a directory listing is the file system's, so reverse it
        for listing in ("iterdir", "glob"):
            original = getattr(Path, listing)
            m.setattr(Path, listing, lambda self, *args, f=original: iter(sorted(f(self, *args), reverse=True)))
        assert draws("b") == a


def reserved_pool(
    languages: dict[str, int],
    split: str = "train",
    min_speakers: int = 3,
    speakers: dict[str, int] | None = None,
    source: str = "mls",
) -> TalkerPool:
    """Reserved clips of `languages` (one speaker each); `speakers` is the language count of the source's index,
    by default the number of reserved clips times 20, as with 5% reserved.
    """
    clips = [talker(f"{lang}{i}", lang, split, source=source) for lang, n in languages.items() for i in range(n)]
    counts = {(source, lang): (speakers or {}).get(lang, 20 * n) for lang, n in languages.items()}
    return TalkerPool(clips, counts, min_speakers)


def test_babble_talkers_are_reserved_of_the_same_language_and_split_with_different_speakers():
    pool = reserved_pool({"de": 10, "fr": 10})
    pool_test = reserved_pool({"de": 10}, "test")
    for i in range(50):
        picked = pool.draw("mls", "de", "train", 6, np.random.default_rng(i))
        assert {c.language for c in picked} == {"de"}
        assert len({c.speaker for c in picked}) == 6
        assert {c.split for c in pool_test.draw("mls", "de", "test", 6, np.random.default_rng(i))} == {"test"}


def test_a_split_never_hears_the_reserved_speakers_of_another():
    train, test = [talker(f"a{i}", "de", "train") for i in range(8)], [talker(f"b{i}", "de", "test") for i in range(8)]
    pool = TalkerPool(train + test, {("mls", "de"): 100}, 3)
    assert pool.has("mls", "train")
    assert not pool.has("mls", "validation")
    with pytest.raises(ValueError, match="validation"):
        pool.draw("mls", "de", "validation", 6, np.random.default_rng(0))
    for split, own in (("train", train), ("test", test)):
        assert all(c in own for i in range(30) for c in pool.draw("mls", "de", split, 6, np.random.default_rng(i)))


def test_a_draw_takes_the_reserved_clips_of_the_rows_own_source_only():
    clips = [talker(f"m{i}", "de", source="mls") for i in range(20)] + [
        talker(f"c{i}", "de", source="common-voice") for i in range(20)
    ]
    pool = TalkerPool(clips, {("mls", "de"): 100, ("common-voice", "de"): 100}, 3)
    for source in ("mls", "common-voice"):
        assert {c.source for i in range(40) for c in pool.draw(source, "de", "train", 6, np.random.default_rng(i))} == {
            source
        }


def test_adding_clips_of_another_source_changes_no_draw_of_this_one():
    mls = [talker(f"m{i}", "de", source="mls") for i in range(60)]
    cv = [talker(f"c{i}", "de", source="common-voice") for i in range(60)]
    counts = {("mls", "de"): 100, ("common-voice", "de"): 100}
    alone, together = TalkerPool(mls, counts, 3), TalkerPool(mls + cv, counts, 3)
    for i in range(100):
        rng_a, rng_b = np.random.default_rng(i), np.random.default_rng(i)
        assert alone.draw("mls", "de", "train", 6, rng_a) == together.draw("mls", "de", "train", 6, rng_b)


def test_a_language_with_few_speakers_in_its_source_borrows_even_if_many_of_them_are_reserved():
    # 10 reserved kk clips, but the index counts only 2 kk speakers: under the 3 of this pool.
    pool = reserved_pool({"kk": 10, "de": 10, "fr": 10}, speakers={"kk": 2})
    languages = Counter(
        c.language for i in range(100) for c in pool.draw("mls", "kk", "train", 6, np.random.default_rng(i))
    )
    assert languages["de"] > 0
    assert languages["fr"] > 0
    assert languages["kk"] > 0


def test_a_big_language_stays_in_its_language_however_few_of_its_speakers_are_reserved_in_the_split():
    pool = reserved_pool({"de": 10, "fr": 10}, speakers={"de": 500})
    for i in range(50):
        assert {c.language for c in pool.draw("mls", "de", "train", 6, np.random.default_rng(i))} == {"de"}


def test_when_the_same_language_has_too_few_reserved_speakers_the_rest_come_from_every_language():
    pool = reserved_pool({"de": 2, "fr": 10}, speakers={"de": 500})
    for i in range(50):
        picked = pool.draw("mls", "de", "train", 6, np.random.default_rng(i))
        assert len({c.speaker for c in picked}) == 6
        assert {c.clip_id for c in picked} >= {"de0", "de1"}
        assert sum(c.language == "fr" for c in picked) == 4


def test_japanese_and_mandarin_take_their_own_language_half_the_time():
    assert {"ja", "zh", "zh-TW"} == OPEN_LANGUAGES
    pool = reserved_pool({"ja": 20, "de": 200}, speakers={"ja": 500})
    same = [
        all(c.language == "ja" for c in pool.draw("mls", "ja", "train", 6, np.random.default_rng(i)))
        for i in range(1000)
    ]
    assert sum(same) / len(same) == pytest.approx(0.5, abs=0.05)


def test_a_talker_pool_refuses_a_clip_that_is_not_a_reserved_whole_file():
    with pytest.raises(ValueError, match="reserved whole-file"):
        TalkerPool([dataclasses.replace(talker("a"), reserved=False)], {}, 3)
    with pytest.raises(ValueError, match="reserved whole-file"):
        TalkerPool([dataclasses.replace(talker("a"), offset_s=1.0)], {}, 3)


def test_a_pool_with_fewer_clips_than_talkers_repeats_a_clip_rather_than_failing():
    picked = reserved_pool({"de": 2}, min_speakers=1).draw("mls", "de", "train", 6, np.random.default_rng(0))
    assert len(picked) == 6


def test_a_pool_with_fewer_speakers_than_talkers_uses_new_clips_before_it_repeats_one():
    clips = [talker(f"x{i}", speaker=f"s{i % 3}") for i in range(30)]
    pool = TalkerPool(clips, {("mls", "de"): 100}, 1)
    for seed in range(1000):
        picked = pool.draw("mls", "de", "train", 6, np.random.default_rng(seed))
        assert len({c.clip_id for c in picked}) == 6


def test_a_draw_beside_taken_talkers_gives_other_ones_and_never_repeats_a_clip():
    pool = reserved_pool({"de": 10}, min_speakers=1)
    for seed in range(100):
        taken = pool.draw("mls", "de", "train", 6, np.random.default_rng(seed))
        more = pool.draw("mls", "de", "train", 3, np.random.default_rng(seed + 1000), taken=taken)
        assert len({c.speaker for c in taken + more}) == 9
    four = reserved_pool({"de": 4}, min_speakers=1)
    taken = four.draw("mls", "de", "train", 3, np.random.default_rng(0))
    [left] = four.draw("mls", "de", "train", 3, np.random.default_rng(1), taken=taken)
    assert left not in taken
    assert four.draw("mls", "de", "train", 3, np.random.default_rng(2), taken=[*taken, left]) == []


def test_a_talker_offset_stays_inside_the_clip_or_is_zero():
    clip = talker("a")  # 4 s
    assert all(0 <= talker_offset(clip, 16000, np.random.default_rng(i)) <= 3 * 16000 for i in range(50))
    assert talker_offset(clip, 5 * 16000, np.random.default_rng(0)) == 0
    assert {talker_offset(clip, 4 * 16000 - 2, np.random.default_rng(i)) for i in range(50)} == {0, 1, 2}  # both ends


def tone_file(root, name, freq, amplitude, seconds=1.0):
    path = root / f"{name}.wav"
    t = np.arange(round(seconds * 16000)) / 16000
    sf.write(path, (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32), 16000, subtype="FLOAT")
    return f"{name}.wav"


def test_babble_sums_the_talkers_at_equal_energy(tmp_path):
    names = [tone_file(tmp_path, f"t{i}", 300 + 400 * i, a) for i, a in enumerate([0.01, 0.5, 0.1])]
    babble, used = build_babble(names, [0, 0, 0], 16000, tmp_path)
    assert used == [0, 0, 0]
    spectrum = np.abs(np.fft.rfft(babble))
    peaks = [spectrum[300 + 400 * i] for i in range(3)]
    assert max(peaks) / min(peaks) == pytest.approx(1.0, rel=0.01)
    assert np.sqrt(np.mean(babble**2)) == pytest.approx(1.0, rel=0.01)


def test_babble_wraps_a_short_talker_and_reads_from_the_offset(tmp_path):
    names = [tone_file(tmp_path, "short", 500, 0.2, seconds=0.25), tone_file(tmp_path, "long", 900, 0.2, seconds=2.0)]
    babble, _ = build_babble(names, [0, 8000], 32000, tmp_path)
    assert len(babble) == 32000
    assert babble.dtype == np.float32
    spectrum = np.abs(np.fft.rfft(babble)) / 16000
    assert spectrum[1000] > 0.2
    assert spectrum[1800] > 0.2


def test_babble_refuses_a_silent_talker_and_mismatched_offsets(tmp_path):
    sf.write(tmp_path / "zero.wav", np.zeros(16000, np.float32), 16000, subtype="FLOAT")
    with pytest.raises(DecodeError, match="silence"):
        build_babble(["zero.wav", tone_file(tmp_path, "t", 400, 0.1)], [0, 0], 8000, tmp_path)
    with pytest.raises(ValueError, match="offset"):
        build_babble(["zero.wav"], [], 8000, tmp_path)


def test_babble_takes_the_spare_of_a_silent_talker_and_says_which(tmp_path):
    sf.write(tmp_path / "zero.wav", np.zeros(16000, np.float32), 16000, subtype="FLOAT")
    a, b, c = (tone_file(tmp_path, name, freq, 0.2) for name, freq in [("a", 300), ("b", 700), ("c", 1100)])
    spares = [[spare_read(c)], [spare_read("zero.wav"), spare_read(b)]]
    babble, used = build_babble([a, "zero.wav"], [0, 0], 8000, tmp_path, spares)
    assert used == [0, 2]
    assert np.array_equal(babble, build_babble([a, b], [0, 0], 8000, tmp_path)[0])
    with pytest.raises(ValueError, match=r"shorter|longer"):
        build_babble([a, b], [0, 0], 8000, tmp_path, spares[:1])


def speech_like(seconds: float = 10.0) -> np.ndarray:
    """White noise through three resonances: a stationary signal with a speech-like envelope."""
    x = np.random.default_rng(0).standard_normal(round(seconds * 16000))
    for freq, radius in ((500, 0.95), (1500, 0.9), (2500, 0.85)):
        theta = 2 * np.pi * freq / 16000
        x = signal.lfilter([1.0], [1.0, -2 * radius * np.cos(theta), radius**2], x)
    return x / np.abs(x).max()


def spectral_distance(a: np.ndarray, b: np.ndarray) -> float:
    """RMS difference in dB of the two long-term spectra below 4 kHz, after matching their means."""
    (_, pa), (_, pb) = (signal.welch(x, 16000, nperseg=512) for x in (a, b))
    la, lb = (10 * np.log10(p[1:129]) for p in (pa, pb))
    return float(np.sqrt(np.mean((la - la.mean() - (lb - lb.mean())) ** 2)))


def test_ssn_follows_the_speaker_envelope():
    speech = speech_like()
    lpc = fit_lpc(speech, order=12)
    assert len(lpc) == 13
    assert lpc[0] == 1.0
    ssn = build_ssn(lpc, 160000, np.random.default_rng(1))
    assert spectral_distance(ssn, speech) < 3.0
    assert spectral_distance(np.random.default_rng(2).standard_normal(160000), speech) > 10.0


def test_ssn_is_stable_has_unit_rms_and_follows_the_rng():
    lpc = fit_lpc(speech_like(), order=12)
    assert np.all(np.abs(np.roots(lpc)) < 1)
    a, b = build_ssn(lpc, 8000, np.random.default_rng(3)), build_ssn(lpc, 8000, np.random.default_rng(3))
    assert np.array_equal(a, b)
    assert np.sqrt(np.mean(a**2)) == pytest.approx(1.0, rel=1e-3)
    assert not np.array_equal(a, build_ssn(lpc, 8000, np.random.default_rng(4)))


def test_an_all_pole_fit_to_silence_is_a_decode_error():
    with pytest.raises(DecodeError, match="silence"):
        fit_lpc(np.zeros(1000))


def competing_setup(tmp_path):
    """A 4 s foreground tone active from 1 to 3 s, a noise talker file and a RIR tree, all under `tmp_path`."""
    t = np.arange(64000) / 16000
    speech = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    active = np.zeros(64000, bool)
    active[16000:48000] = True
    speech[~active] = 0
    sf.write(tmp_path / "talker.wav", (0.2 * np.random.default_rng(5).standard_normal(64000)).astype(np.float32), 16000)
    make_rir_tree(tmp_path / "rirs")
    return speech, active


def segment(start_n, end_n, offset_n=0, lowpass_hz=3000.0, rir: str | None = "rirs/openslr28/room01_0.wav"):
    return Segment("t", start_n, end_n, rir, lowpass_hz, "talker.wav", offset_n)


def measured_tir(mixed, speech, active, segments):
    track = mixed - speech
    covered = np.zeros(len(speech), bool)
    for s in segments:
        covered[s.start_n : s.end_n] = True
    assert not track[~covered].any()
    return 20 * np.log10(rms(speech[active]) / rms(track[covered]))


@pytest.mark.parametrize("tir_db", [0.0, 7.5, 15.0])
def test_measured_tir_matches_the_drawn_one(tmp_path, tir_db):
    speech, active = competing_setup(tmp_path)
    segments = [segment(8000, 24000), segment(40000, 52000, offset_n=3000, lowpass_hz=1200.0)]
    mixed, used = mix_competing(speech, active, segments, tir_db, tmp_path)
    assert used == [0, 0]
    assert measured_tir(mixed, speech, active, segments) == pytest.approx(tir_db, abs=0.5)


def high_band_share(x):
    """The share of the energy of the first 2 s that lies above 4.5 kHz."""
    spectrum = np.abs(np.fft.rfft(x[:32000])) ** 2
    return spectrum[np.fft.rfftfreq(32000, 1 / 16000) > 4500].sum() / spectrum.sum()


def test_the_talker_is_low_passed_and_reverberant_and_follows_its_segment(tmp_path):
    speech, active = competing_setup(tmp_path)
    low = mix_competing(speech, active, [segment(0, 32000, lowpass_hz=1000.0)], 5.0, tmp_path)[0] - speech
    high = mix_competing(speech, active, [segment(0, 32000, lowpass_hz=4000.0)], 5.0, tmp_path)[0] - speech
    assert high_band_share(low) < 1e-4
    assert high_band_share(low) < high_band_share(high) / 20
    assert not low[32000:].any()
    dry = sf.read(tmp_path / "talker.wav", dtype="float32")[0][:32000]
    assert not np.allclose(low[:32000] / rms(low[:32000]), dry / rms(dry), atol=0.1)  # the RIR changed it


def test_a_different_offset_is_a_different_part_of_the_talker(tmp_path):
    speech, active = competing_setup(tmp_path)
    a, _ = mix_competing(speech, active, [segment(0, 8000, offset_n=0)], 5.0, tmp_path)
    b, _ = mix_competing(speech, active, [segment(0, 8000, offset_n=20000)], 5.0, tmp_path)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, mix_competing(speech, active, [segment(0, 8000, offset_n=0)], 5.0, tmp_path)[0])


def test_a_competing_mix_takes_the_spare_of_a_silent_segment_and_says_which(tmp_path):
    speech, active = competing_setup(tmp_path)
    sf.write(tmp_path / "zero.wav", np.zeros(64000, np.float32), 16000, subtype="FLOAT")
    silent = segment(40000, 48000)._replace(source_path="zero.wav")
    spares = [[spare_read("talker.wav", 100)], [spare_read("zero.wav"), spare_read("talker.wav", 20000)]]
    mixed, used = mix_competing(speech, active, [segment(0, 8000), silent], 5.0, tmp_path, spares=spares)
    assert used == [0, 2]
    as_primary = [segment(0, 8000), segment(40000, 48000, offset_n=20000)]
    assert np.array_equal(mixed, mix_competing(speech, active, as_primary, 5.0, tmp_path)[0])


@pytest.mark.parametrize(
    ("segments", "message"),
    [
        ([], "at least one segment"),
        ([segment(100, 100)], "empty"),
        ([segment(60000, 70000)], "leaves"),
        ([segment(0, 9000), segment(8000, 12000)], "overlaps"),
        ([segment(0, 9000, rir=None)], "rir_id"),
        ([segment(1000, 1000 + MIN_SEGMENT_N - 1)], "under the 640"),
        ([segment(1000, 1015)], "under the 640"),
    ],
)
def test_a_malformed_segment_list_is_refused(tmp_path, segments, message):
    speech, active = competing_setup(tmp_path)
    with pytest.raises(ValueError, match=message):
        mix_competing(speech, active, segments, 5.0, tmp_path)


def test_a_silent_foreground_has_no_tir_to_measure(tmp_path):
    speech, active = competing_setup(tmp_path)
    with pytest.raises(ValueError, match="no speech"):
        mix_competing(np.zeros_like(speech), active, [segment(0, 8000)], 5.0, tmp_path)


def test_a_baseline_lowers_the_competing_talker_when_part_of_the_clip_is_its_own_noise(tmp_path):
    speech, active = competing_setup(tmp_path)
    segments = [segment(8000, 24000)]
    plain, _ = mix_competing(speech, active, segments, 10.0, tmp_path)
    based, _ = mix_competing(speech, active, segments, 10.0, tmp_path, baseline_snr_db=0.0)
    assert measured_tir(plain, speech, active, segments) == pytest.approx(10.0, abs=0.5)
    assert measured_tir(based, speech, active, segments) == pytest.approx(10.0 + 3.01, abs=0.5)


def test_a_segment_fades_in_and_out_over_10_ms_and_the_tir_is_measured_on_the_faded_track(tmp_path):
    speech, active = competing_setup(tmp_path)
    segments = [segment(8000, 24000)]
    mixed, _ = mix_competing(speech, active, segments, 10.0, tmp_path)
    track = (mixed - speech)[8000:24000]
    body = rms(track[2000:-2000])
    assert track[0] == 0
    assert track[-1] == 0
    assert rms(track[:40]) < 0.3 * body
    assert rms(track[-40:]) < 0.3 * body
    assert rms(track[160:480]) > 0.5 * body  # the ramp is over after 10 ms
    assert measured_tir(mixed, speech, active, segments) == pytest.approx(10.0, abs=0.5)


def test_the_shortest_segment_the_mix_takes_filters_and_keeps_its_tir(tmp_path):
    speech, active = competing_setup(tmp_path)
    segments = [segment(1000, 1000 + MIN_SEGMENT_N)]
    mixed, _ = mix_competing(speech, active, segments, 6.0, tmp_path)
    assert measured_tir(mixed, speech, active, segments) == pytest.approx(6.0, abs=0.5)


def test_the_frame_counts_of_a_wham_split_are_read_once_and_in_parallel(tmp_path, monkeypatch):
    pool = NoisePool(wham=make_wham_tree(tmp_path / "wham", per_split=12))
    reads, threads = [], set()
    real_info, overlapped, first = sf.info, threading.Event(), threading.Lock()

    def counting(file):
        reads.append(file)
        threads.add(threading.get_ident())
        if len(threads) > 1:
            overlapped.set()
        if first.acquire(blocking=False):  # a cold read is slow: hold the first until a second thread reads too
            assert overlapped.wait(timeout=30), "the headers of the split are not read in parallel"
        return real_info(file)

    monkeypatch.setattr(sf, "info", counting)
    draws = [pool.draw("city", "train", np.random.default_rng(i)) for i in range(200)]
    assert len(reads) == len(set(reads)) == 12  # every header of the split, once, and no more per draw
    assert len(threads) > 1
    assert all(0 <= d.offset_n < 1600 for d in draws)
    assert {d.file.parent.name for d in draws} == {"tr"}  # the other splits are not read
    pool.draw("city", "test", np.random.default_rng(0))
    assert len(reads) == 24


def _no_header_reads(monkeypatch):
    def refuse(file):
        raise AssertionError(f"read the header of {file}")

    monkeypatch.setattr(sf, "info", refuse)


def _draws(pool):
    return [
        pool.draw(category, split, np.random.default_rng(i))
        for category in ("domestic", "transport", "city")
        for split in ("train", "validation", "test")
        for i in range(30)
    ]


def test_recorded_frame_counts_replace_every_header_read_and_change_no_draw(tmp_path, monkeypatch):
    demand = make_demand_tree(tmp_path / "demand")
    wham = make_wham_tree(tmp_path / "wham", per_split=12)
    musan = make_musan_tree(tmp_path / "musan")
    plain = _draws(NoisePool(demand, wham, musan))
    for root, name in ((demand, "demand"), (wham, "wham"), (musan, "musan")):
        record_frames(root, name)
    _no_header_reads(monkeypatch)
    assert _draws(NoisePool(demand, wham, musan)) == plain


def test_without_recorded_counts_the_headers_are_read(tmp_path, monkeypatch):
    wham = make_wham_tree(tmp_path / "wham", per_split=4)
    reads = []
    real_info = sf.info
    monkeypatch.setattr(sf, "info", lambda file: reads.append(file) or real_info(file))
    NoisePool(wham=wham).draw("city", "train", np.random.default_rng(0))
    assert len(reads) == 4


def test_a_dataset_with_recorded_counts_leaves_the_header_reads_of_another(tmp_path):
    demand = make_demand_tree(tmp_path / "demand", ["DKITCHEN"])
    wham = make_wham_tree(tmp_path / "wham")
    record_frames(wham, "wham")
    assert NoisePool(demand, wham).draw("domestic", "validation", np.random.default_rng(0)).offset_n < 1600


def test_a_wham_record_without_a_file_of_the_split_is_rejected(tmp_path):
    wham = make_wham_tree(tmp_path / "wham")
    record_frames(wham, "wham", drop=("tr002.wav",))
    pool = NoisePool(wham=wham)
    with pytest.raises(ValueError, match="frame counts"):
        pool.draw("city", "train", np.random.default_rng(0))
    assert pool.draw("city", "validation", np.random.default_rng(0)).file.parent.name == "cv"  # that split is whole


def test_a_wham_record_of_a_file_that_is_not_there_is_rejected(tmp_path):
    wham = make_wham_tree(tmp_path / "wham")
    record_frames(wham, "wham", add={"wham_noise/tt/ghost.wav": 1600})
    with pytest.raises(ValueError, match="frame counts"):
        NoisePool(wham=wham).draw("city", "test", np.random.default_rng(0))


def test_a_demand_record_without_a_channel_file_is_rejected_when_that_file_is_drawn(tmp_path):
    demand = make_demand_tree(tmp_path / "demand")
    record_frames(demand, "demand", drop=("DLIVING/ch15.wav",))
    pool = NoisePool(demand)
    train = [pool.draw("domestic", "train", np.random.default_rng(i)) for i in range(50)]  # its channels are all there
    assert {d.channel for d in train} == set(range(1, 17))
    with pytest.raises(ValueError, match="frame counts"):
        [pool.draw("domestic", "test", np.random.default_rng(i)) for i in range(50)]


def test_a_musan_record_without_a_noise_file_is_rejected(tmp_path):
    musan = make_musan_tree(tmp_path / "musan")
    file_id, category = next((f, c) for f, c in musan_noise_categories().items() if c != "unused")
    record_frames(musan, "musan", drop=(f"{file_id}.wav",))
    with pytest.raises(ValueError, match="frame counts"):
        NoisePool(musan=musan).draw(category, "train", np.random.default_rng(0))


@pytest.mark.parametrize("frames", [[1600], {"a.wav": 1.5}, {"a.wav": "1600"}, {"a.wav": True}, 1600])
def test_a_record_that_is_not_a_count_per_file_is_rejected(tmp_path, frames):
    demand = make_demand_tree(tmp_path / "demand", ["DKITCHEN"])
    (demand / "manifest.json").write_text(json.dumps({"frames": frames}))
    with pytest.raises(ValueError, match="frame counts"):
        NoisePool(demand)


def test_a_wham_split_folder_without_a_file_is_refused_by_name(tmp_path):
    pool = NoisePool(wham=make_wham_tree(tmp_path / "wham", per_split=0))
    with pytest.raises(ValueError, match=r"no WHAM! file in .*wham_noise/tr"):
        pool.draw("city", "train", np.random.default_rng(0))


@pytest.mark.parametrize("mask", ["integer", "short"])
def test_a_competing_mix_refuses_an_active_mask_that_is_not_a_boolean_one_of_the_speech_shape(tmp_path, mask):
    speech, active = competing_setup(tmp_path)
    bad = active.astype(np.int8) if mask == "integer" else active[:-1]
    with pytest.raises(ValueError, match="active must be a boolean mask the shape of speech"):
        mix_competing(speech, bad, [segment(0, 8000)], 5.0, tmp_path)
