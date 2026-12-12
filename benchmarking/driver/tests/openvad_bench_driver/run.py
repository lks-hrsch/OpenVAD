# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import json
import os
import re

import numpy as np
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from driver_support import (
    BoomError,
    LagDetector,
    ScriptedDetector,
    WindowDetector,
    default_meta,
    install_adapter,
    make_dataset,
)
from openvad_bench_driver import run
from openvad_bench_driver.digest import file_sha256
from openvad_bench_driver.protocol import PairError
from openvad_bench_driver.run import load_audio_checked, load_manifest, manifest_rate, predict, run_chunk_sha256
from openvad_bench_driver.stream import chunk_bounds, chunk_digest


# (file_id, n_samples, n_frames, level): n_frames is 10 = round(1600 / 160), then +1 and -1 of round(1595 / 160) = 10,
# a file shorter than the 512-sample window, and a longer one. The level is the constant value of the audio.
SPECS = [
    ("f0", 1600, 10, 0.4),
    ("f1", 1595, 11, 0.3),
    ("f2", 1595, 9, 0.2),
    ("f3", 100, 1, 0.1),
    ("f4", 3200, 20, 0.0),
]
# At 8 kHz a 10 ms frame is 80 samples: 400 samples are 5 frames, 320 samples 4.
SPECS_8K = [("g0", 400, 5, 0.4), ("g1", 320, 4, 0.2)]
VOLATILE = {"peak_rss_mb", "load_average", "threads"}


def run_predict(monkeypatch, tmp_path, detector, *, chunk: int | None = 160, part_size=2, out="run", dataset=None):
    data = dataset or make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", detector)
    out_dir = tmp_path / out
    predict("fake_adapter", "fake", data.manifest, data.cache, out_dir, chunk, tmp_path / "weights", part_size)
    return data, out_dir


def tables(out_dir):
    return pq.read_table(out_dir / "predictions"), pq.read_table(out_dir / "events")


def meta_of(out_dir):
    return json.loads((out_dir / "meta.json").read_text())


def stable(meta):
    return {k: v for k, v in meta.items() if k not in VOLATILE}


def names(out_dir, sub):
    return sorted(p.name for p in (out_dir / sub).iterdir())


def test_predict_writes_parts_and_meta_last(monkeypatch, tmp_path):
    replaced = []
    real_replace = os.replace
    monkeypatch.setattr(
        run.os, "replace", lambda src, dst: (replaced.append(os.fspath(dst)), real_replace(src, dst))[1]
    )
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512, flush_tail=True))
    parts = [f"part-000{k}.parquet" for k in range(3)]
    assert names(out, "predictions") == parts
    assert names(out, "events") == parts
    assert [p.removeprefix(str(out) + "/") for p in replaced] == [
        f"{sub}/part-000{k}.parquet" for k in range(3) for sub in ("events", "predictions")
    ] + ["meta.json"]
    assert meta_of(out)["n_files"] == 5


def test_every_file_has_exactly_n_frames_rows(monkeypatch, tmp_path):
    """Review Focus: n_frames is the manifest's, one more or less than round(n_samples / 160); files can be short."""
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512, flush_tail=True))
    predictions, _ = tables(out)
    assert predictions.schema.names == ["file_id", "frame", "speech_prob"]
    assert [str(f.type) for f in predictions.schema] == ["string", "int32", "float"]
    ids = predictions["file_id"].to_pylist()
    frames = predictions["frame"].to_pylist()
    for file_id, _, n_frames, _ in SPECS:
        assert [f for i, f in zip(ids, frames, strict=True) if i == file_id] == list(range(n_frames))


def test_short_file_gets_its_flush_pair_and_other_frames_hold(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512, flush_tail=True))
    predictions, events = tables(out)
    rows = {(i, f): p for i, f, p in zip(*(predictions[c].to_pylist() for c in predictions.schema.names), strict=True)}
    assert rows[("f3", 0)] == pytest.approx(0.1)  # emitted at flush with end_sample 100
    # f0, level 0.4: pairs emitted at 640, 1120, 1600; frames end at 160, ..., 1600
    assert [round(rows[("f0", f)], 6) for f in range(10)] == [0, 0, 0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]
    short = [e for e in events.to_pylist() if e["file_id"] == "f3"]
    assert [(e["emit_sample"], e["end_sample"]) for e in short] == [(100, 100)]


def test_short_file_without_a_flush_pair_holds_zero(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512, flush_tail=False))
    predictions, events = tables(out)
    f3 = [
        p
        for i, p in zip(predictions["file_id"].to_pylist(), predictions["speech_prob"].to_pylist(), strict=True)
        if i == "f3"
    ]
    assert f3 == [0.0]
    assert "f3" not in events["file_id"].to_pylist()


def test_events_columns(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512))
    _, events = tables(out)
    assert events.schema.names == ["file_id", "emit_sample", "end_sample", "prob"]
    assert [str(f.type) for f in events.schema] == ["string", "int64", "int64", "float"]


def test_predict_resumes_at_first_missing_part(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512, flush_tail=True))
    before = tables(out)
    for sub in ("predictions", "events"):
        (out / sub / "part-0001.parquet").unlink()
    (out / "meta.json").unlink()
    again = WindowDetector(512, flush_tail=True)
    run_predict(monkeypatch, tmp_path, again)
    assert len(again.resets) == 2  # f2 and f3, the two files of part 1
    assert [t.equals(u) for t, u in zip(before, tables(out), strict=True)] == [True, True]


def test_a_part_with_only_one_of_its_two_files_is_run_again(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512))
    (out / "predictions" / "part-0002.parquet").unlink()
    (out / "meta.json").unlink()
    again = WindowDetector(512)
    run_predict(monkeypatch, tmp_path, again)
    assert len(again.resets) == 1  # f4 alone is part 2
    assert (out / "predictions" / "part-0002.parquet").exists()


def test_tmp_part_is_ignored_and_rewritten(monkeypatch, tmp_path):
    """Review Focus: a job killed during a part write leaves `.tmp` files; they never count as done."""
    out = tmp_path / "run"
    for sub in ("predictions", "events"):
        (out / sub).mkdir(parents=True)
        (out / sub / "part-0000.parquet.tmp").write_bytes(b"half a parquet file")
    (out / "meta.json.tmp").write_text("{")
    detector = WindowDetector(512)
    run_predict(monkeypatch, tmp_path, detector)
    assert len(detector.resets) == 5  # part 0 was not skipped
    assert not list(out.rglob("*.tmp"))
    assert pq.read_table(out / "predictions" / "part-0000.parquet").num_rows == 10 + 11


def test_finished_run_is_not_rerun(monkeypatch, tmp_path):
    data, out = run_predict(monkeypatch, tmp_path, WindowDetector(512))
    again = WindowDetector(512)
    module = install_adapter(monkeypatch, "fake_adapter", again)
    made = []
    module.make_detector = lambda weights_dir, **variant: made.append(1) or again
    predict("fake_adapter", "fake", data.manifest, data.cache, out, 160, tmp_path / "weights", 2)
    assert again.resets == []
    assert made == []


def test_file_order_does_not_change_outputs(monkeypatch, tmp_path):
    first = make_dataset(tmp_path / "a", SPECS)
    second = make_dataset(tmp_path / "b", SPECS)
    rows = pq.read_table(second.manifest)
    pq.write_table(rows.take(list(reversed(range(rows.num_rows)))), second.manifest)  # the manifest in reverse order
    _, out_a = run_predict(monkeypatch, tmp_path, WindowDetector(512, flush_tail=True), dataset=first, out="a/run")
    _, out_b = run_predict(monkeypatch, tmp_path, WindowDetector(512, flush_tail=True), dataset=second, out="b/run")
    assert [t.equals(u) for t, u in zip(tables(out_a), tables(out_b), strict=True)] == [True, True]
    meta_a, meta_b = meta_of(out_a), meta_of(out_b)
    assert meta_a["manifest_sha256"] != meta_b["manifest_sha256"]  # different file bytes
    assert meta_a["chunk_sha256"] == meta_b["chunk_sha256"]  # the same chunks


def test_reset_is_called_once_per_file_at_16_khz(monkeypatch, tmp_path):
    detector = WindowDetector(512)
    run_predict(monkeypatch, tmp_path, detector)
    assert detector.resets == [16_000] * 5


def test_manifest_rate_reads_the_key_value_metadata(tmp_path):
    table = pq.read_table(make_dataset(tmp_path, SPECS).manifest)
    pq.write_table(table.replace_schema_metadata({"sample_rate": "8000"}), tmp_path / "tagged.parquet")
    pq.write_table(table, tmp_path / "plain.parquet")
    assert manifest_rate(tmp_path / "tagged.parquet") == 8_000
    assert manifest_rate(tmp_path / "plain.parquet") == 16_000


@pytest.mark.parametrize("value", ["abc", "16000.5"])
def test_manifest_rate_names_the_path_and_a_value_that_is_not_an_integer(tmp_path, value):
    table = pq.read_table(make_dataset(tmp_path, SPECS).manifest)
    pq.write_table(table.replace_schema_metadata({"sample_rate": value}), tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match=rf"bad\.parquet.*{value}"):
        manifest_rate(tmp_path / "bad.parquet")


def test_missing_rate_key_means_16_khz(monkeypatch, tmp_path):
    detector = WindowDetector(512)
    _, out = run_predict(monkeypatch, tmp_path, detector)
    assert detector.resets == [16_000] * 5
    assert meta_of(out)["sample_rate"] == 16_000


def test_run_passes_the_manifest_rate_to_reset(monkeypatch, tmp_path):
    detector = WindowDetector(256)
    run_predict(monkeypatch, tmp_path, detector, dataset=make_dataset(tmp_path, SPECS_8K, sample_rate=8_000))
    assert detector.resets == [8_000] * 2


def test_meta_records_the_sample_rate(monkeypatch, tmp_path):
    dataset = make_dataset(tmp_path, SPECS_8K, sample_rate=8_000)
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(256), dataset=dataset)
    assert meta_of(out)["sample_rate"] == 8_000


def test_buffering_delay_ms_uses_the_manifest_rate(monkeypatch, tmp_path):
    """The pair ending at 256 is emitted at 320: 64 samples are 8 ms at 8 kHz (the 16 kHz formula gives 4 ms)."""
    dataset = make_dataset(tmp_path, SPECS_8K, sample_rate=8_000)
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(256), dataset=dataset)
    assert meta_of(out)["buffering_delay_ms"] == 8.0


def test_hold_uses_the_manifest_rate(monkeypatch, tmp_path):
    """Frames are 80 samples at 8 kHz: the pair emitted at 320 holds from frame 3 on (at 16 kHz from frame 1)."""
    dataset = make_dataset(tmp_path, SPECS_8K, sample_rate=8_000)
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(256), dataset=dataset)
    predictions, _ = tables(out)
    probs = {
        file_id: [
            p
            for i, p in zip(predictions["file_id"].to_pylist(), predictions["speech_prob"].to_pylist(), strict=True)
            if i == file_id
        ]
        for file_id in ("g0", "g1")
    }
    assert probs["g0"] == pytest.approx([0, 0, 0, 0.4, 0.4])
    assert probs["g1"] == pytest.approx([0, 0, 0, 0.2])


def test_an_unsupported_manifest_rate_is_refused_before_any_file_is_read(monkeypatch, tmp_path):
    detector = WindowDetector(256)
    with pytest.raises(ValueError, match="11025"):
        run_predict(monkeypatch, tmp_path, detector, dataset=make_dataset(tmp_path, SPECS_8K, sample_rate=11_025))
    assert detector.resets == []
    assert not (tmp_path / "run").exists()  # no part file, no run directory


def test_a_wav_at_another_rate_than_the_manifest_is_refused(tmp_path):
    data = make_dataset(tmp_path, SPECS_8K, sample_rate=8_000)
    sf.write(data.cache / data.rows[0]["path"], np.full(400, 0.4, np.float32), 16_000, subtype="FLOAT")
    with pytest.raises(ValueError, match=r"differs from the manifest.*16000.*8000.*just bench-prepare toy"):
        load_audio_checked(data.cache, data.rows[0], 8_000)


def test_resumed_meta_equals_uninterrupted_meta(monkeypatch, tmp_path):
    """Review Focus: the largest buffering delay (128 samples) sits in part 0, which the resumed process skips."""
    data = make_dataset(tmp_path, SPECS)
    _, whole = run_predict(monkeypatch, tmp_path, LagDetector(), dataset=data, out="whole")
    install_adapter(monkeypatch, "fake_adapter", LagDetector(fail_on_reset=4))  # stops in the second file of part 1
    cut = tmp_path / "cut"
    with pytest.raises(BoomError):
        predict("fake_adapter", "fake", data.manifest, data.cache, cut, 160, tmp_path / "weights", 2)
    assert names(cut, "predictions") == ["part-0000.parquet"]
    assert not (cut / "meta.json").exists()
    resumed = LagDetector()
    run_predict(monkeypatch, tmp_path, resumed, dataset=data, out="cut")
    assert resumed.n_resets == 3  # f2, f3 and f4: part 0 was not run again
    assert stable(meta_of(cut)) == stable(meta_of(whole))
    assert meta_of(cut)["buffering_delay_ms"] == 8.0
    assert [t.equals(u) for t, u in zip(tables(cut), tables(whole), strict=True)] == [True, True]


def test_buffering_delay_is_rebuilt_from_the_events_on_disk(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, LagDetector())
    first = meta_of(out)
    (out / "meta.json").unlink()
    again = LagDetector()
    run_predict(monkeypatch, tmp_path, again)  # every part exists: no file is processed
    assert again.n_resets == 0
    assert stable(meta_of(out)) == stable(first)


def test_peak_rss_is_the_highest_over_all_parts(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, LagDetector())
    part = out / "events" / "part-0000.parquet"
    table = pq.read_table(part)
    pq.write_table(table.replace_schema_metadata(table.schema.metadata | {b"peak_rss_mb": b"99999.000"}), part)
    (out / "meta.json").unlink()
    run_predict(monkeypatch, tmp_path, LagDetector())
    assert meta_of(out)["peak_rss_mb"] == 99999.0


def test_a_run_with_another_part_size_is_refused_before_any_file_is_run(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512), part_size=2)
    (out / "meta.json").unlink()
    (out / "predictions" / "part-0000.parquet").unlink()  # a part that would be written again with the new size
    again = WindowDetector(512)
    with pytest.raises(RuntimeError, match="written with part_size 2; delete the run directory"):
        run_predict(monkeypatch, tmp_path, again, part_size=3)
    assert again.resets == []


def test_a_part_past_the_last_one_is_refused_before_any_file_is_run(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512))
    (out / "meta.json").unlink()
    (out / "predictions" / "part-0000.parquet").unlink()
    again = WindowDetector(512)
    with pytest.raises(RuntimeError, match=r"part-0002\.parquet is past the last of 2 parts; delete the run directory"):
        run_predict(monkeypatch, tmp_path, again, dataset=make_dataset(tmp_path, SPECS[:4]))
    assert again.resets == []


def test_parts_that_cover_fewer_files_than_the_manifest_are_refused(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512))
    (out / "meta.json").unlink()
    longer = make_dataset(tmp_path, [*SPECS, ("f5", 1600, 10, 0.1)])  # still three parts of two
    with pytest.raises(RuntimeError, match="cover 5 files, the manifest has 6"):
        run_predict(monkeypatch, tmp_path, WindowDetector(512), dataset=longer)
    assert not (out / "meta.json").exists()


@pytest.mark.parametrize("sub", ["predictions", "events"])
def test_an_empty_part_file_is_written_again(monkeypatch, tmp_path, sub):
    """A crash can leave a renamed file without content: it never counts as done."""
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512))
    before = tables(out)
    (out / sub / "part-0001.parquet").write_bytes(b"")
    (out / "meta.json").unlink()
    again = WindowDetector(512)
    run_predict(monkeypatch, tmp_path, again)
    assert len(again.resets) == 2
    assert [t.equals(u) for t, u in zip(before, tables(out), strict=True)] == [True, True]


@pytest.mark.parametrize("part_size", [0, -1])
def test_a_part_size_below_one_is_refused(monkeypatch, tmp_path, part_size):
    with pytest.raises(ValueError, match=f"part_size must be at least 1, got {part_size}"):
        run_predict(monkeypatch, tmp_path, WindowDetector(512), part_size=part_size)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("lookahead", ["30", True, None, float("nan"), float("inf"), -1.0])
def test_a_lookahead_that_is_not_a_number_is_refused_before_any_file_is_read(monkeypatch, tmp_path, lookahead):
    detector = WindowDetector(512, meta=default_meta(lookahead_ms=lookahead))
    with pytest.raises(ValueError, match="lookahead_ms must be a finite number >= 0"):
        run_predict(monkeypatch, tmp_path, detector)
    assert detector.resets == []


def test_an_integer_lookahead_of_zero_is_accepted(monkeypatch, tmp_path):
    _, out = run_predict(monkeypatch, tmp_path, WindowDetector(512, meta=default_meta(lookahead_ms=0)))
    assert meta_of(out)["algorithmic_latency_ms"] == 8.0


def test_chunk_sha256_of_a_non_causal_empty_file_has_no_chunk():
    expected = hashlib.sha256((chunk_digest("ab", []) + "\n").encode()).hexdigest()
    assert run_chunk_sha256([{"sha256": "ab", "n_samples": 0}], None) == expected


def test_a_causal_system_that_never_emits_is_refused(monkeypatch, tmp_path):
    message = r"^fake emitted no pair in the whole run; delete the run directory " + re.escape(str(tmp_path / "run"))
    with pytest.raises(RuntimeError, match=message):
        run_predict(monkeypatch, tmp_path, ScriptedDetector([]))
    assert not (tmp_path / "run" / "meta.json").exists()


def test_a_non_causal_system_that_never_emits_is_refused(monkeypatch, tmp_path):
    message = r"^fake emitted no pair in the whole run; delete the run directory " + re.escape(str(tmp_path / "run"))
    with pytest.raises(RuntimeError, match=message):
        run_predict(monkeypatch, tmp_path, ScriptedDetector([], meta=default_meta(causal=False)), chunk=None)
    assert not (tmp_path / "run" / "meta.json").exists()


def test_a_crash_in_the_adapter_names_the_file(monkeypatch, tmp_path):
    with pytest.raises(BoomError) as error:
        run_predict(monkeypatch, tmp_path, LagDetector(fail_on_reset=3))  # one reset per file: the third is f2
    assert error.value.__notes__ == ["while predicting f2"]


def test_meta_has_latency_and_chunk_digest(monkeypatch, tmp_path):
    detector = WindowDetector(512, flush_tail=True, meta=default_meta(lookahead_ms=30.0, runtime="numpy 2.5"))
    data, out = run_predict(monkeypatch, tmp_path, detector)
    meta = meta_of(out)
    for key in (
        "system", "version", "weights_sha256", "runtime", "threads", "cpu_model", "chunk_samples", "causal",
        "lookahead_ms", "buffering_delay_ms", "algorithmic_latency_ms", "default_threshold", "chunk_sha256",
        "manifest_sha256", "n_files", "peak_rss_mb", "machine", "kernel", "python", "flags", "governor", "boost",
        "commit", "pinning", "load_average",
    ):  # fmt: skip
        assert key in meta
    assert (meta["chunk_samples"], meta["causal"], meta["runtime"], meta["n_files"]) == (160, True, "numpy 2.5", 5)
    assert meta["buffering_delay_ms"] == 8.0  # 128 samples at 16 kHz: pair end 512 emitted at 640
    assert meta["algorithmic_latency_ms"] == meta["buffering_delay_ms"] + meta["lookahead_ms"] == 38.0
    assert meta["manifest_sha256"] == file_sha256(data.manifest)
    digests = sorted(chunk_digest(r["sha256"], chunk_bounds(r["n_samples"], 160)) for r in data.rows)
    assert meta["chunk_sha256"] == hashlib.sha256("".join(d + "\n" for d in digests).encode()).hexdigest()


def test_meta_system_is_the_row_name_passed_on_the_command_line(monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(
        monkeypatch, "fake_adapter", WindowDetector(512, meta=default_meta(system="webrtc")), {"webrtc-m2": {}}
    )
    predict("fake_adapter", "webrtc-m2", data.manifest, data.cache, tmp_path / "run", 160, tmp_path / "w", 2)
    assert meta_of(tmp_path / "run")["system"] == "webrtc-m2"


def test_chunk_sha256_changes_with_chunk_samples(monkeypatch, tmp_path):
    _, out_160 = run_predict(monkeypatch, tmp_path, WindowDetector(512), chunk=160, out="c160")
    _, out_512 = run_predict(monkeypatch, tmp_path, WindowDetector(512), chunk=512, out="c512")
    assert meta_of(out_160)["chunk_sha256"] != meta_of(out_512)["chunk_sha256"]
    assert meta_of(out_160)["manifest_sha256"] == meta_of(out_512)["manifest_sha256"]


def test_non_causal_run_has_one_chunk_per_file_and_no_latency(monkeypatch, tmp_path):
    detector = ScriptedDetector([[(480, 0.25), (1000, 0.75)]], meta=default_meta(causal=False))
    data, out = run_predict(monkeypatch, tmp_path, detector, chunk=None)
    meta = meta_of(out)
    assert meta["chunk_samples"] is None
    assert meta["causal"] is False
    assert meta["buffering_delay_ms"] is None
    assert meta["algorithmic_latency_ms"] is None
    assert meta["chunk_sha256"] == run_chunk_sha256(data.rows, None)
    predictions, events = tables(out)
    assert set(events["emit_sample"].to_pylist()) == {
        1600,
        1595,
        100,
        3200,
    }  # every pair is emitted at the end of its file
    f0 = [
        p
        for i, p in zip(predictions["file_id"].to_pylist(), predictions["speech_prob"].to_pylist(), strict=True)
        if i == "f0"
    ]
    assert f0 == [0.25] * 3 + [0.75] * 7  # frame ends up to 480 take that pair, the later ones the pair ending at 1000


@pytest.mark.parametrize(("causal", "chunk"), [(True, None), (False, 160)])
def test_chunk_samples_must_match_causality(monkeypatch, tmp_path, causal, chunk):
    detector = WindowDetector(512, meta=default_meta(causal=causal))
    with pytest.raises(ValueError, match="needs chunk_samples"):
        run_predict(monkeypatch, tmp_path, detector, chunk=chunk)


def test_meta_without_required_keys_is_refused_before_any_file_is_read(monkeypatch, tmp_path):
    meta = default_meta()
    del meta["version"]
    detector = WindowDetector(512, meta=meta)
    with pytest.raises(ValueError, match="lacks version"):
        run_predict(monkeypatch, tmp_path, detector)
    assert detector.resets == []
    assert not (tmp_path / "run").exists()


def test_meta_that_is_not_json_is_refused_before_any_file_is_read(monkeypatch, tmp_path):
    detector = WindowDetector(512, meta=default_meta(runtime=np.float32(1.5)))
    with pytest.raises(TypeError):
        run_predict(monkeypatch, tmp_path, detector)
    assert detector.resets == []


def test_unknown_system_lists_the_choices(monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512), systems={"a": {}, "b": {}})
    with pytest.raises(ValueError, match="has no system 'nope'; it has a, b"):
        predict("fake_adapter", "nope", data.manifest, data.cache, tmp_path / "run", 160, tmp_path, 2)


def test_variant_keywords_reach_make_detector(monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS)
    module = install_adapter(monkeypatch, "fake_adapter", WindowDetector(512), systems={"fake-m3": {"mode": 3}})
    seen = []
    module.make_detector = lambda weights_dir, **variant: seen.append((weights_dir, variant)) or WindowDetector(512)
    predict("fake_adapter", "fake-m3", data.manifest, data.cache, tmp_path / "run", 160, tmp_path / "w", 2)
    assert seen == [(tmp_path / "w", {"mode": 3})]


def test_pair_error_names_the_file(monkeypatch, tmp_path):
    detector = ScriptedDetector([[(512, float("nan"))]])
    with pytest.raises(PairError, match=r"^f0: prob nan"):
        run_predict(monkeypatch, tmp_path, detector)


def test_empty_manifest_is_refused(monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS)
    pq.write_table(pq.read_table(data.manifest).slice(0, 0), data.manifest)
    with pytest.raises(ValueError, match="no rows"):
        run_predict(monkeypatch, tmp_path, WindowDetector(512), dataset=data)


def test_load_manifest_sorts_by_file_id(tmp_path):
    data = make_dataset(tmp_path, [("b", 160, 1, 0.1), ("a", 160, 1, 0.1), ("c", 160, 1, 0.1)])
    assert [r["file_id"] for r in load_manifest(data.manifest)] == ["a", "b", "c"]
    assert set(load_manifest(data.manifest)[0]) == {"file_id", "path", "n_samples", "n_frames", "sha256"}


def test_load_audio_checked_returns_the_cached_samples(tmp_path):
    data = make_dataset(tmp_path, [("a", 320, 2, 0.25)])
    audio = load_audio_checked(data.cache, data.rows[0])
    assert audio.dtype == np.float32
    np.testing.assert_array_equal(audio, np.full(320, 0.25, np.float32))


def test_a_rewritten_cache_file_with_the_same_samples_is_accepted(tmp_path):
    """The check is over the samples: the bytes of a float WAV change with the PEAK chunk's timestamp."""
    data = make_dataset(tmp_path, [("a", 320, 2, 0.25)])
    path = data.cache / data.rows[0]["path"]
    sf.write(path, np.full(320, 0.25, np.float32), 16_000, subtype="FLOAT")
    assert len(load_audio_checked(data.cache, data.rows[0])) == 320


def test_a_missing_cache_file_names_the_prepare_command(tmp_path):
    data = make_dataset(tmp_path, [("a", 320, 2, 0.25)])
    (data.cache / data.rows[0]["path"]).unlink()
    with pytest.raises(FileNotFoundError, match="just bench-prepare toy"):
        load_audio_checked(data.cache, data.rows[0])


@pytest.mark.parametrize("damage", ["other samples", "other rate"])
def test_a_changed_cache_file_names_the_prepare_command(tmp_path, damage):
    data = make_dataset(tmp_path, [("a", 320, 2, 0.25)])
    path = data.cache / data.rows[0]["path"]
    samples, rate = (
        (np.full(320, 0.5, np.float32), 16_000)
        if damage == "other samples"
        else (np.full(320, 0.25, np.float32), 8_000)
    )
    sf.write(path, samples, rate, subtype="FLOAT")
    with pytest.raises(ValueError, match=r"differs from the manifest.*just bench-prepare toy"):
        load_audio_checked(data.cache, data.rows[0])


def test_predict_stops_on_a_changed_cache_file(monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS)
    sf.write(data.cache / data.rows[1]["path"], np.zeros(1595, np.float32), 16_000, subtype="FLOAT")
    with pytest.raises(ValueError, match="just bench-prepare toy"):
        run_predict(monkeypatch, tmp_path, WindowDetector(512), dataset=data)
    assert not (tmp_path / "run" / "meta.json").exists()


def test_a_detector_that_writes_into_its_chunk_raises(monkeypatch, tmp_path):
    """The loaded audio is reused across passes, so no adapter may change it."""

    class Writer(WindowDetector):
        def push(self, chunk):
            chunk[0] = 1.0
            return []

    with pytest.raises(ValueError, match="read-only"):
        run_predict(monkeypatch, tmp_path, Writer())
