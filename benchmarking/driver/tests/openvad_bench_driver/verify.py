# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from driver_support import (
    ScriptedDetector,
    WindowDetector,
    cli_argv,
    default_meta,
    install_adapter,
    make_dataset,
)
from openvad_bench_driver import __main__ as cli
from openvad_bench_driver import verify
from openvad_bench_driver.protocol import PairError
from openvad_bench_driver.verify import CHUNK_SIZES, poison, verify_detector


SR = 16_000


def noise_files(n_files=2, n_samples=4000):
    rng = np.random.default_rng(1)
    return [rng.uniform(-0.5, 0.5, n_samples).astype(np.float32) for _ in range(n_files)]


def kinds(report):
    return {f.check for f in report.failures}


def test_the_chunk_sizes_are_512_320_and_97():
    assert CHUNK_SIZES == (512, 320, 97)


def test_honest_detector_passes_every_check():
    report = verify_detector(WindowDetector(512), noise_files(), SR)
    assert report.failures == []
    # per file: 2 invariance checks, and 5 of the 7 pairs (ends 512 to 3584) poisoned at each of the 3 chunk sizes
    assert report.checks == 2 * (2 + 3 * 5)


def test_a_detector_with_declared_lookahead_passes():
    """The probability uses 160 samples after the window and end_sample says so."""
    report = verify_detector(WindowDetector(512, extra=160, stamp="end+extra"), noise_files(), SR)
    assert report.failures == []


def test_understated_end_sample_fails_the_poison_check():
    """The probability uses 160 samples beyond the stamped end_sample: the end-sample test of the spec."""
    report = verify_detector(WindowDetector(512, extra=160, stamp="end"), noise_files(), SR)
    assert kinds(report) == {"poison"}
    assert {f.chunk_samples for f in report.failures} == {512, 320, 97}  # every chunk size catches it
    assert all(f.end_sample is not None and f.end_sample % 512 == 0 for f in report.failures)


def test_stamping_the_pushed_samples_fails_the_chunk_invariance_check():
    """Review B: end_sample = samples pushed passes the poison check, and reports a buffering delay of 0."""
    report = verify_detector(WindowDetector(512, stamp="pushed"), noise_files(), SR)
    assert kinds(report) == {"chunk-invariance"}
    assert {f.chunk_samples for f in report.failures} == {320, 97}  # compared with chunk 512
    assert "differs between chunk 512 and 320" in report.failures[0].detail


def test_a_probability_that_depends_on_the_chunking_fails_the_chunk_invariance_check():
    class ChunkBiased(WindowDetector):
        def push(self, chunk):
            self.last = len(chunk)
            return super().push(chunk)

        def _prob(self, lo, hi):
            return super()._prob(lo, hi) * 0.5 + 1e-6 * self.last

    report = verify_detector(ChunkBiased(512), noise_files(1), SR)
    assert "chunk-invariance" in kinds(report)
    assert "pair 0 differs" in report.failures[0].detail


def test_poison_is_loud_noise_after_end_sample():
    audio = noise_files(1)[0]
    original = audio.copy()
    out = poison(audio, 1000, np.random.default_rng(0))
    np.testing.assert_array_equal(audio, original)  # the input is not touched
    np.testing.assert_array_equal(out[:1000], audio[:1000])
    assert out.dtype == np.float32
    assert not out.flags.writeable  # adapters get read-only chunks, as in predict
    assert not np.any(out[1000:] == audio[1000:])
    assert 0.8 < np.abs(out[1000:]).max() <= 0.9
    assert np.abs(out[1000:]).mean() > 0.4  # uniform in [-0.9, 0.9] has a mean magnitude of 0.45


def test_cut_points_are_pair_ends_off_the_chunk_frame_and_window_grid(monkeypatch):
    cuts: list[int] = []
    real = verify.poison
    monkeypatch.setattr(verify, "poison", lambda audio, end, rng: cuts.append(end) or real(audio, end, rng))
    verify_detector(WindowDetector(240), noise_files(1), SR)  # pairs end at multiples of 240
    assert cuts
    assert all(c % 240 == 0 for c in cuts)
    assert any(c % 512 for c in cuts)
    assert any(c % 160 for c in cuts)


def test_pairs_are_chosen_reproducibly_per_seed():
    understated = WindowDetector(512, extra=160, stamp="end")
    a = verify_detector(understated, noise_files(), SR, seed=0)
    b = verify_detector(understated, noise_files(), SR, seed=0)
    c = verify_detector(understated, noise_files(), SR, seed=1)
    assert a == b
    assert [f.end_sample for f in a.failures] != [f.end_sample for f in c.failures]


def test_pairs_per_file_bounds_the_poison_runs():
    report = verify_detector(WindowDetector(512), noise_files(1), SR, pairs_per_file=2)
    assert report.checks == 2 + 3 * 2


def test_a_pair_at_the_end_of_the_file_is_not_poisoned():
    audio = [np.full(100, 0.3, np.float32)]
    report = verify_detector(WindowDetector(512, flush_tail=True), audio, SR)  # the only pair ends at sample 100 of 100
    assert report.checks == 2  # the two invariance checks
    assert report.failures == []


def test_a_pair_error_from_the_detector_propagates():
    class Peeking(WindowDetector):
        def push(self, chunk):
            return [(len(self.buf) + 1000, 0.5)] if len(self.buf) > 600 else super().push(chunk)

    with pytest.raises(PairError, match="past emit_sample"):
        verify_detector(Peeking(512), noise_files(1), SR)


def test_a_writeable_input_reaches_the_detector_read_only_and_is_not_changed():
    seen: set[bool] = set()

    class Recording(WindowDetector):
        def push(self, chunk):
            seen.add(chunk.flags.writeable)
            return super().push(chunk)

    audio = noise_files(1)[0]
    original = audio.copy()
    verify_detector(Recording(512), [audio], SR)
    assert seen == {False}
    assert audio.flags.writeable  # the caller's flag is not flipped
    np.testing.assert_array_equal(audio, original)


SPECS = [("a", 4000, 25, 0.4), ("b", 3200, 20, 0.2), ("c", 2400, 15, 0.1)]


def verify_argv(data, weights, **extra):
    return cli_argv(
        "verify",
        adapter="fake_adapter",
        system="fake",
        manifest=data.manifest,
        cache=data.cache,
        weights_dir=weights,
        **extra,
    )


def test_verify_command_passes_an_honest_adapter(one_thread, monkeypatch, tmp_path, capsys):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    assert cli.main(verify_argv(data, tmp_path, files=1)) == 0
    assert capsys.readouterr().out.strip().endswith("fake: 17 checks, 0 failures")  # one file: 2 + 3 * 5


def test_verify_command_fails_a_dishonest_adapter_and_prints_why(one_thread, monkeypatch, tmp_path, capsys):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512, extra=160, stamp="end"))
    assert cli.main(verify_argv(data, tmp_path)) == 1
    out = capsys.readouterr().out
    assert "FAIL file 0 chunk 512 poison" in out
    assert "failures" in out


def test_verify_command_skips_a_non_causal_adapter(one_thread, monkeypatch, tmp_path, capsys):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512, meta=default_meta(causal=False)))
    assert cli.main(verify_argv(data, tmp_path)) == 0
    assert "non-causal: nothing to verify" in capsys.readouterr().out


def test_verify_command_prints_the_chunk_invariance_failure(one_thread, monkeypatch, tmp_path, capsys):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512, stamp="pushed"))
    assert cli.main(verify_argv(data, tmp_path, files=1)) == 1
    assert "FAIL file 0 chunk 320 chunk-invariance: pair 0 differs" in capsys.readouterr().out


def test_verify_command_fails_when_no_poison_check_ran(one_thread, monkeypatch, tmp_path, capsys):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", ScriptedDetector([]))  # never emits a pair
    assert cli.main(verify_argv(data, tmp_path, files=1)) == 1
    out = capsys.readouterr().out
    assert "fake: 2 checks, 0 failures" in out
    assert "FAIL no poison check ran" in out


@pytest.mark.parametrize("files", [0, -1])
def test_verify_command_rejects_files_below_1(one_thread, monkeypatch, tmp_path, capsys, files):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    assert cli.main(verify_argv(data, tmp_path, files=files)) == 1
    captured = capsys.readouterr()
    assert f"--files must be at least 1, got {files}" in captured.err
    assert captured.out == ""


def test_verify_command_spreads_its_files_over_the_sorted_manifest(one_thread, monkeypatch, tmp_path):
    data = make_dataset(tmp_path, [("d", 1600, 10, 0.3), *reversed(SPECS)])  # written in the order d, c, b, a
    seen: list[int] = []
    real = verify.verify_detector
    monkeypatch.setattr(
        verify, "verify_detector", lambda det, files, sr: seen.extend(len(f) for f in files) or real(det, files, sr)
    )
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    cli.main(verify_argv(data, tmp_path, files=2))
    assert seen == [4000, 2400]  # a and c, not the head a and b


def test_the_picked_rows_cover_more_than_one_condition():
    ids = sorted(  # LibriVAD small ids: the head of the manifest is one kind, noise and SNR only
        f"{kind}/test-clean/{noise}_noise/{snr}/utt{utt:02d}"
        for kind in ("LibriSpeech", "LibriSpeechConcat")
        for noise in ("Babble", "Nature", "Office")
        for snr in (-5, 0, 5, 10)
        for utt in range(20)
    )
    picked = [row["file_id"].split("/") for row in verify.spread([{"file_id": i} for i in ids], 10)]
    assert len(picked) == 10
    for part in (0, 2, 3):  # kind, noise, SNR
        assert len({parts[part] for parts in picked}) > 1
    assert verify.spread([{"file_id": "a"}], 10) == [{"file_id": "a"}]
    assert verify.spread([], 10) == []


def test_verify_command_refuses_a_process_that_is_not_single_thread(monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert cli.main(verify_argv(data, tmp_path)) == 2
