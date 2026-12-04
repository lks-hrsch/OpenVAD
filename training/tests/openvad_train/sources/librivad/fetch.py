# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from fetch_support import clean_run, git_blob, hf_server
from librivad_support import FAIL_PAIR_ENV, SHORT_LABEL_WAVS, make_upstream, tree_digest
from openvad_train import raw
from openvad_train.sources.librivad import adapter as librivad_source
from openvad_train.sources.librivad import fetch as librivad


@pytest.mark.parametrize("has_manifest", [False, True], ids=["no-manifest", "changed-tree"])
def test_librivad_small_needs_a_complete_medium(monkeypatch, has_manifest):
    monkeypatch.setattr(librivad.subprocess, "run", lambda *_, **__: pytest.fail("must not generate"))
    medium = raw.raw_dir("librivad")
    if has_manifest:
        medium.mkdir(parents=True)
        raw.write_manifest(medium, {"dataset": "librivad", "labels_dir": "repo/Files/Labels"})
        (medium / "appeared-later.wav").touch()
    with pytest.raises(RuntimeError, match="just fetch librivad"):
        librivad.fetch_librivad_small()


# The pinned table as written in the code, before the fixture below swaps in counts that tiny fake runs can reach.
PINNED_COUNTS = librivad.LIBRIVAD_COUNTS
FAKE_COUNTS = {
    "medium": {f"{d}/{s}": 1 for d in ("LibriSpeech", "LibriSpeechConcat") for s in librivad.LIBRIVAD_SPLITS},
    "val": {"LibriSpeech/dev-clean": 24, "LibriSpeechConcat/dev-clean": 12},
}
FAKE_COUNTS["small"] = FAKE_COUNTS["medium"]


@pytest.fixture(autouse=True)
def fake_counts(monkeypatch):
    monkeypatch.setattr(librivad, "LIBRIVAD_COUNTS", FAKE_COUNTS)


def test_the_pinned_counts_name_the_splits_that_each_size_generates():
    assert PINNED_COUNTS.keys() == {"medium", "small", "val"}
    for size in ("medium", "small"):
        assert PINNED_COUNTS[size].keys() == {
            f"{d}/{s}" for d in ("LibriSpeech", "LibriSpeechConcat") for s in librivad.LIBRIVAD_SPLITS
        }
    assert PINNED_COUNTS["val"].keys() == {"LibriSpeech/dev-clean", "LibriSpeechConcat/dev-clean"}
    assert PINNED_COUNTS["medium"]["LibriSpeech/train-clean-100"] == 154_116
    assert PINNED_COUNTS["small"]["LibriSpeechConcat/test-clean"] == 756
    assert PINNED_COUNTS["val"]["LibriSpeechConcat/dev-clean"] == 7_344


def test_librivad_files_skips_eval_and_zips():
    tree = [
        {"type": "file", "path": "setup.py"},
        {"type": "file", "path": "Scripts/create_labels.py"},
        {"type": "file", "path": "Files/Noises.zip"},
        {"type": "file", "path": "Eval-ViT-MFCC/mfcc.py"},
        {"type": "directory", "path": "Scripts"},
    ]
    assert librivad.librivad_files(tree) == ["Scripts/create_labels.py", "setup.py"]


def test_librivad_uv_cmd_is_isolated():
    cmd = librivad.librivad_uv_cmd("setup.py", "EU")
    assert cmd[:3] == ["uv", "run", "--no-project"]
    assert cmd[-3:] == ["python", "setup.py", "EU"]


def test_librivad_counts_per_dataset_and_split(tmp_path):
    for rel in (
        "LibriSpeech/train-clean-100/n1/0/a.wav",
        "LibriSpeech/train-clean-100/n2/0/b.wav",
        "LibriSpeechConcat/test-clean/n1/0/c.wav",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
    (tmp_path / "LibriSpeech/train-clean-100/n1/0/ignored.txt").touch()
    assert librivad.librivad_counts(tmp_path) == {"LibriSpeech/train-clean-100": 2, "LibriSpeechConcat/test-clean": 1}


def _fake_file(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix == ".zip":
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr(f"{dest.stem}.txt", "x")
    else:
        dest.write_text("x")
    return dest


def _make_wavs(generated, skip=()):
    for d in ("LibriSpeech", "LibriSpeechConcat"):
        for split in ("train-clean-100", "test-clean"):
            if f"{d}/{split}" not in skip:
                wav = generated / d / split / "n/0/a.wav"
                wav.parent.mkdir(parents=True, exist_ok=True)
                wav.touch()


def test_fetch_librivad_runs_setup_then_generate_and_records_manifest(monkeypatch):
    tree = [
        {"type": "file", "path": "setup.py", "size": 9, "oid": git_blob(b"setup")},
        {"type": "file", "path": "Files/Noises.zip", "lfs": {"oid": "aa"}},
        {"type": "file", "path": "Files/Forced_alignments.zip", "lfs": {"oid": "bb"}},
    ]
    downloads: list[tuple[str, str | None]] = []
    blobs: dict[str, str | None] = {}

    def fake_download(url, dest, **kw):
        downloads.append((url, kw.get("sha256")))
        blobs[dest.name] = kw.get("git_blob")
        return _fake_file(dest)

    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw["cwd"], kw["check"]))
        repo = kw["cwd"]
        if "setup.py" in cmd:
            (repo / "Files/Labels").mkdir(parents=True)
        else:
            _make_wavs(raw.raw_dir("librivad") / "generated")

    monkeypatch.setattr(librivad, "hf_tree", lambda *_: tree)
    monkeypatch.setattr(librivad, "download", fake_download)
    monkeypatch.setattr(librivad.subprocess, "run", fake_run)
    librivad.fetch_librivad()
    out = raw.raw_dir("librivad")
    assert calls[0][0][-2:] == ["setup.py", "EU"]
    assert calls[1][0][-3:] == ["medium", "--save_dir", str(out / "generated")]
    assert all(c[1:] == (out / "repo", True) for c in calls)
    noises = f"https://huggingface.co/datasets/LibriVAD/LibriVAD/resolve/{librivad.LIBRIVAD_REV}/Files/Noises.zip"
    assert (noises, "aa") in downloads
    assert blobs["setup.py"] == git_blob(b"setup")  # the git hash goes along, for the file that is not in LFS
    m = clean_run("librivad")
    assert m["labels_dir"] == "repo/Files/Labels"
    assert m["counts"]["LibriSpeech/train-clean-100"] == 1
    assert len(m["counts"]) == 4
    assert m["splits"] == ["train-clean-100", "test-clean"]
    assert (out / "repo/Files/Noises/Noises.txt").exists()
    assert not (out / "repo/Files/Noises.zip").exists()
    assert {"url": noises, "sha256": "aa"} in m["sources"]
    assert {"url": noises.replace("Files/Noises.zip", "setup.py"), "git_blob": git_blob(b"setup")} in m["sources"]
    assert m["revision"] == librivad.LIBRIVAD_REV


def test_fetch_librivad_refuses_an_lfs_file_that_does_not_match_its_listed_hash(monkeypatch):
    listing = f"https://huggingface.co/api/datasets/LibriVAD/LibriVAD/tree/{librivad.LIBRIVAD_REV}?recursive=true"
    base = f"https://huggingface.co/datasets/LibriVAD/LibriVAD/resolve/{librivad.LIBRIVAD_REV}"
    oid = hashlib.sha256(b"model").hexdigest()
    tree = [
        {"type": "file", "path": p, "size": 7, "lfs": {"oid": oid}}
        for p in ("Scripts/model.bin", *librivad.LIBRIVAD_ZIPS)
    ]
    files = {f"{base}/Scripts/model.bin": b"corrupt"}
    hf_server(monkeypatch, {listing: tree}, files)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        librivad.fetch_librivad()
    assert raw.read_manifest(raw.raw_dir("librivad")) is None
    assert not (raw.raw_dir("librivad") / "repo/Scripts/model.bin").exists()


def _librivad_stub(monkeypatch, *, labels: bool, marker: bool | None = None):
    """Pre-populate a repo as if setup.py ran; return the recorded downloads and script names."""
    files = raw.raw_dir("librivad") / "repo/Files"
    for rel in ("Noises/n.wav", "Forced_alignments/a.txt", "Datasets/Flac/x.flac") + (
        ("Labels/l.npy",) if labels else ()
    ):
        (files / rel).parent.mkdir(parents=True, exist_ok=True)
        (files / rel).touch()
    if labels if marker is None else marker:
        (files.parent.parent / ".setup-done").touch()
    tree = [{"type": "file", "path": z, "lfs": {"oid": "aa"}} for z in librivad.LIBRIVAD_ZIPS]
    downloaded: list[str] = []
    scripts: list[str] = []

    def fake_download(url, dest, **_):
        downloaded.append(url)
        return _fake_file(dest)

    def fake_run(cmd, **kw):
        scripts.append(cmd[cmd.index("python") + 1])
        if "setup.py" in cmd:
            (kw["cwd"] / "Files/Labels").mkdir(parents=True, exist_ok=True)
        else:
            _make_wavs(kw["cwd"].parent / "generated")

    monkeypatch.setattr(librivad, "hf_tree", lambda *_: tree)
    monkeypatch.setattr(librivad, "download", fake_download)
    monkeypatch.setattr(librivad.subprocess, "run", fake_run)
    return downloaded, scripts


def test_fetch_librivad_after_a_crash_before_the_manifest_repeats_nothing(monkeypatch):
    downloaded, scripts = _librivad_stub(monkeypatch, labels=False)
    write_manifest = librivad.write_manifest

    def crash(*_):
        raise OSError("share gone")

    monkeypatch.setattr(librivad, "write_manifest", crash)
    with pytest.raises(OSError, match="share gone"):
        librivad.fetch_librivad()
    downloaded.clear()
    monkeypatch.setattr(librivad, "write_manifest", write_manifest)
    librivad.fetch_librivad()
    assert scripts == ["setup.py", "create_LibriVAD.py"]
    assert not [u for u in downloaded if u.endswith(".zip")]
    assert raw.is_complete(raw.raw_dir("librivad"))


def test_fetch_librivad_reruns_setup_when_labels_exist_but_marker_missing(monkeypatch):
    _, scripts = _librivad_stub(monkeypatch, labels=True, marker=False)
    librivad.fetch_librivad()
    assert scripts == ["setup.py", "create_LibriVAD.py"]


def test_fetch_librivad_after_failed_setup_keeps_the_extracted_zips(monkeypatch):
    # setup.py skips a populated folder and deletes its zip even when extraction fails, so we extract and mark.
    downloaded, scripts = _librivad_stub(monkeypatch, labels=False)
    out = raw.raw_dir("librivad")
    working_run = librivad.subprocess.run

    def setup_dies(cmd, **_):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(librivad.subprocess, "run", setup_dies)
    with pytest.raises(subprocess.CalledProcessError):
        librivad.fetch_librivad()
    assert sorted(u.rsplit("/", 1)[1] for u in downloaded if u.endswith(".zip")) == [
        "Forced_alignments.zip",
        "Noises.zip",
    ]
    assert (out / "repo/Files/Noises/Noises.txt").exists()
    downloaded.clear()
    (out / "repo/Files/Noises.zip").touch()  # left behind by a crash after the marker
    monkeypatch.setattr(librivad.subprocess, "run", working_run)
    librivad.fetch_librivad()
    assert not [u for u in downloaded if u.endswith(".zip")]
    assert not (out / "repo/Files/Noises.zip").exists()
    assert scripts == ["setup.py", "create_LibriVAD.py"]


def test_fetch_librivad_small_generates_from_the_medium_setup(monkeypatch):
    _librivad_stub(monkeypatch, labels=True)
    librivad.fetch_librivad()
    medium, small = raw.raw_dir("librivad"), raw.raw_dir("librivad-small")
    calls = []

    def fake_run(cmd, *, cwd, check):
        calls.append((cmd, cwd, check))
        _make_wavs(small / "generated")

    monkeypatch.setattr(librivad.subprocess, "run", fake_run)
    librivad.fetch_librivad_small()
    assert [c[1:] for c in calls] == [(medium / "repo", True)]
    assert calls[0][0][-3:] == ["small", "--save_dir", str(small / "generated")]
    m = clean_run("librivad-small")
    assert m["size"] == "small"
    assert (small / m["labels_dir"]).is_dir()
    assert "independent benchmark row, never trained on (ADR 0020)" in m["use"]
    assert "its train split is unused" in m["use"]


@pytest.mark.parametrize("empty_dir", [False, True], ids=["missing", "empty"])
def test_fetch_librivad_rejects_missing_or_empty_split(monkeypatch, empty_dir):
    _librivad_stub(monkeypatch, labels=True)
    gen = raw.raw_dir("librivad") / "generated"

    def fake_run(cmd, **_):
        _make_wavs(gen, skip=("LibriSpeechConcat/test-clean",))
        if empty_dir:
            (gen / "LibriSpeechConcat/test-clean").mkdir()

    monkeypatch.setattr(librivad.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match=r"LibriSpeechConcat/test-clean: 0 of 1.*delete .*\.generate-done"):
        librivad.fetch_librivad()
    assert not (raw.raw_dir("librivad") / "manifest.json").exists()


def test_a_short_split_fails_the_medium_fetch_and_writes_no_manifest(monkeypatch):
    _librivad_stub(monkeypatch, labels=True)  # every split gets one wav
    short = {**FAKE_COUNTS["medium"], "LibriSpeech/train-clean-100": 2}
    monkeypatch.setattr(librivad, "LIBRIVAD_COUNTS", {**FAKE_COUNTS, "medium": short})
    with pytest.raises(RuntimeError, match=r"LibriSpeech/train-clean-100: 1 of 2.*delete .*\.generate-done"):
        librivad.fetch_librivad()
    assert not (raw.raw_dir("librivad") / "manifest.json").exists()


def test_a_short_split_fails_the_small_fetch_and_writes_no_manifest(monkeypatch):
    _librivad_stub(monkeypatch, labels=True)
    librivad.fetch_librivad()
    short = {**FAKE_COUNTS["small"], "LibriSpeechConcat/test-clean": 2}
    monkeypatch.setattr(librivad, "LIBRIVAD_COUNTS", {**FAKE_COUNTS, "small": short})
    small = raw.raw_dir("librivad-small")
    monkeypatch.setattr(librivad.subprocess, "run", lambda *_, **__: _make_wavs(small / "generated"))
    with pytest.raises(RuntimeError, match=r"LibriSpeechConcat/test-clean: 1 of 2"):
        librivad.fetch_librivad_small()
    assert not (small / "manifest.json").exists()


@pytest.mark.parametrize(
    ("counts", "message"),
    [
        pytest.param({"a/x": 1, "a/y": 2}, None, id="equal"),
        pytest.param({"a/x": 1, "a/y": 2, "a/z": 0}, None, id="an-extra-empty-split"),
        pytest.param({"a/x": 1, "a/y": 1}, "a/y: 1 of 2", id="short"),
        pytest.param({"a/x": 1}, "a/y: 0 of 2", id="missing"),
        pytest.param({"a/x": 1, "a/y": 2, "a/z": 3}, "a/z: 3 of 0", id="unexpected"),
        pytest.param({"a/x": 2, "a/y": 2}, "a/x: 2 of 1", id="too-many"),
    ],
)
def test_check_counts_wants_the_pinned_count_in_every_split(tmp_path, counts, message):
    if message is None:
        librivad.check_counts(counts, {"a/x": 1, "a/y": 2}, tmp_path)
    else:
        with pytest.raises(RuntimeError, match=message):
            librivad.check_counts(counts, {"a/x": 1, "a/y": 2}, tmp_path)


def test_fetch_librivad_raises_without_labels_before_generating(monkeypatch):
    _, scripts = _librivad_stub(monkeypatch, labels=False)
    monkeypatch.setattr(librivad.subprocess, "run", lambda cmd, **_: scripts.append(cmd[cmd.index("python") + 1]))
    with pytest.raises(RuntimeError, match="Labels"):
        librivad.fetch_librivad()
    assert "create_LibriVAD.py" not in scripts


@pytest.fixture
def fake_upstream(monkeypatch):
    """The fetched `librivad` and `librispeech` with stand-in upstream scripts, run by this Python instead of uv."""
    make_upstream()
    monkeypatch.setattr(librivad, "librivad_uv_cmd", lambda *args: [sys.executable, *args])


@pytest.mark.parametrize(
    ("name", "damage"),
    [
        pytest.param("librivad", None, id="librivad-missing"),
        pytest.param("librispeech", None, id="librispeech-missing"),
        pytest.param("librispeech", "{", id="librispeech-unparsable"),
    ],
)
def test_val_refuses_a_missing_or_unparsable_manifest(fake_upstream, name, damage):
    manifest = raw.raw_dir(name) / "manifest.json"
    if damage is None:
        manifest.unlink()
    else:
        manifest.write_text(damage)
    with pytest.raises(RuntimeError, match=f"just fetch {name}"):
        librivad.fetch_librivad_val()
    assert not raw.raw_dir("librivad-val").exists()


def test_val_never_touches_the_librivad_manifest_tree(fake_upstream):
    names = ("librivad", "librispeech")
    before = [tree_digest(raw.raw_dir(name)) for name in names]
    librivad.fetch_librivad_val()
    assert [tree_digest(raw.raw_dir(name)) for name in names] == before


def test_val_counts_are_recorded(fake_upstream):
    librivad.fetch_librivad_val()
    m = clean_run("librivad-val")  # the working copy is gone
    assert m["counts"] == {"LibriSpeech/dev-clean": 6 * 4, "LibriSpeechConcat/dev-clean": 3 * 4}
    assert m["splits"] == ["dev-clean"]
    assert m["labels_dir"] == "labels"
    assert [s["url"] for s in m["sources"]][1:] == ["https://openslr.example/dev-clean.tar.gz"]


def test_val_replaces_what_a_killed_run_left(fake_upstream):
    out = raw.raw_dir("librivad-val")
    for stale in (out / "generated/old.wav", out / "labels/old.npy", out / ".work/old.wav"):
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.touch()
    librivad.fetch_librivad_val()
    assert not list(out.rglob("old.*"))


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes a read-only directory")
def test_val_stops_when_a_stale_tree_cannot_be_removed_instead_of_moving_into_it(fake_upstream):
    out = raw.raw_dir("librivad-val")
    stale = out / "generated/sub/old.wav"
    stale.parent.mkdir(parents=True)
    stale.touch()
    stale.parent.chmod(0o500)  # its file cannot be unlinked, like a busy file on the share
    try:
        with pytest.raises(PermissionError):
            librivad.fetch_librivad_val()
        assert not (out / "generated/generated").exists()
    finally:
        stale.parent.chmod(0o700)


def test_val_works_in_a_local_temporary_directory_that_goes_even_on_failure(fake_upstream, monkeypatch):
    # Symlinks cannot be read back on the SMB share, so the working copy must not be under the data directory.
    cwds: list[Path] = []
    run = subprocess.run

    def recording_run(cmd, **kw):
        cwds.append(kw["cwd"])
        return run(cmd, **kw)

    monkeypatch.setattr(librivad.subprocess, "run", recording_run)
    librivad.fetch_librivad_val()
    assert len(set(cwds)) == 1
    work = cwds[0]
    assert work.name.startswith("openvad-librivad-val-")
    assert raw.data_dir() not in work.parents
    assert not work.exists()
    (raw.raw_dir("librivad-val") / "manifest.json").unlink()
    monkeypatch.setenv(FAIL_PAIR_ENV, "1-2-0000")
    with pytest.raises(subprocess.CalledProcessError):
        librivad.fetch_librivad_val()
    assert not cwds[-1].exists()


def test_val_move_that_fails_leaves_no_manifest_and_the_next_run_cleans_up(fake_upstream, monkeypatch):
    out = raw.raw_dir("librivad-val")
    move = shutil.move
    moves = []

    def failing_move(src, dst):
        moves.append(dst)
        if len(moves) == 2:
            raise OSError("share gone")
        return move(src, dst)

    monkeypatch.setattr(librivad.shutil, "move", failing_move)
    with pytest.raises(OSError, match="share gone"):
        librivad.fetch_librivad_val()
    assert raw.read_manifest(out) is None
    assert (out / "generated").is_dir()  # the partial result stays until the next run
    monkeypatch.setattr(librivad.shutil, "move", move)
    librivad.fetch_librivad_val()
    assert raw.is_complete(out)
    assert (raw.read_manifest(out) or {})["counts"] == {
        "LibriSpeech/dev-clean": 24,
        "LibriSpeechConcat/dev-clean": 12,
    }


def _fails_with(capfd, message: str) -> None:
    """The run stops on a guard of the upstream script (its `SystemExit` text goes to stderr) and leaves no manifest."""
    with pytest.raises(subprocess.CalledProcessError):
        librivad.fetch_librivad_val()
    assert message in capfd.readouterr().err
    assert raw.read_manifest(raw.raw_dir("librivad-val")) is None


# Upstream prints a failed conversion, pair or missing alignment and goes on, so each is checked by a guard.
def test_val_stops_when_upstream_loses_a_conversion(fake_upstream, capfd):
    next(raw.raw_dir("librispeech").rglob("*.flac")).write_text("not a number")
    _fails_with(capfd, "5 wav files for 6 flac files")


def test_val_stops_when_upstream_loses_a_concatenated_pair(fake_upstream, monkeypatch, capfd):
    monkeypatch.setenv(FAIL_PAIR_ENV, "1-2-0000")
    _fails_with(capfd, "2 concatenated wav files for 6 utterances, expected 3")


def test_val_stops_when_upstream_loses_a_label(fake_upstream, capfd):
    grid = "Files/Forced_alignments/librispeech_alignments/dev-clean/2/2/2-2-0000.TextGrid"
    (raw.raw_dir("librivad") / "repo" / grid).unlink()
    _fails_with(capfd, "LibriSpeech: 5 labels for 6 wav files")


def test_val_stops_when_the_generator_writes_nothing(fake_upstream):
    (raw.raw_dir("librivad") / "repo/create_LibriVAD.py").write_text("")
    with pytest.raises(RuntimeError, match=r"LibriSpeech/dev-clean: 0 of 24; LibriSpeechConcat/dev-clean: 0 of 12"):
        librivad.fetch_librivad_val()
    assert raw.read_manifest(raw.raw_dir("librivad-val")) is None


def test_val_stops_when_a_split_is_short_of_its_pinned_count_and_moves_nothing(fake_upstream, monkeypatch):
    short = {"LibriSpeech/dev-clean": 25, "LibriSpeechConcat/dev-clean": 12}
    monkeypatch.setattr(librivad, "LIBRIVAD_COUNTS", {**FAKE_COUNTS, "val": short})
    with pytest.raises(RuntimeError, match=r"LibriSpeech/dev-clean: 24 of 25"):
        librivad.fetch_librivad_val()
    out = raw.raw_dir("librivad-val")
    assert raw.read_manifest(out) is None
    assert not (out / "generated").exists()


def test_val_refuses_a_librivad_setup_without_the_silence_file(fake_upstream):
    (raw.raw_dir("librivad") / "repo/Files/Datasets/LibriSpeech/train100_silence.wav").unlink()
    with pytest.raises(RuntimeError, match=r"train100_silence\.wav is missing"):
        librivad.fetch_librivad_val()
    assert not raw.raw_dir("librivad-val").exists()


@pytest.mark.parametrize("dev_clean_entries", [0, 2], ids=["none", "two"])
def test_val_refuses_before_generating_when_the_librispeech_manifest_lacks_one_dev_clean_source(
    fake_upstream, monkeypatch, dev_clean_entries
):
    root = raw.raw_dir("librispeech")
    m = raw.read_manifest(root)
    assert m is not None
    other = [s for s in m["sources"] if not s["url"].endswith("/dev-clean.tar.gz")]
    raw.write_manifest(root, {**m, "sources": other + [{"url": "https://x/dev-clean.tar.gz"}] * dev_clean_entries})
    monkeypatch.setattr(librivad.subprocess, "run", lambda *_, **__: pytest.fail("must not generate"))
    with pytest.raises(RuntimeError, match=f"lists {dev_clean_entries} sources for dev-clean"):
        librivad.fetch_librivad_val()
    assert not raw.raw_dir("librivad-val").exists()


def test_val_output_is_what_the_librivad_adapter_reads(fake_upstream):
    librivad.fetch_librivad_val()
    tree = raw.raw_dir("librivad")
    report: dict = {}
    found = list(librivad_source.clips(tree, report=report))
    wavs = sorted(raw.raw_dir("librivad-val").glob("generated/*/dev-clean/*/*/*.wav"))
    assert len(wavs) == 36
    # The pairs across chapters or speakers have a label too short for their wav, as upstream writes them: the
    # adapter drops them and counts them. Every other wav gives a clip.
    assert report["label_length_mismatch"] == {"validation": SHORT_LABEL_WAVS}
    kept = {c.path for c in found}
    dropped = {w.relative_to(raw.data_dir()).as_posix() for w in wavs} - kept
    assert len(dropped) == SHORT_LABEL_WAVS
    assert {Path(p).name for p in dropped} == {"1-2-0000_+_2-1-0000.wav", "2-1-0001_+_2-0000.wav"}
    assert {c.split for c in found} == {"validation"}
    timings = list(librivad_source.timings(tree, found))
    assert len(timings) == len(found) == 36 - SHORT_LABEL_WAVS
    assert all(t.kind == "frame" and t.speech_ms for t in timings)
