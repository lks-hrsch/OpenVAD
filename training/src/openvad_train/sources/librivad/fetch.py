# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""LibriVAD medium, generated locally by the upstream scripts at a pinned revision."""

import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from openvad_train.raw import (
    download,
    hf_hash,
    hf_source,
    hf_tree,
    is_complete,
    raw_dir,
    read_manifest,
    write_manifest,
)


LIBRIVAD_REPO = "LibriVAD/LibriVAD"
LIBRIVAD_REV = "bc641946f7df3a9515eb87d4ea194374f03a2dd3"
# Upstream converts only these two LibriSpeech splits to wav (Scripts/create_LibriSpeech_wav.py),
# so the unmodified generator writes no val split from dev-clean at this revision; `fetch_librivad_val` does.
LIBRIVAD_SPLITS = ("train-clean-100", "test-clean")
LIBRIVAD_ZIPS = ("Files/Noises.zip", "Files/Forced_alignments.zip")
# The wavs of a complete generation per `<dataset>/<split>`, as the manifests of the first runs recorded them
# (medium 2026-11-01, small 2026-11-03, val 2026-11-08). Upstream prints a failure and goes on, so a short split
# would otherwise be taken for the whole set; any other count fails, as a changed upstream would give one.
LIBRIVAD_COUNTS = {
    "medium": {
        "LibriSpeech/train-clean-100": 154_116,
        "LibriSpeech/test-clean": 14_148,
        "LibriSpeechConcat/train-clean-100": 77_058,
        "LibriSpeechConcat/test-clean": 7_074,
    },
    "small": {
        "LibriSpeech/train-clean-100": 15_444,
        "LibriSpeech/test-clean": 1_458,
        "LibriSpeechConcat/train-clean-100": 7_722,
        "LibriSpeechConcat/test-clean": 756,
    },
    "val": {"LibriSpeech/dev-clean": 14_634, "LibriSpeechConcat/dev-clean": 7_344},
}


def librivad_files(tree: list[dict]) -> list[str]:
    """Upstream files to fetch: no evaluation models, and the zips are handled apart."""
    paths = (e["path"] for e in tree if e["type"] == "file")
    return sorted(
        p for p in paths if not p.startswith("Eval-ViT-MFCC/") and not (p.startswith("Files/") and p.endswith(".zip"))
    )


def librivad_uv_cmd(*script_args: str) -> list[str]:
    """Run an upstream script in its own environment, so its pins never touch ours."""
    return [
        "uv",
        "run",
        "--no-project",
        "--python",
        "3.12",
        "--with-requirements",
        "requirements.txt",
        "python",
        *script_args,
    ]


def librivad_counts(generated: Path) -> dict[str, int]:
    """Count the generated wav files per `<dataset>/<split folder>`."""
    splits = sorted(p for p in generated.glob("*/*") if p.is_dir())
    return {str(p.relative_to(generated)): sum(1 for _ in p.rglob("*.wav")) for p in splits}


def check_counts(counts: dict[str, int], expected: dict[str, int], generated: Path, hint: str = "") -> None:
    """Fail unless the generation holds exactly the pinned wav count in every split (found of expected in the error)."""
    if Counter(counts) != Counter(expected):
        wrong = sorted(
            f"{split}: {counts.get(split, 0)} of {expected.get(split, 0)}"
            for split in counts.keys() | expected.keys()
            if counts.get(split, 0) != expected.get(split, 0)
        )
        raise RuntimeError(
            f"LibriVAD: the wavs under {generated} are not the pinned set (found of expected): {'; '.join(wrong)}"
            + (f"; {hint}" if hint else "")
        )


def fetch_librivad() -> None:
    out = raw_dir("librivad")
    repo = out / "repo"
    base = f"https://huggingface.co/datasets/{LIBRIVAD_REPO}/resolve/{LIBRIVAD_REV}"
    tree = hf_tree(LIBRIVAD_REPO, LIBRIVAD_REV)
    by_path = {e["path"]: e for e in tree}
    for path in librivad_files(tree):
        download(f"{base}/{path}", repo / path, **hf_hash(by_path[path]))
    sources = [hf_source(base, by_path[p]) for p in (*librivad_files(tree), *LIBRIVAD_ZIPS)]
    files = repo / "Files"
    extracted = {z: files / Path(z).stem for z in LIBRIVAD_ZIPS}
    # Labels/ appears early in create_labels.py, so only our own marker proves a finished setup.
    setup_done = out / ".setup-done"
    if not setup_done.exists():
        # setup.py skips a populated folder and deletes its zip even after a failed extraction,
        # so extract the zips ourselves and mark each one done; setup.py then skips them.
        for zip_path in LIBRIVAD_ZIPS:
            marker = out / f".{Path(zip_path).stem}-extracted"
            archive = repo / zip_path
            if marker.exists():
                archive.unlink(missing_ok=True)  # left behind by a crash after the marker
                continue
            download(f"{base}/{zip_path}", archive, **hf_hash(by_path[zip_path]))
            with zipfile.ZipFile(archive) as z:
                z.extractall(extracted[zip_path])
            marker.touch()
            archive.unlink()
        subprocess.run(librivad_uv_cmd("setup.py", "EU"), cwd=repo, check=True)
        setup_done.touch()
    labels = sorted(p for p in files.glob("**/Labels") if p.is_dir())
    if not labels:
        raise RuntimeError(f"LibriVAD: no Labels directory under {files} after setup.py")
    generated = out / "generated"
    counts = _generate(repo, out, generated, "medium")
    info = {
        "dataset": "librivad",
        "licence": "CC BY-NC-SA 4.0",
        "use": "the train split is a pool source, reaching training through the OpenVAD tiers (ADR 0028, ADR 0029, "
        "ADR 0024); "
        "the test split is a benchmark, never trained on (ADR 0020)",
        "revision": LIBRIVAD_REV,
        "sources": sources,
        "size": "medium",
        "splits": list(LIBRIVAD_SPLITS),
        "labels_dir": labels[0].relative_to(out).as_posix(),
        "counts": counts,
    }
    write_manifest(out, info)
    # The markers guard a long setup and generation, so they stay until the manifest exists.
    for stem in (*(Path(z).stem + "-extracted" for z in LIBRIVAD_ZIPS), "setup-done", "generate-done"):
        (out / f".{stem}").unlink(missing_ok=True)


def _generate(repo: Path, out: Path, generated: Path, size: str) -> dict[str, int]:
    """Run the upstream generator once and check that every split has its pinned count of wav files."""
    # Upstream cannot resume, so a run without this marker regenerates the whole set.
    generate_done = out / ".generate-done"
    if not generate_done.exists():
        cmd = librivad_uv_cmd("create_LibriVAD.py", size, "--save_dir", str(generated))
        subprocess.run(cmd, cwd=repo, check=True)
        generate_done.touch()
    counts = librivad_counts(generated)
    check_counts(counts, LIBRIVAD_COUNTS[size], generated, f"delete {generate_done} to regenerate")
    return counts


def fetch_librivad_small() -> None:
    """LibriVAD `small`, the size the LibriVAD paper reports on, generated from the `librivad` setup. The full build
    does not plan it (ADR 0018); its test split is an independent benchmark row, never trained on (ADR 0020), and its
    train split is unused.
    """
    medium = raw_dir("librivad")
    manifest = read_manifest(medium)
    if manifest is None or not is_complete(medium):
        raise RuntimeError(f"LibriVAD small reuses the setup in {medium}; run `just fetch librivad` first")
    out = raw_dir("librivad-small")
    out.mkdir(parents=True, exist_ok=True)
    counts = _generate(medium / "repo", out, out / "generated", "small")
    info = {
        "dataset": "librivad-small",
        "licence": "CC BY-NC-SA 4.0",
        "use": "not planned by the full build (ADR 0018); its test split is an independent benchmark row, "
        "never trained on (ADR 0020), and its train split is unused",
        "revision": LIBRIVAD_REV,
        # Generated from the medium setup's download, so there is none of its own: the pinned upstream revision.
        "sources": [{"url": f"https://huggingface.co/datasets/{LIBRIVAD_REPO}/tree/{LIBRIVAD_REV}"}],
        "size": "small",
        "splits": list(LIBRIVAD_SPLITS),
        # The labels belong to the clean source files, so the medium setup's labels cover small too.
        "labels_dir": f"../librivad/{manifest['labels_dir']}",
        "counts": counts,
    }
    write_manifest(out, info)
    (out / ".generate-done").unlink(missing_ok=True)


# Upstream converts and concatenates only train-clean-100 and test-clean (create_LibriSpeech_wav.py:81 lists the
# splits, create_LibriSpeechConcat.py:204 has the dev-clean call commented out), so this calls its functions on
# dev-clean alone. Paths stay relative to the working copy because upstream finds the label folder by the first
# `LibriSpeech` in a path.
# The label of a concatenated pair `A_+_B` sits in the folder of B, and create_labels.py looks for A there too, so a
# pair across chapters or speakers gets a label too short for its wav. That is kept, so validation matches train and
# test: the adapter drops those clips and counts them under `label_length_mismatch`.
# The conversion and the pair writer print a failure and go on, so the counts are checked here.
LIBRIVAD_VAL_SCRIPT = """
import sys
from pathlib import Path

from Scripts import create_LibriSpeech_wav, create_LibriSpeechConcat, create_labels

flac_root = Path(sys.argv[1])
datasets = Path("Files/Datasets")
flacs = sorted((flac_root / "dev-clean").rglob("*.flac"))
create_LibriSpeech_wav.process_files_in_parallel(flacs, flac_root, datasets / "LibriSpeech")
plain = sorted((datasets / "LibriSpeech/dev-clean").rglob("*.wav"))
if len(plain) != len(flacs):
    raise SystemExit(f"{len(plain)} wav files for {len(flacs)} flac files")
silence = datasets / "LibriSpeech/train100_silence.wav"
create_LibriSpeechConcat.create_LibriSpeechConcat([str(p) for p in plain], silence)
# Upstream drops the last utterance of an odd list and writes one file per pair.
pairs = len(list((datasets / "LibriSpeechConcat/dev-clean").rglob("*.wav")))
if pairs != len(plain) // 2:
    raise SystemExit(f"{pairs} concatenated wav files for {len(plain)} utterances, expected {len(plain) // 2}")
for dataset in ("LibriSpeech", "LibriSpeechConcat"):
    wavs = sorted((datasets / dataset / "dev-clean").rglob("*.wav"))
    for wav in wavs:
        create_labels.create_label_for_file(str(wav), "Files/Forced_alignments/librispeech_alignments")
    labels = list(Path("Files/Labels", dataset, "dev-clean").rglob("*.npy"))
    if not wavs or len(labels) != len(wavs):
        raise SystemExit(f"{dataset}: {len(labels)} labels for {len(wavs)} wav files")
"""


def fetch_librivad_val() -> None:
    """LibriVAD `medium` validation split from LibriSpeech `dev-clean`, which upstream does not ship.

    Runs upstream's own steps in a working copy of its scripts in a local temporary directory (the share cannot read
    back a symlink), so the `librivad` tree and its manifest stay as they are (the noises, alignments and silence are
    linked, never written), then moves the generated audio and the labels into `librivad-val/` in the layout of
    `generated/` and `Files/Labels` there. The manifest is written last, so a failed move leaves none.
    """
    medium, librispeech = raw_dir("librivad"), raw_dir("librispeech")
    for name, root in (("librivad", medium), ("librispeech", librispeech)):
        # A manifest that does not parse reads as `{}`, which is no finished fetch either.
        if not read_manifest(root):
            raise RuntimeError(f"LibriVAD val reads the {name} fetch in {root}; run `just fetch {name}` first")
    # Resolved before the hours of generation, so a manifest without it cannot end in a tree without a manifest.
    sources = (read_manifest(librispeech) or {}).get("sources", [])
    dev_clean = [s for s in sources if s["url"].endswith("/dev-clean.tar.gz")]
    if len(dev_clean) != 1:
        raise RuntimeError(f"{librispeech / 'manifest.json'} lists {len(dev_clean)} sources for dev-clean, not one")
    repo = medium / "repo"
    silence = repo / "Files/Datasets/LibriSpeech/train100_silence.wav"
    if not silence.exists():
        raise RuntimeError(f"{silence} is missing: the librivad setup is incomplete")
    out = raw_dir("librivad-val")
    # A killed run leaves a partial `generated/` or `labels/` without a manifest; regenerate rather than mix runs.
    # A `.work` here is a leftover: the working copy lives in a local temporary directory, as the share cannot read back
    # symlinks.
    # A tree that cannot be removed (a busy file on the share) stops the run: the move below would land inside it.
    for stale in (out / ".work", out / "generated", out / "labels"):
        if stale.exists():
            shutil.rmtree(stale)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="openvad-librivad-val-", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        shutil.copytree(repo / "Scripts", work / "Scripts", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("create_LibriVAD.py", "requirements.txt"):
            shutil.copy2(repo / name, work / name)
        (work / "Files/Datasets/LibriSpeech").mkdir(parents=True)
        (work / "Files/Datasets/LibriSpeech/train100_silence.wav").symlink_to(silence)
        for name in ("Noises", "Forced_alignments"):
            (work / "Files" / name).symlink_to(repo / "Files" / name)
        subprocess.run(
            librivad_uv_cmd("-c", LIBRIVAD_VAL_SCRIPT, str(librispeech / "LibriSpeech")), cwd=work, check=True
        )
        # The unmodified generator also loops over train and test, which have no wav files in the working copy.
        subprocess.run(librivad_uv_cmd("create_LibriVAD.py", "medium", "--save_dir", "generated"), cwd=work, check=True)
        counts = librivad_counts(work / "generated")
        check_counts(counts, LIBRIVAD_COUNTS["val"], work / "generated")
        shutil.move(work / "generated", out / "generated")
        shutil.move(work / "Files/Labels", out / "labels")
    info = {
        "dataset": "librivad-val",
        "licence": "CC BY-NC-SA 4.0",
        "use": "validation only, never trained on (ADR 0018, ADR 0024); the train and test splits are in librivad",
        "revision": LIBRIVAD_REV,
        # Generated from the librivad setup's scripts, noises and alignments and the librispeech fetch's dev-clean.
        "sources": [{"url": f"https://huggingface.co/datasets/{LIBRIVAD_REPO}/tree/{LIBRIVAD_REV}"}, *dev_clean],
        "size": "medium",
        "splits": ["dev-clean"],
        "labels_dir": "labels",
        "counts": counts,
    }
    write_manifest(out, info)
