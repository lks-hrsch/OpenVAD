# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The release of the alignment timings (ADR 0024 decision 7): which tables `plan` may read, frozen by SHA-256.

Once the full alignment is complete, the timing tables of the MFA sources go to a Hugging Face dataset repository, and
`plan` must plan from exactly those. The release is `work/<build>/words/release.json`: every released file as a path
relative to `words/` and its SHA-256, plus the *release hash*, the SHA-256 of that list written as `sha256sum` prints it
(`<hash>  <path>` per line, sorted by path), so anyone can check it without this code. The released files per MFA source
are the word tables `<language>/<batch>.parquet`, the drop tables `<language>/dropped/<batch>.parquet`,
`<language>/rules.json`, `<language>/state.json` and the source's `manifest.json`. `dropped.parquet` (derived from the
drop tables and rewritten by every align run), `align-timing.json`, `calibration.json` and `lexicon.dict` are not
released.

`write_release` (the stage `align-release`) writes the file from the current tables and changes no table. A full
configuration then names the hash in `BuildConfig.alignment_release`, and `check_release` (called by `plan`) refuses any
table that is not exactly the released one. A configuration without a hash enforces no release: it records the digest of
what it read and only checks that the tables did not change while it planned.
"""

import argparse
import hashlib
import json
import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

from openvad_train.dataset.align import _dropped_files, _index_languages
from openvad_train.dataset.config import CONFIGS, BuildConfig, work_dir
from openvad_train.dataset.index import SOURCES
from openvad_train.raw import cache_dir, file_hash, read_manifest, try_share_lock, write_json_atomic


log = logging.getLogger(__name__)

RELEASE_FILE = "release.json"
# The tables sit on a slow share, hundreds to thousands of files: a few streams at a time, as `parquet_io` reads them.
_HASHES_IN_FLIGHT = 8
_LISTED = 10  # offenders named in an error before "and N more"


class ReleaseError(RuntimeError):
    """The tables are not in the state a release (or a release check) needs."""


def release_digest(files: Mapping[str, str]) -> str:
    """The release hash of `files` (path to SHA-256): the SHA-256 of their `sha256sum` listing sorted by path."""
    return hashlib.sha256("".join(f"{h}  {p}\n" for p, h in sorted(files.items())).encode()).hexdigest()


def mfa_sources(cfg: BuildConfig) -> list[str]:
    """The sources of `cfg` whose timings come from MFA and so are released."""
    return [name for name in cfg.sources if SOURCES[name].MFA_ALIGNED]


def released_files(words: Path, sources: Iterable[str]) -> list[str]:
    """The released files that `sources` have under `words`, as sorted paths relative to it. A drop table counts like
    `plan` counts it: with the words table of its batch; one without belongs to a batch a kill cut short.
    """
    found: list[Path] = []
    for source in sources:
        base = words / source
        found += [base / "manifest.json"] if (base / "manifest.json").is_file() else []
        found += base.glob("*/*.parquet")
        found += _dropped_files(words.parent, source)
        found += base.glob("*/rules.json")
        found += base.glob("*/state.json")
    return sorted(p.relative_to(words).as_posix() for p in found)


def hash_files(words: Path, paths: Iterable[str]) -> dict[str, str]:
    """The SHA-256 of each of `paths` under `words`, streamed, with at most `_HASHES_IN_FLIGHT` files read at once."""
    paths = list(paths)
    with ThreadPoolExecutor(_HASHES_IN_FLIGHT) as pool:
        return dict(zip(paths, pool.map(lambda p: file_hash(words / p, "sha256"), paths), strict=True))


def unjudged_languages(base: Path, manifest: Mapping, held_out: Collection[str]) -> list[str]:
    """The languages under `words/<source>` (`base`) that have begun, with a table or a `state.json`, and that the
    align manifest does not judge: a run may still be aligning them, or the manifest was written before the merge
    protected them. A held-out language is judged by no run.
    """
    return sorted(
        d.name
        for d in base.iterdir()
        if d.is_dir()
        and d.name not in manifest["languages"]
        and d.name not in held_out
        and (any(d.glob("*.parquet")) or (d / "state.json").is_file())
    )


def unaligned_languages(index_languages: Iterable[str], manifest: Mapping, held_out: Collection[str]) -> list[str]:
    """The languages of a source's index that the align manifest does not judge and that are not held out. `plan` and
    `align-release` refuse a source that has one.
    """
    judged = set(manifest["languages"]) | set(held_out)
    return sorted(set(index_languages) - judged)


def _some(paths: Sequence[str], what: str) -> str:
    shown = ", ".join(paths[:_LISTED]) + (f" and {len(paths) - _LISTED} more" if len(paths) > _LISTED else "")
    return f"{len(paths)} file{'s' * (len(paths) != 1)} {what}: {shown}"


def _held_locks(cfg: BuildConfig) -> list[str]:
    """The align locks of this build that a live process holds; a stale one is taken over and released."""
    held = []
    for path in sorted(cache_dir().glob(f"align-{cfg.name}-*.fetching")):
        lock, holder = try_share_lock(path.name.removesuffix(".fetching"))
        if holder is None:
            lock.unlink(missing_ok=True)
        else:
            held.append(f"{lock.name} ({holder})")
    return held


def _check_finished(cfg: BuildConfig, source: str) -> None:
    """Refuse a source whose alignment is not complete as far as the files say."""
    words = work_dir(cfg) / "words"
    manifest = read_manifest(words / source)
    if not manifest or "languages" not in manifest:
        raise ReleaseError(f"{source} has no align manifest under words/{source}: run the align stage first")
    if unjudged := unjudged_languages(words / source, manifest, cfg.held_for(source)):
        raise ReleaseError(
            f"{source} has words tables for {unjudged} that the align manifest does not judge: let the align run "
            "that holds them finish, or run align for them"
        )
    if not any((words / source).glob("*/*.parquet")):
        raise ReleaseError(f"{source} has no words tables under words/{source}: run the align stage first")
    if unknown := unaligned_languages(_index_languages(work_dir(cfg), source), manifest, cfg.held_for(source)):
        raise ReleaseError(
            f"{source}: the index has {unknown}, neither judged by the align manifest nor held out: align them first"
        )


def _unfinished(words: Path, source: str, held_out: Collection[str] = ()) -> list[str]:
    """The languages of `source` that are not finished: each batch of their `state.json` needs a words table once
    `rules.json` exists, because a manifest entry only says that some run judged the language, not that its batches
    all ran. Without `rules.json` the language did not calibrate and has no batch. A held-out language is not counted.
    """
    found = []
    folders = sorted(d for d in (words / source).iterdir() if d.name not in held_out and (d / "rules.json").is_file())
    for folder in folders:
        try:
            batches = json.loads((folder / "state.json").read_text())["batches"]
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ReleaseError(f"{folder / 'state.json'} is unreadable: {error!r}") from error
        absent = [f"{i:05d}" for i in range(len(batches)) if not (folder / f"{i:05d}.parquet").is_file()]
        if absent:
            found.append(f"{source}/{folder.name}: {len(absent)} of {len(batches)} batches, first {absent[0]}")
    return found


def write_release(cfg: BuildConfig) -> str:
    """Write `words/release.json` from the current tables of every MFA source of `cfg` and return the release hash.
    It changes no table. It refuses while an align lock of the build is held or a source's alignment is incomplete,
    and, when `cfg` already names a release, tables that do not hash to it.

    shortcut: nothing stops an align run from starting while the hashes are taken; the lock check is a snapshot.
    Upgrade to holding the per-source align locks if a release is ever written beside live lanes.
    """
    words = work_dir(cfg) / "words"
    if held := _held_locks(cfg):
        raise ReleaseError(f"align is still running, so the tables are not final; held: {'; '.join(held)}")
    sources = mfa_sources(cfg)
    for source in sources:
        _check_finished(cfg, source)
    paths = released_files(words, sources)
    # Conservative: a language that left the hold keeps its tables, which would be released and then required.
    parts = (p.split("/") for p in paths)
    if left := sorted({f"{s}/{lang}" for s, lang, *rest in parts if rest and lang in cfg.held_for(s)}):
        raise ReleaseError(
            f"tables of held-out languages would be released and then required by `plan`: {', '.join(left)}; "
            "delete them or take the language out of the hold"
        )
    if unfinished := [line for source in sources for line in _unfinished(words, source)]:
        raise ReleaseError(f"alignment is not finished: {'; '.join(unfinished)}")
    log.info("hashing %d files of %s", len(paths), ", ".join(sources))
    files = hash_files(words, paths)
    digest = release_digest(files)
    if cfg.alignment_release is not None and digest != cfg.alignment_release:
        raise ReleaseError(
            f"the tables hash to release {digest}, but the configuration expects {cfg.alignment_release}: they "
            "changed since the release, or the release is another one; release.json is left as it was"
        )
    write_json_atomic(words / RELEASE_FILE, {"stage": "align-release", "release_sha256": digest, "files": files})
    return digest


def _released(words: Path, expected: str) -> dict[str, str]:
    """The file list of `release.json`, once its digest is the configured release hash."""
    path = words / RELEASE_FILE
    if not path.is_file():
        raise ReleaseError(f"{path} is missing: place the release.json of the published release there")
    try:
        files = json.loads(path.read_text())["files"]
        got = release_digest(files)
    except (KeyError, TypeError, AttributeError, ValueError) as error:  # JSONDecodeError is a ValueError
        raise ReleaseError(f"{path} is not a release file: {error!r}") from error
    if got != expected:
        raise ReleaseError(f"{path} lists release {got}, the configuration expects {expected}")
    return files


def release_stamp(cfg: BuildConfig, sources: Sequence[str]) -> dict[str, tuple[int, int]]:
    """The size and modification time of every released file of `sources` that is on disk now."""
    words = work_dir(cfg) / "words"
    stamp = {}
    for path in released_files(words, sources):
        with suppress(FileNotFoundError):  # removed since it was listed: the stamp lacks it
            stat = (words / path).stat()
            stamp[path] = (stat.st_size, stat.st_mtime_ns)
    return stamp


def assert_unchanged(cfg: BuildConfig, sources: Sequence[str], before: Mapping[str, tuple[int, int]]) -> None:
    """Refuse when a released file of `sources` was added, removed or rewritten since `before` (a `release_stamp`).
    `plan` hashes the tables first and reads them later, so a lane that writes in between would make the hash and
    the plan describe different tables.

    shortcut: size and modification time, not content; a rewrite that keeps both goes unnoticed. Hash again if a
    share ever keeps mtimes across rewrites.
    """
    after = release_stamp(cfg, sources)
    if changed := sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p)):
        raise ReleaseError(f"{_some(changed, 'changed while `plan` ran')}: its result would not be the tables hashed")


def check_release(cfg: BuildConfig, sources: Sequence[str]) -> dict:
    """What `plan` records of the tables it reads, from `sources` (the MFA ones of the build, whichever sources the
    run plans). With a release named in `cfg`, every file of those sources must be exactly the released one: no
    changed, missing or extra file, or this raises `ReleaseError` before anything is planned. Without one nothing is
    enforced and the record says so.

    shortcut: every table is read whole here once more, besides the reads of `plan` itself (`plan` guards against a
    rewrite between this check and its read with `release_stamp` and `assert_unchanged`). Hash the bytes `plan` reads
    (`parquet_io`) if the share makes the extra pass too slow.
    """
    words = work_dir(cfg) / "words"
    on_disk = released_files(words, sources)
    expected = cfg.alignment_release
    listed: dict[str, str] = {}
    if expected is not None:
        listed = {p: h for p, h in _released(words, expected).items() if p.split("/", 1)[0] in sources}
        problems = []
        if missing := sorted(listed.keys() - on_disk):
            problems.append(_some(missing, "missing"))
        if extra := sorted(set(on_disk) - listed.keys()):
            problems.append(_some(extra, "not in the release"))
        if problems:  # before the hashing, which reads every table
            raise ReleaseError(f"{'; '.join(problems)}: `plan` reads only the released tables")
    log.info("hashing %d files of %s", len(on_disk), ", ".join(sources))
    hashes = hash_files(words, on_disk)
    if expected is not None and (changed := sorted(p for p, h in hashes.items() if h != listed[p])):
        raise ReleaseError(f"{_some(changed, 'changed since the release')}: `plan` reads only the released tables")
    return {
        "enforced": expected is not None,
        "release_sha256": expected,
        "read_sha256": release_digest(hashes),
        "sources": list(sources),
        "files": len(hashes),
    }


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset align-release", description=__doc__)
    # The slice has no MFA source.
    parser.add_argument("--config", choices=("full",), required=True)
    ns = parser.parse_args(args)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        print(write_release(CONFIGS[ns.config]))
    except ReleaseError as error:
        raise SystemExit(str(error)) from error
