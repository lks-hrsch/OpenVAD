# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Paths, resumable downloads and manifests shared by the dataset fetchers."""

import concurrent.futures
import datetime
import gzip
import hashlib
import json
import os
import re
import signal
import socket
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from contextlib import suppress
from pathlib import Path
from typing import TypedDict


CHUNK = 1 << 20
MANIFEST = "manifest.json"
# Directory under datasets/raw where it differs from the fetcher name.
RAW_NAMES = {"alignments": "librispeech-alignments", "ava": "ava-speech"}
# These resume by "the file exists", so deleting only the manifest would write a fresh one over damaged audio.
RESUME_BY_EXISTENCE = {"ava", "picovoice"}
TIMEOUT_S = 60
# Range downloads: some mirrors cap each connection (S3 0.55 MB/s), not the line.
PIECE = 64 * CHUNK
RANGE_JOBS = 8
PIECE_TRIES = 3
PIECE_BACKOFF_S = 5  # doubles per retry


class _DropAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    # urllib copies request headers onto a redirect, which would send a bearer token to the CDN host.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_parts, new_parts = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(new.full_url)
            # A plain-http hop on the same host would send the token in clear text.
            if new_parts.netloc != old_parts.netloc or new_parts.scheme != "https":
                new.remove_header("Authorization")
        return new


urllib.request.install_opener(urllib.request.build_opener(_DropAuthOnCrossHostRedirect))


def redact(url: str) -> str:
    """The URL without its query string, which may hold a signature."""
    return url.split("?", 1)[0]


def tar_filter(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo:
    # No mtime: setting it costs one SMB flush (about 127 ms) per extracted file on the share.
    return tarfile.data_filter(member, path).replace(mtime=None, deep=False)  # pyright: ignore[reportArgumentType]


def check_archive_end(tar: tarfile.TarFile, archive: Path) -> None:
    """Fail if an extracted archive is damaged or ended early; `tarfile` checks neither on its own.

    A gzip archive is read to its end, which makes `gzip` check the CRC and length. A plain tar stops silently at
    a zero block, so more than the end blocks and record padding left after it means a hole; the 20480-byte limit
    is two records of 10240 bytes, the record size of Python's `tarfile` and GNU tar by default.
    This finds an early end and a hole at a member boundary, not a hole inside a member's data.
    """
    if isinstance(tar.fileobj, gzip.GzipFile):
        try:
            while tar.fileobj.read(CHUNK):
                pass
        except (gzip.BadGzipFile, EOFError, zlib.error) as e:
            raise RuntimeError(f"{archive}: {e}; delete it to refetch") from e
    elif (size := archive.stat().st_size) - tar.offset > 20480:
        raise RuntimeError(f"{archive}: the tar ends at byte {tar.offset} of {size}; delete it to refetch")


def data_dir() -> Path:
    return Path(os.environ.get("OPENVAD_DATA_DIR", "data")).absolute()


def raw_dir(name: str) -> Path:
    return data_dir() / "datasets/raw" / name


def cache_dir() -> Path:
    return data_dir() / "cache"


# A same-host lock is stale when its pid belongs to a process that started this long after the lock file was written.
# This compares the clock of this host with the mtime that the share gives the file, so the hosts must keep NTP time:
# a host more than this many seconds ahead of the share could take over a live lock of its own host. The slack also
# covers the whole seconds of the boot time.
STALE_SLACK_S = 60


def _started_after(pid: int, when: float) -> bool:
    """Whether the live process `pid` started more than `STALE_SLACK_S` after `when` (seconds since the epoch). False
    where `/proc` cannot say, so that a lock is then judged by the pid alone.
    """
    try:
        # The fields after the command name, which may hold spaces and brackets: the 22nd of the line is the start.
        ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
        boot = next(
            int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines() if line.startswith("btime")
        )
        return boot + ticks / os.sysconf("SC_CLK_TCK") > when + STALE_SLACK_S
    except (OSError, ValueError, IndexError, StopIteration):
        return False


def _remove_stale_lock(path: Path, seen: str) -> Path | None:
    """Remove the lock `path` judged stale from its content `seen`, unless another run replaced it since; None if
    done, else the guard file that another run holds for this.

    Reading, then unlinking, would let two runs that read the same dead lock both take it: the slower one would delete
    the fresh lock of the faster. So a run first creates the guard `<lock>.takeover` (which only one run can), reads
    the lock again under it and unlinks it only if it still reads `seen`. The lock itself is never moved.
    shortcut: a run killed while it holds the guard blocks every takeover until someone deletes the guard, which the
    held message names; upgrade when the share offers a compare-and-swap.
    """
    guard = path.with_name(f"{path.name}.takeover")
    try:
        os.close(os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return guard
    try:
        with suppress(FileNotFoundError):
            if path.read_text(errors="replace") == seen:
                path.unlink()
    finally:
        guard.unlink(missing_ok=True)
    return None


def try_share_lock(name: str) -> tuple[Path, str | None]:
    """Create the lock file on the share, taking over a stale one, and return its path with None. A lock is stale when
    this host wrote it and its process is gone, or a process that started after the lock was written has its pid
    (a reboot or a container restart reuses pids). A lock held by a live process, by another host or by a file this
    cannot parse is left alone: the path comes back with who holds it (`host <host>, pid <pid>`), so the caller
    decides what a held lock means.
    """
    path = cache_dir() / f"{name}.fetching"
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                text = path.read_text(errors="replace")
                written = path.stat().st_mtime
            except FileNotFoundError:
                continue  # the holder released it just now
            held = re.fullmatch(r"host=(\S+) pid=(\d+)\s*", text)
            # An unparsable file counts as held by another host, so it is never deleted silently.
            host, pid = (held[1], int(held[2])) if held else ("unknown", None)
            if host == socket.gethostname() and pid is not None:
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    alive = False
                except PermissionError:
                    alive = True  # the process exists under another user
                if not alive or _started_after(pid, written):
                    if (guard := _remove_stale_lock(path, text)) is not None:
                        return path, f"host {host}, pid {pid}; a takeover holds {guard}, delete it if none is running"
                    continue
            return path, f"host {host}, pid {pid if pid is not None else 'unknown'}"
        with os.fdopen(fd, "w") as f:
            f.write(f"host={socket.gethostname()} pid={os.getpid()}")
        return path, None


def stop_on_signals() -> None:
    """Make SIGTERM (a shutdown) and SIGHUP (a closed terminal) stop the run as Ctrl+C does, so the `finally` blocks
    release its locks. The first of them ignores both from then on: a systemd scope stop sends SIGTERM and then SIGHUP,
    and a second `KeyboardInterrupt` would cut that cleanup short. A SIGHUP ignored at start (`nohup`) stays ignored.
    For the entry points that fetch or build data (`python -m openvad_train.dataset`, `openvad_train.fetch` and
    `openvad_train.train.cache`); `openvad_train.train.run` finishes its step on a signal and has its own handlers.

    The kernel hands a process signal to any thread that does not block it, such as numpy's BLAS pool, and CPython's C
    handler on that thread only flags the main thread, which sleeps on in a blocking call (a restarted
    `clock_nanosleep`, a lock wait) and never runs `stop`. So the C handler's wakeup byte wakes a daemon thread that
    sends the first stop signal again to the main thread itself.
    """

    def stop(signum: int, frame: object) -> None:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, ignore)
        raise KeyboardInterrupt(signal.Signals(signum).name)

    def ignore(signum: int, frame: object) -> None:
        pass  # not SIG_IGN: a resent signal already pending would make CPython print "ignored due to race condition"

    read, write = os.pipe()
    os.set_blocking(write, False)
    signal.set_wakeup_fd(write, warn_on_full_buffer=False)
    main = threading.main_thread().ident
    assert main is not None

    def resend() -> None:
        while byte := os.read(read, 1):
            if byte[0] in (signal.SIGTERM, signal.SIGHUP):
                signal.pthread_kill(main, byte[0])
                return  # once: the main thread's own handler writes a byte again

    threading.Thread(target=resend, name="stop-signal-resend", daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signal.signal(signal.SIGHUP, stop)


def take_share_lock(name: str) -> Path:
    """`try_share_lock`, but a held lock stops the run."""
    path, holder = try_share_lock(name)
    if holder is not None:
        raise SystemExit(f"{name}: held by {holder}; delete {path} if no process is running there")
    return path


def file_hash(path: Path, algo: str) -> str:
    """The hex digest of `path`; `git-blob` is git's hash of a file, the SHA-1 of `blob <size>\\0` and the bytes."""
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode()) if algo == "git-blob" else hashlib.new(algo)
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def check_hashes(path: Path, md5: str | None, sha256: str | None, git_blob: str | None = None) -> None:
    for algo, expected in (("md5", md5), ("sha256", sha256), ("git-blob", git_blob)):
        if expected is not None and (actual := file_hash(path, algo)) != expected.lower():
            raise ValueError(f"{algo} mismatch for {path.name}: expected {expected}, got {actual}")


def recorded_sha256(path: Path, pins: dict[str, str], name: str) -> str:
    """The SHA-256 for the manifest of the download `path`, which the publisher gives no hash for; `name` is the key
    of its pin. A pinned file was checked against the pin by the download, so the pin comes back. A file with no pin
    yet is the first fetch: its own hash comes back and is printed, to be committed as the pin, which then checks
    every later download (as the pins of `musan` and `rirs` came about).
    """
    if name in pins:
        return pins[name]
    digest = file_hash(path, "sha256")
    print(f"{name}: no pin yet, the first fetch has SHA-256 {digest}; commit it to the pins of the fetcher")
    return digest


def marker_sha256(marker: Path, pins: dict[str, str], name: str) -> str | None:
    """The SHA-256 of an archive that was extracted before this run, from its pin or else from the extraction marker,
    which holds the hash of the first fetch (an empty marker, from older code, holds none). Without it a run resumed
    after a kill would lose a hash that only the output of the killed run shows.
    """
    return pins.get(name) or marker.read_text().strip() or None


def source(url: str, sha256: str | None) -> dict:
    """A manifest `sources` entry, without the SHA-256 where none is known (a tree whose archive is gone, unpinned)."""
    return {"url": url, **({"sha256": sha256} if sha256 else {})}


def download(
    url: str,
    dest: Path,
    *,
    md5: str | None = None,
    sha256: str | None = None,
    git_blob: str | None = None,
    headers: dict[str, str] | None = None,
) -> Path:
    """Download `url` to `dest`, resuming a `.part` file, and verify the given hashes. `git_blob` is the git hash of
    the file, which Hugging Face lists for a file outside LFS.
    """
    if dest.exists():
        try:
            check_hashes(dest, md5, sha256, git_blob)
            return dest
        except ValueError:
            dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={**(headers or {}), **({"Range": f"bytes={have}-"} if have else {})})
    try:
        resp = urllib.request.urlopen(req, timeout=TIMEOUT_S)
    except urllib.error.HTTPError as e:
        if e.code != 416 or not have:
            raise
        # The server has no bytes past the end of the part: it is complete, or stale and restarted.
        # Without a hash, the 416's own size (`bytes */N`) is the only proof; a longer stale part must not pass.
        try:
            if not (md5 or sha256 or git_blob) and e.headers.get("Content-Range") != f"bytes */{have}":
                raise ValueError(f"{part.name} size does not match the server")
            check_hashes(part, md5, sha256, git_blob)
        except ValueError:
            part.unlink()
            return download(url, dest, md5=md5, sha256=sha256, git_blob=git_blob, headers=headers)
        part.rename(dest)
        return dest
    with resp:
        resumed = getattr(resp, "status", 200) == 206
        with part.open("ab" if resumed else "wb") as f:
            while chunk := resp.read(CHUNK):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())  # the rename below must not outlive the bytes
        # http.client returns b"" on a clean server close before Content-Length; keep the part to resume.
        if getattr(resp, "length", None):
            raise ConnectionError(f"{redact(url)}: connection closed with {resp.length} bytes missing; rerun to resume")
    try:
        check_hashes(part, md5, sha256, git_blob)
    except ValueError:
        part.unlink()
        raise
    part.rename(dest)
    return dest


def _fetch_piece(url: str, part: Path, start: int, end: int, headers: dict[str, str] | None = None) -> None:
    for attempt in range(PIECE_TRIES):
        try:
            req = urllib.request.Request(url, headers={**(headers or {}), "Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp, part.open("r+b") as f:
                if resp.status != 206:
                    raise ConnectionError(f"{redact(url)}: server ignored the range request (status {resp.status})")
                f.seek(start)
                while chunk := resp.read(CHUNK):
                    f.write(chunk)
                if f.tell() != end:
                    raise ConnectionError(f"{redact(url)}: piece {start} ended at byte {f.tell()} of {end}")
                # Log a piece only once its bytes are on disk, or a crash leaves zeros that the log calls done.
                f.flush()
                os.fsync(f.fileno())
            return
        except OSError as e:
            # A 401/403 is an expired or revoked link: retrying cannot help, and the caller needs to see it.
            if attempt == PIECE_TRIES - 1 or (isinstance(e, urllib.error.HTTPError) and e.code in (401, 403)):
                raise
            time.sleep(PIECE_BACKOFF_S * 2**attempt)


def download_ranges(
    url: str,
    dest: Path,
    *,
    md5: str | None = None,
    sha256: str | None = None,
    headers: dict[str, str] | None = None,
    jobs: int = RANGE_JOBS,
) -> Path:
    """Download `url` to `dest` in pieces over `jobs` connections; a rerun fetches only the missing pieces.

    Without a hash only the size is checked (some mirrors publish no checksums); the archive format checks the rest.
    """
    if dest.exists():
        try:
            check_hashes(dest, md5, sha256)
        except ValueError as e:
            raise ValueError(f"{e}; delete it to refetch") from e
        return dest
    # A ranged GET, not HEAD: a presigned URL signs the method, so HEAD is rejected.
    req = urllib.request.Request(url, headers={**(headers or {}), "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        content_range = resp.headers["Content-Range"]
        size = int(content_range.rsplit("/", 1)[1]) if content_range else int(resp.headers["Content-Length"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    # Start offsets of the finished pieces, one per line, so a rerun can resume.
    log = dest.with_suffix(dest.suffix + ".pieces")
    if not part.exists() or part.stat().st_size != size:
        log.unlink(missing_ok=True)
        with part.open("wb") as f:
            f.truncate(size)
    done = {int(line) for line in log.read_text().split()} if log.exists() else set()
    todo = [start for start in range(0, size, PIECE) if start not in done]
    with log.open("a") as log_file, concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        futures = {pool.submit(_fetch_piece, url, part, s, min(s + PIECE, size), headers): s for s in todo}
        failed = []
        denied = None
        try:
            for future in concurrent.futures.as_completed(futures):
                if (error := future.exception()) is not None:
                    failed.append(f"{futures[future]}: {error}")
                    if isinstance(error, urllib.error.HTTPError) and error.code in (401, 403):
                        denied = error
                    continue
                log_file.write(f"{futures[future]}\n")
                log_file.flush()
        except KeyboardInterrupt:
            pool.shutdown(cancel_futures=True)
            raise
    if denied is not None:
        raise denied
    if failed:
        raise ConnectionError(f"{redact(url)}: {len(failed)} pieces failed, rerun to resume; first: {failed[0]}")
    try:
        check_hashes(part, md5, sha256)
    except ValueError:
        part.unlink()
        log.unlink()
        raise
    part.rename(dest)
    log.unlink()
    return dest


def tree_listing(root: Path) -> list[tuple[str, int]]:
    """Every data file under `root` as (path relative to it, size), sorted by path."""
    # Dotfiles (.DS_Store from Finder on SMB) and __pycache__ are not data.
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p != root / MANIFEST
        and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts)
    ]
    listing = []
    for p in files:
        with suppress(FileNotFoundError):  # renamed since it was listed, like the temporary file of another run
            listing.append((p.relative_to(root).as_posix(), p.stat().st_size))
    return sorted(listing)


def tree_digest(listing: list[tuple[str, int]]) -> str:
    """The tree digest: the SHA-256 of `<path>\t<size>` per file, one per line, sorted by path."""
    return hashlib.sha256("".join(f"{path}\t{size}\n" for path, size in listing).encode()).hexdigest()


def count_tree(root: Path) -> tuple[int, int]:
    listing = tree_listing(root)
    return len(listing), sum(size for _, size in listing)


def write_text_atomic(path: Path, text: str) -> None:
    # Write aside and rename, so a kill mid-write cannot leave a truncated file (a dotfile, which count_tree skips).
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json_atomic(path: Path, data: dict) -> None:
    write_text_atomic(path, json.dumps(data, sort_keys=True, indent=2) + "\n")


def write_manifest(root: Path, info: dict) -> None:
    """`info` with the file count, the bytes and the tree digest (`tree_sha256`, over paths and sizes, so the same
    tree fetched on another day has the same digest), and the date, which the digest leaves out.
    """
    listing = tree_listing(root)
    write_json_atomic(
        root / MANIFEST,
        {
            **info,
            "files": len(listing),
            "bytes": sum(size for _, size in listing),
            "tree_sha256": tree_digest(listing),
            "retrieved": datetime.date.today().isoformat(),
        },
    )


def raw_digest(root: Path) -> str:
    """The tree digest the fetch recorded for the raw tree `root` (`tree_sha256` in its manifest); it only reads.
    `FileNotFoundError` without a manifest, `ValueError` for one that is unreadable or has no digest;
    the second names what to delete and the `just fetch` that fetches the tree again.
    """
    manifest = read_manifest(root)
    if manifest is None:
        raise FileNotFoundError(f"{root / MANIFEST} is missing")
    if not manifest:
        raise ValueError(f"{root / MANIFEST} is unreadable")
    if not (digest := manifest.get("tree_sha256")):
        name = next((k for k, v in RAW_NAMES.items() if v == root.name), root.name)
        raise ValueError(
            f"{root / MANIFEST} has no tree_sha256: fetch the tree again (delete "
            f"{root if name in RESUME_BY_EXISTENCE else root / MANIFEST}, then run `just fetch {name}`)"
        )
    return digest


def read_manifest(root: Path) -> dict | None:
    """The manifest, `{}` if unreadable, None if there is none."""
    try:
        return json.loads((root / MANIFEST).read_text())
    except (FileNotFoundError, NotADirectoryError):
        return None
    except json.JSONDecodeError:
        return {}


def is_complete(root: Path) -> bool:
    m = read_manifest(root)
    return m is not None and (m.get("files"), m.get("bytes")) == count_tree(root)


def hf_token() -> str | None:
    """The Hugging Face token from `HF_TOKEN` or `hf auth login`, if any; it raises the rate limits."""
    token_file = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    return os.environ.get("HF_TOKEN") or (token_file.read_text().strip() if token_file.exists() else None)


def hf_tree(repo: str, rev: str, path: str = "", headers: dict[str, str] | None = None) -> list[dict]:
    """The recursive file listing of a Hugging Face dataset repo at a revision, optionally of one directory."""
    url = f"https://huggingface.co/api/datasets/{repo}/tree/{rev}{'/' + path if path else ''}?recursive=true"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=TIMEOUT_S) as resp:
        if 'rel="next"' in (resp.headers.get("Link") or ""):
            raise RuntimeError(f"{redact(url)}: the file listing is paginated, which the fetchers do not support")
        return json.loads(resp.read().decode())


class HfHash(TypedDict, total=False):
    sha256: str
    git_blob: str


def hf_hash(entry: dict) -> HfHash:
    """The hash of a Hugging Face tree entry: the SHA-256 of an LFS file, else the git hash of the file. The pinned
    revision fixes both, so this is the check for a download (`download` takes it as keyword arguments).
    """
    if lfs := entry.get("lfs"):
        return {"sha256": lfs["oid"]}
    if not entry.get("oid"):
        raise ValueError(f"{entry['path']}: the listing gives neither an LFS SHA-256 nor a git hash")
    return {"git_blob": entry["oid"]}


def hf_source(base: str, entry: dict) -> dict:
    """The manifest `sources` entry of a Hugging Face tree entry: its URL and its hash."""
    return {"url": f"{base}/{entry['path']}", **hf_hash(entry)}
