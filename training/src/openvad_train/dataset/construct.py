# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stage `construct`: each plan row becomes stored audio and labels, a pure function of the row."""

import argparse
import asyncio
import contextlib
import io
import json
import logging
import os
import shutil
import tarfile
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import soundfile as sf

from openvad_train.dataset.audio import load_audio
from openvad_train.dataset.channel import agc, apply_rir, handset, load_rir, soft_clip, suppress
from openvad_train.dataset.codecs import (
    DecodeError,
    MissingCodec,
    _delay_table,
    decode_16k,
    encoder_of,
    preflight,
    stored_delay_ms,
    stored_roundtrip,
)
from openvad_train.dataset.config import (
    CONFIGS,
    TIERS_ORDER,
    WADA_BASELINE_SOURCE,
    BuildConfig,
    add_source_argument,
    config_hash,
    dataset_root,
    resolve_sources,
    work_dir,
)
from openvad_train.dataset.cutting import rebase
from openvad_train.dataset.labels import (
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    SAMPLES_PER_MS,
    apply_gap_rule,
    frame_count,
    rasterise,
)
from openvad_train.dataset.mix import (
    MIN_WORD_DBFS,
    add_transients,
    dither,
    loop_slice,
    mix_at_snr,
    place,
    protect_peak,
    read_talker,
    under_floor,
    wada_snr,
)
from openvad_train.dataset.noise import Segment, build_babble, build_ssn, fit_lpc, mix_competing
from openvad_train.dataset.parquet_io import collect_parquet_hashed, read_parquet, write_parquet
from openvad_train.dataset.plan import NOISE_SET_OF, PLAN_SCHEMA, shard_tier
from openvad_train.dataset.provenance import ProvenanceError, commit_state, is_strict
from openvad_train.raw import (
    cache_dir,
    data_dir,
    file_hash,
    read_manifest,
    take_share_lock,
    write_manifest,
    write_text_atomic,
)


log = logging.getLogger(__name__)


_SPACE_MARGIN_BYTES = 50_000_000_000
_MAX_FAILED_SHARE = 0.05
# Seeds of the construction streams next to the plan's (`default_rng([seed, n])`): dither, SSN and transients.
_DITHER_STREAM, _SSN_STREAM, _TRANSIENT_STREAM = 1, 2, 3


class OutOfSpace(Exception):  # noqa: N818 (the name is the plan's interface)
    """The share has too little free space for the next shard; a re-run continues."""


class PlanMismatch(Exception):  # noqa: N818 (the name is the plan's interface)
    """The plan, its version or the ffmpeg differ from what the shards already built came from."""


def _read_noise(path: Path, offset_n: int, n: int, channel: int | None = None) -> np.ndarray:
    """What `loop_slice` gives on the whole file, reading only the part it needs unless the slice wraps around.
    A two-channel file (WHAM!) gives its `channel`.
    """
    with sf.SoundFile(path) as f:
        if f.samplerate != SAMPLE_RATE:
            raise ValueError(f"{path}: noise must be 16 kHz, got {f.samplerate}")
        if (channel is None) != (f.channels == 1):
            raise ValueError(f"{path}: {f.channels} channels and channel {channel}")
        column = channel or 0
        if offset_n + n <= f.frames:
            f.seek(offset_n)
            return np.ascontiguousarray(f.read(n, dtype="float32", always_2d=True)[:, column])
        return loop_slice(np.ascontiguousarray(f.read(dtype="float32", always_2d=True)[:, column]), offset_n, n)


def _noise_of(row: dict, raw: Path) -> tuple[np.ndarray, list[int]]:
    """The noise of a row over its whole sample: a file of a pool, babble from six talkers, or speech-shaped noise
    fitted to one. Babble and SSN are made from reserved speakers, so their `noise_source_ids` are speech files, and
    the second result is the row's `talker_used` (empty for a file of a pool).
    """
    files, offsets, n = row["noise_source_ids"], row["noise_offsets"], row["total_n"]
    if len(files) != len(offsets):
        raise ValueError(f"{row['sample_id']}: {len(files)} noise files and {len(offsets)} offsets")
    match row["condition"]:
        case "babble":
            if len(files) < 2:
                raise ValueError(f"{row['sample_id']}: babble needs several talkers, got {files}")
            return build_babble(files, offsets, n, raw, row["talker_spares"])
        case "ssn":
            if len(files) != 1:
                raise ValueError(f"{row['sample_id']}: SSN is fitted to one talker, got {files}")
            (spares,) = row["talker_spares"] or [()]
            span, used = read_talker(raw, files[0], offsets[0], spares, n)
            return build_ssn(fit_lpc(span), n, np.random.default_rng([row["seed"], _SSN_STREAM])), [used]
        case c if c in NOISE_SET_OF:  # a file of a pool; babble and SSN are made of talkers, competing of segments
            if len(files) != 1:
                raise ValueError(f"{row['sample_id']}: a {c} row needs one noise, got {files} at {offsets}")
            file, _, channel = files[0].partition("#")
            return _read_noise(raw / file, offsets[0], n, int(channel) if channel else None), []
        case c:
            raise ValueError(f"{row['sample_id']}: no noise for condition {c!r}")


def _channel(x: np.ndarray, row: dict, raw: Path) -> np.ndarray:
    """The steps of the stored chain that the row asks for, in the order of ADR 0021; none shifts the labels."""
    if row["room"]:
        if row["rir_id"] is None:
            raise ValueError(f"{row['sample_id']}: a room row without a rir_id")
        x = apply_rir(x, load_rir(raw / row["rir_id"]))
    if row["handset"] is not None:
        x = handset(x, row["handset"])
    if row["agc"] is not None:
        x = agc(x, row["agc"])
    if row["clip_drive_db"] is not None:
        x = soft_clip(x, row["clip_drive_db"])
    if row["suppression"] is not None:
        x = suppress(x, row["suppression"])
    return x


def codec_delay_ms(row: dict) -> int:
    """The whole milliseconds by which the row's stored audio lags its input, which its labels are shifted by.

    AMR-NB counts its resampler round trip too: 5.0 + 4.125 ms rounds to 9.
    """
    return 0 if row["codec"] == "none" else round(stored_delay_ms(row["codec"]))


def construct_sample(row: dict, raw: Path) -> tuple[bytes, np.ndarray]:
    """16-bit 16 kHz mono FLAC and one label per 10 ms frame for a plan row.

    `raw` is the root the row's paths are relative to, `$OPENVAD_DATA_DIR` in a build. The draws made here come from
    streams apart from the one the plan drew from, `default_rng([row["seed"], n])`: the dither of a clean or
    competing row (n = 1), the white noise of SSN (2) and the transients (3). The chain and the codec leg draw
    nothing: their parameters are in the row. Bytes then depend only on the row, its source files (the RIRs and
    talkers included) and the ffmpeg version.

    Labels come from the audio produced, never from file metadata. `DecodeError` means this clip cannot be built: a
    damaged file, a decode further than one 10 ms frame from `source_n`, or words, or a talker span, under -70 dBFS
    RMS. A decode can run long only by `decode_16k` breaking its contract, because it stops at `source_n`. A talker
    span counts only when its planned spares are silent too (`read_talker`).

    Transients are overlaid on the acoustic mix, so the chain treats them like the rest, and `protect_peak` follows
    the chain: nothing passes full scale. A Common Voice clip is mixed against its WADA-SNR speech power, and
    the `baseline_snr_db` of its built row is that estimate.
    """
    return _build(row, raw)[:2]


def _build(row: dict, raw: Path) -> tuple[bytes, np.ndarray, float | None, list[int]]:
    """`construct_sample`, the WADA-SNR baseline of a Common Voice clip (None for any other source) and which read
    each talker read took (`talker_used`).
    """
    offset_n, total_n, source_n = row["speech_offset_n"], row["total_n"], row["source_n"]
    if offset_n % SAMPLES_PER_MS:
        raise ValueError(f"{row['sample_id']}: padding offset {offset_n} is off the millisecond grid labels use")

    path = str(raw / row["source_path"])
    speech = decode_16k(path, row["source_offset_n"] / SAMPLE_RATE, source_n / SAMPLE_RATE)
    if abs(len(speech) - source_n) > SAMPLES_PER_FRAME:
        raise DecodeError(f"{path}: decoded {len(speech)} samples for source_n {source_n}, so its labels would drift")
    # Words the audio ends before are no speech: an MP3's overstated length leaves up to a frame of them.
    end_ms = -(-len(speech) // SAMPLES_PER_MS)
    speech_ms, mask_ms = rebase(row["speech_ms"], 0, end_ms), rebase(row["mask_ms"], 0, end_ms)

    x = place(speech, total_n, offset_n)
    # Audio decisions use the word union at G = 0, so a change of G leaves the audio as it is.
    active = np.zeros(total_n, bool)
    for start, end in apply_gap_rule(speech_ms, 0):
        active[offset_n + start * SAMPLES_PER_MS : offset_n + end * SAMPLES_PER_MS] = True
    if not active.any() or under_floor(x[active]):
        raise DecodeError(f"{path}: silent under the words of {row['sample_id']}: under {MIN_WORD_DBFS} dBFS")
    baseline = wada_snr(speech) if row["source"] == WADA_BASELINE_SOURCE else None
    condition = row["condition"]
    talker_used = []
    if condition == "competing":
        segments = [Segment(**s) for s in row["segments"]]
        x, talker_used = mix_competing(x, active, segments, row["tir_db"], raw, baseline, row["talker_spares"])
    elif condition != "clean":
        noise, talker_used = _noise_of(row, raw)
        if not noise[active].any():
            raise DecodeError(f"{row['noise_source_ids'][0]}: silent under the words of {row['sample_id']}")
        x = mix_at_snr(x, noise, active, row["snr_db"], baseline)
    if condition in ("clean", "competing"):
        x = x + dither(total_n, row["dither_dbfs"], np.random.default_rng([row["seed"], _DITHER_STREAM]))
    if row["transients"]:
        x = add_transients(x, row["transients"], np.random.default_rng([row["seed"], _TRANSIENT_STREAM]))
    x = _channel(x, row, raw)
    x = protect_peak(x)  # after the chain, which may raise the peak; before the codec, which takes [-1, 1]
    if row["codec"] != "none":
        x = stored_roundtrip(x, row["codec"], round(row["bitrate"] * 1000))  # the plan's bitrates are in kbit/s

    shift_ms = offset_n // SAMPLES_PER_MS + codec_delay_ms(row)
    labels = rasterise(apply_gap_rule(speech_ms, row["gap_ms"]), mask_ms, len(x), shift_ms)
    flac = io.BytesIO()
    sf.write(flac, x, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return flac.getvalue(), labels, baseline, talker_used


class ShardResult(NamedTuple):
    n_ok: int
    n_failed: int
    sha256: str


def _files_read(row: dict) -> list[str]:
    """The paths under the data root that `_build` may read for `row`: its source, the talkers or file of its noise,
    the competing talkers, the spares of every talker read, and every RIR.
    """
    segments = row["segments"] or []
    noise = [] if row["condition"] in ("clean", "competing") else [i.partition("#")[0] for i in row["noise_source_ids"]]
    rirs = [row["rir_id"]] if row["room"] else []
    talkers = [s["source_path"] for s in segments]
    talkers += [s["source_path"] for read in row["talker_spares"] or [] for s in read]
    return [row["source_path"], *noise, *talkers, *rirs, *(s["rir_id"] for s in segments)]


def _construct_with_a_retry(row: dict, raw: Path) -> tuple[bytes, np.ndarray, float | None, list[int]]:
    """`_build`, tried once more on `DecodeError` so a transient failure does not drop the row for good.

    After the second failure every file the row reads must still give one byte: an `OSError` here means the share is
    failing, not the clip, and aborts the run. ffmpeg reports both the same way, and a talker is read through it too.
    """
    try:
        return _build(row, raw)
    except DecodeError as e:
        log.info("%s: retrying after %s", row["sample_id"], e)
    try:
        return _build(row, raw)
    except DecodeError:
        for path in _files_read(row):
            with (raw / path).open("rb") as f:
                f.read(1)
        raise


def _write_tar(rows: list[dict], tar_path: Path, failures_path: Path, raw: Path) -> tuple[list[dict], int]:
    """The uncompressed tar of `rows`, and the built rows with their labels. A clip that cannot be built goes to the
    failures file.
    """
    built, n_failed = [], 0
    with tarfile.open(tar_path, "w") as tar, failures_path.open("w") as failures:
        for row in rows:
            try:
                flac, labels, baseline, talker_used = _construct_with_a_retry(row, raw)
            except DecodeError as e:
                log.warning("%s: %s", row["sample_id"], e)
                failure = {"sample_id": row["sample_id"], "source_path": row["source_path"], "error": str(e)}
                failures.write(json.dumps(failure) + "\n")
                n_failed += 1
                continue
            member = tarfile.TarInfo(f"{row['sample_id']}.flac")
            member.size = len(flac)
            tar.addfile(member, io.BytesIO(flac))
            measured = {"labels": labels.tolist(), "codec_delay_ms": codec_delay_ms(row), "baseline_snr_db": baseline}
            built.append(row | measured | {"talker_used": talker_used})
    return built, n_failed


def _verify_stage(tar_path: Path, fragment_path: Path, n_ok: int) -> None:
    """Read the stage back the way training will: every pointer through `load_audio`, against its labels."""
    fragment = asyncio.run(read_parquet(fragment_path))
    if fragment.height != n_ok:
        raise RuntimeError(f"{fragment_path} holds {fragment.height} rows, expected {n_ok}")
    for row in fragment.iter_rows(named=True):
        audio = load_audio(row | {"audio_filepath": tar_path.name}, tar_path.parent)
        if len(audio) != row["total_n"] or frame_count(len(audio)) != len(row["labels"]):
            raise RuntimeError(
                f"{row['sample_id']}: {len(audio)} samples and {len(row['labels'])} labels, total_n {row['total_n']}"
            )


def _copy_to_share(src: Path, dst: Path) -> None:
    shutil.copyfile(src, dst)
    if (copied := dst.stat().st_size) != (size := src.stat().st_size):
        raise OSError(f"{dst}: copied {copied} of {size} bytes")
    # On the server before the rename, so a crash cannot leave the final name on data still in a client cache.
    with dst.open("rb+") as f:
        os.fsync(f.fileno())


def _publish_shard(moves: list[tuple[Path, Path]]) -> None:
    """Copy each stage file to a `.<pid>.tmp` beside its destination, then rename them in order; the last is the
    fragment, so a fragment means a finished shard. A kill at any point leaves only `.tmp` names, or a tar with no
    fragment.
    """
    # An old fragment must not vouch for a tar about to be replaced.
    moves[-1][1].unlink(missing_ok=True)
    # The pid is in the name: an orphan worker of a killed run may still write the same shard.
    tmps = [dst.with_name(f"{dst.name}.{os.getpid()}.tmp") for _, dst in moves]
    try:
        for (src, _), tmp in zip(moves, tmps, strict=True):
            _copy_to_share(src, tmp)
        for (_, dst), tmp in zip(moves, tmps, strict=True):
            os.replace(tmp, dst)
    finally:
        for tmp in tmps:
            tmp.unlink(missing_ok=True)


def write_shard(rows: list[dict], tar_path: Path, fragment_path: Path, raw: Path) -> ShardResult:
    """Build one shard in a local temporary directory, verify it, and publish it to `tar_path` and `fragment_path`,
    with `<tar>.sha256` and `<fragment stem>.failures.jsonl` beside them. `raw` is the root of `construct_sample`,
    and `tar_path` must lie under it because the fragment's pointers are relative to it.

    A shard with more than one failed row and over `_MAX_FAILED_SHARE` of its rows failed raises without publishing, so
    a re-run rebuilds it: that many failures point at the setup, and a published shard would never be looked at again.
    One failed row is always within the share, so a short tail shard whose only clip never decodes (a one-row shard
    then holds no sample) still finishes.
    """
    audio_filepath = tar_path.relative_to(raw).as_posix()
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    fragment_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="openvad-shard-") as stage_name:
        stage = Path(stage_name)
        stage_tar, stage_fragment = stage / "shard.tar", stage / "fragment.parquet"
        stage_failures, stage_sidecar = stage / "failures.jsonl", stage / "sha256"
        built, n_failed = _write_tar(rows, stage_tar, stage_failures, raw)
        if n_failed > 1 and n_failed / len(rows) > _MAX_FAILED_SHARE:
            first = stage_failures.read_text().partition("\n")[0]
            raise RuntimeError(f"{tar_path}: {n_failed} of {len(rows)} rows failed, not published; first: {first}")
        # Offsets come from parsing the tar, so a pointer holds what any reader of this tar will find there.
        with tarfile.open(stage_tar, "r:") as tar:
            members = tar.getmembers()
        pointed = [
            row | {"audio_filepath": audio_filepath, "byte_offset": m.offset_data, "byte_length": m.size}
            for row, m in zip(built, members, strict=True)
        ]
        frame = pl.DataFrame(pointed, schema=PLAN_SCHEMA)
        asyncio.run(write_parquet({stage_fragment: frame.lazy()}))
        _verify_stage(stage_tar, stage_fragment, len(built))
        sha256 = file_hash(stage_tar, "sha256")
        stage_sidecar.write_text(f"{sha256}  {tar_path.name}\n")
        _publish_shard(
            [
                (stage_tar, tar_path),
                (stage_sidecar, tar_path.with_name(tar_path.name + ".sha256")),
                (stage_failures, fragment_path.with_suffix(".failures.jsonl")),
                (stage_fragment, fragment_path),
            ]
        )
    return ShardResult(len(built), n_failed, sha256)


def _tar_size(end: int) -> int:
    """The size `tarfile` gives an archive whose last member's data ends at byte `end`: the data padded to a block,
    the two zero blocks that end the archive, all padded to a record.
    """
    blocks = -(-end // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE + 2 * tarfile.BLOCKSIZE
    return -(-blocks // tarfile.RECORDSIZE) * tarfile.RECORDSIZE


def _is_finished(tar_path: Path, fragment_path: Path) -> bool:
    """A shard is finished when its fragment, tar and sidecar exist and the tar has the size its fragment's last
    pointer implies, so a tar cut short by a kill or a full share is rebuilt.
    """
    if not (fragment_path.exists() and tar_path.exists() and tar_path.with_name(tar_path.name + ".sha256").exists()):
        return False
    pointers = asyncio.run(read_parquet(fragment_path, ["byte_offset", "byte_length"]))
    end = (pointers["byte_offset"] + pointers["byte_length"]).max() if pointers.height else 0
    return isinstance(end, int) and tar_path.stat().st_size == _tar_size(end)


def _check_build_state(
    cfg: BuildConfig,
    source: str,
    plan_manifest: dict,
    plan_sha256: str,
    ffmpeg: dict,
    commit: dict,
    allow_commit_change: bool = False,
) -> None:
    """Refuse a run that would mix shards of two plans, two configurations or two ffmpegs, whose outputs are bytes of
    different builds. Each source keeps its own state in `fragments/<source>/manifest.json`, so one source's rebuild
    never blocks another. `plan_sha256` is the hash of the plan bytes this run read, and the plan manifest must record
    the same one.

    `commit` (`commit_state`) is recorded when the source starts. A resume at another commit or tree state is
    appended to `commit_changes`; the full build refuses it unless `allow_commit_change`, and records that it was an
    override.
    """
    identity = {"plan_version": cfg.plan_version, "global_seed": cfg.global_seed, "config_sha256": config_hash(cfg)}
    for key, value in identity.items():
        if plan_manifest.get(key) != value:
            raise PlanMismatch(
                f"the {source} plan has {key} {plan_manifest.get(key)!r}, the configuration {value!r}: rerun plan"
            )
    # The manifest names the plan file it was written beside; a file that is another (a plan rewritten by hand or
    # half copied) or a manifest from before it recorded the hash is not trusted.
    if plan_manifest.get("plan_sha256") != plan_sha256:
        raise PlanMismatch(
            f"the {source} plan has plan_sha256 {plan_manifest.get('plan_sha256')!r} in its manifest (None: none "
            f"recorded) and the plan file hashes to {plan_sha256!r}: rerun plan"
        )
    state = {
        "stage": "construct",
        "config": cfg.name,
        "source": source,
        **identity,
        "plan_sha256": plan_sha256,
        "ffmpeg": ffmpeg,
    }
    fragments = fragments_dir(cfg, source)
    built_from = read_manifest(fragments)
    if built_from is None:
        if next(fragments.rglob("*.parquet"), None) is not None:
            raise PlanMismatch(f"{fragments} holds shards and no manifest: delete its shards too to rebuild")
        fragments.mkdir(parents=True, exist_ok=True)
        write_manifest(fragments, state | commit | {"commit_changes": []})
        return
    changed = [key for key, value in state.items() if built_from.get(key) != value]
    if changed:
        raise PlanMismatch(
            f"{', '.join(changed)} changed since {fragments} was started: delete its shards and manifest to rebuild"
        )
    if "commit_changes" not in built_from:
        raise PlanMismatch(f"{fragments} records no commit_changes: delete its shards and manifest to rebuild")
    changes = built_from["commit_changes"]
    last = changes[-1] if changes else built_from
    if (last.get("commit"), last.get("commit_dirty")) == (commit["commit"], commit["commit_dirty"]):
        return
    if is_strict(cfg) and not allow_commit_change:
        raise ProvenanceError(
            f"{fragments} was started at commit {built_from.get('commit')!r} and last resumed at {last.get('commit')!r}"
            f", this run is at {commit['commit']!r}: resume from that commit, or pass --allow-commit-change to record "
            "the change"
        )
    write_manifest(fragments, built_from | {"commit_changes": [*changes, commit | {"override": is_strict(cfg)}]})


def inflight_path(cfg: BuildConfig, source: str) -> Path:
    return cache_dir() / f"construct-{cfg.name}-{source}.inflight"


def in_flight_bytes(exclude: Path) -> int:
    """The bytes the other runs on this share are writing: the sum of every `construct-*.inflight` but `exclude`.

    A killed run leaves its file until its source runs again (`run_construct` clears it) and counts against the
    others meanwhile; delete it by hand if a stop for space looks wrong.
    """
    total = 0
    for path in cache_dir().glob("construct-*.inflight"):
        if path != exclude:
            with contextlib.suppress(FileNotFoundError, ValueError):  # finished meanwhile, or caught half-written
                total += int(path.read_text())
    return total


def _set_in_flight(path: Path, estimates: dict[str, float]) -> None:
    """Record the estimated bytes of this run's running shards for the other runs, or remove the file when none run."""
    if not estimates:
        path.unlink(missing_ok=True)
        return
    write_text_atomic(path, str(round(sum(estimates.values()))))


def _build_shards(cfg: BuildConfig, source: str, plan: pl.DataFrame, workers: int, tier: str) -> float:
    """Submit the unfinished shards of `tier` and the smaller tiers in the plan's rank order. On a failure nothing new
    starts and the shards running finish, because leaving the pool's context waits for them. A stop for space leaves a
    clean prefix, but with more than one worker a shard after a failed one can finish and leave a hole, which a re-run
    fills: it goes by what is finished, not by position. Returns the hours of audio in the shards this run started,
    which all finished or the run raised.

    The space check counts the shards other runs have in flight (`in_flight_bytes`), and this run records its own in
    `inflight_path` while they are written.
    """
    started_hours, largest = 0.0, TIERS_ORDER.index(tier)
    raw, data, fragments = data_dir(), dataset_root(cfg) / "data", work_dir(cfg) / "fragments"
    data.mkdir(parents=True, exist_ok=True)
    own = inflight_path(cfg, source)
    running: dict[Future, str] = {}
    estimates: dict[str, float] = {}

    def report(done: set[Future]) -> None:
        """Log finished shards; `result()` re-raises what a worker raised, which aborts the run."""
        for future in done:
            estimates.pop(running[future], None)
        for future in done:
            result = future.result()
            log.info(
                "%s: %d built, %d failed, sha256 %s", running.pop(future), result.n_ok, result.n_failed, result.sha256
            )
        _set_in_flight(own, estimates)

    try:
        # Spawn, because Polars' thread pool does not survive a fork.
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            for (shard,), frame in plan.group_by("shard", maintain_order=True):
                if TIERS_ORDER.index(shard_tier(shard)) > largest:
                    continue
                tar_path, fragment_path = data / f"{shard}.tar", fragments / f"{shard}.parquet"
                if _is_finished(tar_path, fragment_path):
                    continue
                if len(running) >= workers:
                    report(wait(running, return_when=FIRST_COMPLETED).done)
                estimate = float(frame["duration"].sum()) / 3600 * cfg.flac_mb_per_hour * 1e6
                free = shutil.disk_usage(data).free
                others = in_flight_bytes(own)
                if free < estimate + others + _SPACE_MARGIN_BYTES:
                    raise OutOfSpace(
                        f"{data}: {free / 1e9:.1f} GB free, {shard} needs its {estimate / 1e9:.1f} GB plus "
                        f"{others / 1e9:.1f} GB in flight in other runs plus {_SPACE_MARGIN_BYTES / 1e9:.0f} GB"
                    )
                estimates[shard] = estimate
                _set_in_flight(own, estimates)
                running[pool.submit(write_shard, frame.to_dicts(), tar_path, fragment_path, raw)] = shard
                started_hours += float(frame["duration"].sum()) / 3600
            report(wait(running).done)
    finally:
        own.unlink(missing_ok=True)
    return started_hours


def _record_failures(cfg: BuildConfig, source: str, shards: pl.Series) -> None:
    """Total the failures files of every shard of the source (`shards`, each named once) that has one, whatever the
    tier of this run, so a re-run that built nothing still reports the rows left out.
    """
    fragments = fragments_dir(cfg, source)
    paths = (work_dir(cfg) / "fragments" / f"{shard}.failures.jsonl" for shard in shards)
    n_failed = sum(len(path.read_text().splitlines()) for path in paths if path.is_file())
    write_manifest(fragments, (read_manifest(fragments) or {}) | {"n_failed": n_failed})
    if n_failed:
        log.warning(
            "%s: %d rows failed and were left out; see the .failures.jsonl files under %s", source, n_failed, fragments
        )


def fragments_dir(cfg: BuildConfig, source: str) -> Path:
    return work_dir(cfg) / "fragments" / source


def timing_path(cfg: BuildConfig, source: str) -> Path:
    return fragments_dir(cfg, source) / "construct-timing.json"


def _record_timing(cfg: BuildConfig, source: str, wall_s: float, workers: int, hours: float) -> None:
    """Append this run to the source's `construct-timing.json`: wall-clock seconds, workers and the augmented audio
    hours it built (as-is rows are never built, so never counted). A run that built nothing records nothing.
    """
    if not hours:
        return
    path = timing_path(cfg, source)
    runs = json.loads(path.read_text())["runs"] if path.is_file() else []
    runs.append({"wall_s": wall_s, "workers": workers, "audio_hours": hours})
    write_text_atomic(path, json.dumps({"runs": runs}, sort_keys=True) + "\n")


def _construct_source(cfg: BuildConfig, source: str, workers: int, allow_commit_change: bool, tier: str) -> None:
    commit = commit_state(cfg, "construct")  # before any work: the full build constructs only from a clean tree
    plan_dir = work_dir(cfg) / "plan"
    try:
        manifest = json.loads((plan_dir / f"{source}.manifest.json").read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"{plan_dir} has no manifest for {source}: run the plan stage first") from None
    plan_path = plan_dir / f"{source}.parquet"
    augmented = pl.col("treatment") == "augmented"
    # `shard_tier`. `null_on_oob` keeps the filter in the scan: without it Polars 2.1 runs it on the scan's output,
    # with every column of every augmented row.
    tier_of = pl.col("shard").str.split("/").list.get(2, null_on_oob=True)
    built = tier_of.is_in(TIERS_ORDER[: TIERS_ORDER.index(tier) + 1])
    # The parent holds only the rows of the tiers it builds, a small part of the source's plan for the full build to
    # Medium, and the name of every shard, whose failures `_record_failures` counts whatever the tier.
    # shortcut: a Big build still holds the source's whole plan (an estimated 15 GB for Common Voice); read it per
    # shard if the workstation cannot hold that.
    (plan, shards), plan_sha256 = collect_parquet_hashed(
        plan_path,
        lambda frame: frame.filter(augmented & built),
        lambda frame: frame.filter(augmented).select(pl.col("shard").unique()),
    )
    ffmpeg = preflight({encoder_of(c) for c in plan["codec"].unique() if c != "none"})
    # The labels are shifted by delays measured on one ffmpeg; another version may delay otherwise.
    if ffmpeg["version"] != (measured := _delay_table()["ffmpeg"]):
        raise MissingCodec(
            f"ffmpeg {ffmpeg['version']} is not the {measured} that codec_delays.json was measured with: use the "
            "ffmpeg of the dev shell (data/README.md)"
        )
    _check_build_state(cfg, source, manifest, plan_sha256, ffmpeg, commit, allow_commit_change)
    started = time.monotonic()
    hours = _build_shards(cfg, source, plan, workers, tier)
    _record_timing(cfg, source, time.monotonic() - started, workers, hours)
    _record_failures(cfg, source, shards["shard"])


def run_construct(
    cfg: BuildConfig,
    sources: Sequence[str] | None = None,
    workers: int = 11,
    allow_commit_change: bool = False,
    tier: str = "big",
) -> None:
    """Build every unfinished shard of the plan's `augmented` rows of each of `sources` (default: every source of
    `cfg`), one source after another; a re-run continues where one stopped. Runs on different sources may overlap.
    Only the shards of `tier` and the smaller tiers are built (`big`: every shard). The tier is no build state, so a
    later run with a larger one only adds shards.

    Raises `SystemExit` when another run holds the lock of a source (taken as the source starts), `OutOfSpace` and
    `PlanMismatch` as named, and whatever a worker raised for a broken setup. A clip that cannot be built does not
    stop the run, within the limit of `write_shard`; the total left out goes in `fragments/<source>/manifest.json` as
    `n_failed` and in a warning. `ProvenanceError` stops the full build on a dirty tree, or on a resume at another
    commit than the source's last unless `allow_commit_change`, which is recorded.
    """
    if tier not in TIERS_ORDER:
        raise ValueError(f"unknown tier {tier!r}; have {', '.join(TIERS_ORDER)}")
    names = resolve_sources(cfg, sources)
    cache_dir().mkdir(parents=True, exist_ok=True)
    for source in names:
        lock = take_share_lock(f"construct-{cfg.name}-{source}")
        try:
            # Only a dead run of this source can have left its file, and it would count against the other runs.
            inflight_path(cfg, source).unlink(missing_ok=True)
            _construct_source(cfg, source, workers, allow_commit_change, tier)
        finally:
            lock.unlink(missing_ok=True)


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset construct", description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    add_source_argument(parser)
    parser.add_argument("--workers", type=int, default=11, help="worker processes, one per shard")
    parser.add_argument(
        "--tier",
        choices=TIERS_ORDER,
        default="big",
        help="build only the shards of this tier and the smaller ones (default: %(default)s, every shard)",
    )
    parser.add_argument(
        "--allow-commit-change",
        action="store_true",
        help="full build: resume a source at another commit than it was built at, recorded in its fragments manifest",
    )
    ns = parser.parse_args(args)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_construct(CONFIGS[ns.config], ns.source, ns.workers, allow_commit_change=ns.allow_commit_change, tier=ns.tier)
