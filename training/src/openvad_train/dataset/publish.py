# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stage `publish`: finished shards and as-is rows become the split files Hugging Face loads, with pointers only."""

import argparse
import asyncio
import hashlib
import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from openvad_rs import half_band_taps
from openvad_train.dataset.codecs import _delay_table
from openvad_train.dataset.config import (
    CONFIGS,
    TIERS_ORDER,
    BuildConfig,
    add_source_argument,
    config_hash,
    dataset_root,
    resolve_sources,
    work_dir,
)
from openvad_train.dataset.construct import PlanMismatch, _is_finished, fragments_dir
from openvad_train.dataset.labels import apply_gap_rule, rasterise
from openvad_train.dataset.parquet_io import (
    collect_parquet_hashed,
    read_parquet,
    read_parquets,
    write_parquet,
)
from openvad_train.dataset.plan import PLAN_SCHEMA, shard_tier
from openvad_train.dataset.provenance import commit_state
from openvad_train.raw import (
    cache_dir,
    raw_digest,
    raw_dir,
    read_manifest,
    take_share_lock,
    write_json_atomic,
    write_text_atomic,
)
from openvad_train.sources.librivad.adapter import VAL_SOURCE
from openvad_train.sources.musan.fetch import musan_licences


log = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")
# Plan-only columns: what construction read, none of it needed to point at audio. The split is the file's name.
PLAN_ONLY = (
    "clip_id",
    "shard",
    "source_path",
    "source_offset_n",
    "source_n",
    "speech_offset_n",
    "total_n",
    "speech_ms",
    "mask_ms",
    "split",
)
INDEX_COLUMNS = ["sample_id", "split", "in_small", "in_medium", "source", "treatment", "audio_filepath"]
_LABEL_ROWS = 10_000

# The longest holder is one source's write of its split and index files (`_publish_source`); at the full build that
# takes minutes for the largest source, so a publish waits this long for the build lock.
_SHARED_LOCK_WAIT_S = 900.0
# What `manifest.json` lists per source: the versions that make the source reproducible on its own.
_VERSION_FIELDS = (
    "commit",
    "commit_dirty",
    "ffmpeg",
    "plan_version",
    "global_seed",
    "plan_sha256",
    "config_sha256",
    "aligner",
    "aligners",
    "models",
)
# What `regenerate_shared` reads of every source manifest.
_SHARED_FIELDS = (*_VERSION_FIELDS, "state", "samples", "audio", "licences")

_README_BODY = """
# OpenVAD v1

Pointers, frame labels and metadata for voice activity detection in noisy telephone audio.
No audio is decoded here: `audio_filepath` is relative to `$OPENVAD_DATA_DIR`, and `audio_format` says how to read it
(`flac_tar` with `byte_offset` and `byte_length`, `file` with `offset` and `duration`, or `callhome_parquet` with
`row_in_file`). Labels are one per 10 ms frame: 0 non-speech, 1 speech, 2 masked.

Each source has its own files (`<source>-<split>.parquet`) and its own config; a source with no rows in a split has no
file for it. The `all` config reads every source. Pick one source with `load_dataset(path, "<source>")`.

Small is `ds.filter(lambda r: r["in_small"])` and Medium is `ds.filter(lambda r: r["in_medium"])`, in every split
(every row of Small is in Medium, and every row is in Big). Big is every row, once every source with planned rows has a
`manifests/<source>.json` whose `complete_tiers` holds `big`. A build can stop at a smaller tier: a source's
`complete_tiers` holds a tier once every shard of that tier and of the smaller ones is built. Licences are per row, in
`licence`.
Reproducibility is per source: sources may be built at different times, with different commits and tool versions, and
`manifest.json` lists each source's versions.
"""


_SOURCE_FILE = re.compile(r"(.+)-(?:train|validation|test|index)\.parquet")


def _readme(splits: dict[str, list[str]]) -> str:
    """The dataset card for the published sources, `splits` mapping each to the splits it has files for."""
    lines = ["---", "pretty_name: OpenVAD v1", "license: other", "configs:", "- config_name: all", "  default: true"]
    lines += ["  data_files:"]
    # The files are named, not globbed, so a file without a source manifest is never loaded.
    for split in SPLITS:
        if files := [f"{source}-{split}.parquet" for source, have in sorted(splits.items()) if split in have]:
            lines += [f"  - split: {split}", "    path:", *(f"    - {f}" for f in files)]
    for source, have in sorted(splits.items()):
        lines += [f"- config_name: {source}", "  data_files:"]
        lines += [line for split in have for line in (f"  - split: {split}", f"    path: {source}-{split}.parquet")]
    return "\n".join([*lines, "---", _README_BODY])


def _as_is_with_labels(rows: pl.DataFrame) -> pl.DataFrame:
    """Labels of the as-is rows, which `construct` never sees: the plan's intervals at its G, from the start of the
    source with no shift. They are built `_LABEL_ROWS` rows at a time: the Python lists they pass through take about
    8 bytes a label against the 1 byte the column holds, which at hundreds of thousands of rows would be tens of GB.
    """
    chunks = []
    for start in range(0, rows.height, _LABEL_ROWS):
        labels = [
            rasterise(
                apply_gap_rule([(s, e) for s, e in r["speech_ms"]], r["gap_ms"]),
                [(s, e) for s, e in r["mask_ms"]],
                r["total_n"],
            ).tolist()
            for r in rows.slice(start, _LABEL_ROWS).iter_rows(named=True)
        ]
        chunks.append(pl.Series("labels", labels, dtype=PLAN_SCHEMA["labels"]))
    return rows.with_columns(
        labels=pl.concat(chunks) if chunks else pl.Series("labels", [], dtype=PLAN_SCHEMA["labels"])
    )


def run_publish(cfg: BuildConfig, sources: Sequence[str] | None = None) -> None:
    """Write `<source>-{train,validation,test}.parquet`, `<source>-index.parquet` and `manifests/<source>.json` under
    the dataset root for each of `sources` (default: every source of `cfg`), from the source's as-is rows and the
    fragment of every finished shard, then regenerate `README.md` and `manifest.json` (`regenerate_shared`).

    A source whose plan has no row is skipped with a warning: it gets no manifest, so it is absent from the shared
    files like any source not yet published, and `verify` (which reads `manifests/`) does not miss it. So is a source
    with no as-is row and no fragment that was never published and whose fragments manifest records the current plan:
    `construct` ran on that plan and built no shard of it, as a run to a tier below those of all its rows does.

    A shard is finished as `construct` judges it (`_is_finished`: fragment, tar and sidecar, and a tar of the size its
    last pointer implies); `*.tmp` files, failures files and the fragments manifest are not fragments. A tar of a shard
    that is not finished is an orphan: it is not published, and it is reported in the manifest and as a warning. A
    source is `interim` while a planned shard is not finished, and its `complete_tiers` names the tiers that miss no
    shard of their own or of a smaller tier. The rows of a finished shard plus its failures must be the plan's rows of
    that shard, or nothing is written. Raw manifests the source reads must exist, because their hashes go in its
    manifest. A split with no rows gets no file.

    Another run may publish a different source at the same time; the files of other sources are never touched. A source
    that raises ends the run, but the shared files are first brought up to date for the sources before it.
    """
    names = resolve_sources(cfg, sources)
    cache_dir().mkdir(parents=True, exist_ok=True)
    try:
        for source in names:
            # The construct lock, because the fragments are what construct writes.
            lock = take_share_lock(f"construct-{cfg.name}-{source}")
            try:
                _publish_source(cfg, source)
            finally:
                lock.unlink(missing_ok=True)
    except (Exception, SystemExit):  # SystemExit: `take_share_lock` of a source another run is constructing
        # Sources already rewritten are not in the shared files until this runs.
        if any((dataset_root(cfg) / "manifests").glob("*.json")):
            try:
                regenerate_shared(cfg)
            except ValueError as e:  # a manifest it refuses must not replace the error being handled
                log.warning("the shared files are not up to date: %s", e)
        raise
    regenerate_shared(cfg)


def _check_fragments_belong_to_the_plan(
    cfg: BuildConfig,
    source: str,
    plan_manifest: dict,
    plan_sha256: str,
    fragments: Path,
    finished: set[str],
    planned: set[str],
) -> None:
    """Raise `PlanMismatch` before anything is written if the fragments came from another plan: a re-plan leaves old
    shards whose rows and seeds the plan no longer has, and publishing them would read as complete.
    """
    keys = {"plan_version": cfg.plan_version, "global_seed": cfg.global_seed, "config_sha256": config_hash(cfg)}
    for key, value in keys.items():
        if plan_manifest.get(key) != value:
            raise PlanMismatch(
                f"the {source} plan has {key} {plan_manifest.get(key)!r}, the configuration {value!r}: rerun plan"
            )
    # Also for a source with nothing built (as-is): the plan file must be the one its manifest hashed.
    if plan_manifest.get("plan_sha256") != plan_sha256:
        raise PlanMismatch(
            f"the {source} plan has plan_sha256 {plan_manifest.get('plan_sha256')!r} in its manifest (None: none "
            f"recorded) and the plan file hashes to {plan_sha256!r}: rerun plan"
        )
    # `plan/resplit.json` and `plan/tiers.json` are rewritten by every run, whichever source it plans, so a source
    # planned before another source changed (its align or its index, say) still holds the old moves or the old tiers.
    for name, what in (("resplit", "re-split"), ("tiers", "tier selection")):
        path = work_dir(cfg) / "plan" / f"{name}.json"
        current = json.loads(path.read_text()).get(f"{name}_sha256") if path.is_file() else None
        if (recorded := plan_manifest.get(f"{name}_sha256")) != current or current is None:
            raise PlanMismatch(
                f"the {source} plan was made with {what} {recorded!r}, plan/{name}.json has {current!r}: rerun plan"
            )
    if missing := [key for key in ("commit", "commit_dirty") if key not in plan_manifest]:
        raise PlanMismatch(f"the {source} plan records no {', '.join(missing)}: rerun plan")
    if not finished:
        return
    built_from = read_manifest(fragments)
    if built_from is None:
        raise PlanMismatch(f"{fragments} holds shards and no manifest: rerun construct")
    expected = {**keys, "plan_sha256": plan_sha256}
    if changed := [key for key, value in expected.items() if built_from.get(key) != value]:
        raise PlanMismatch(
            f"{', '.join(changed)} differ between the plan and the shards in {fragments}: rerun construct"
        )
    if outside := sorted(finished - planned):
        raise PlanMismatch(f"fragments for shards the plan does not have: {', '.join(outside)}")


def _check_raw_tree(work: Path, source: str, digest: str) -> None:
    """Refuse a source whose raw tree digest is not the one `index` recorded: the tree was fetched again since, so the
    rows may point into other files. The comparison is of recorded digests: the tree itself is not walked.
    """
    path = work / "index" / f"{source}.manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run the index stage for {source} first")
    indexed = json.loads(path.read_text())
    recorded = indexed.get("raw_tree_sha256")
    if recorded != digest:
        raise ValueError(f"{source}: the raw tree digest is {digest}, index recorded {recorded}: re-index it")


def _check_shard_rows(fragments: Path, augmented: pl.DataFrame, shards: list[str], rows: list[pl.DataFrame]) -> None:
    """Refuse a finished shard whose fragment rows plus failures are not the plan's rows of it: a fragment that lost
    rows would publish less than was built, and nothing else would notice.
    """
    planned = dict(augmented.group_by("shard").len().iter_rows())
    for shard, part in zip(shards, rows, strict=True):
        failures = fragments / f"{shard}.failures.jsonl"
        n_failed = len(failures.read_text().splitlines()) if failures.is_file() else 0
        if part.height + n_failed != planned[shard]:
            raise ValueError(
                f"{shard}: {part.height} rows and {n_failed} failures, the plan has {planned[shard]}: delete its "
                "fragment and rerun construct"
            )


def _aligner_of(work: Path, source: str) -> tuple[dict | None, dict | None, dict | None]:
    """The aligner, the models per language and the MFA versions per language that `align` recorded for `source`;
    None, None, None for a source without MFA, which has no align manifest. The aligner is the MFA of the last
    `align` run on the source, so a language finished under an earlier version is named only by its own entry of the
    per-language versions (`{"mfa", "commit", "first_batch"}`, one for each MFA that aligned from that batch on; a
    batch re-aligned by hand after a later version began can break that reading, so the per-sample `aligner` column,
    which is each row's own `provenance`, is authoritative). `{}` for aligners is a source whose align manifest has
    none yet (written before they existed), `None` a source without MFA.
    """
    aligned = read_manifest(work / "words" / source)
    if aligned is None:
        return None, None, None
    languages = aligned.get("languages", {}).items()
    models = {lang: s["models"] for lang, s in languages if s.get("models")}
    aligners = {lang: s["aligners"] for lang, s in languages if s.get("aligners")}
    return aligned.get("aligner"), models, aligners


def _publish_source(cfg: BuildConfig, source: str) -> None:
    # publish computes the labels of the as-is rows, so its own commit counts too; the full build needs a clean tree.
    publish_commit = commit_state(cfg, "publish")
    root, work = dataset_root(cfg), work_dir(cfg)
    plan_path = work / "plan" / f"{source}.parquet"
    try:
        plan_manifest = json.loads((work / "plan" / f"{source}.manifest.json").read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"{work / 'plan'} has no manifest for {source}: run the plan stage first") from None
    # Only the as-is rows are published from the plan, so only they are kept whole; the rest of it is only counted.
    (as_is_plan, plan), plan_sha256 = collect_parquet_hashed(  # the hash of the bytes the rows come from
        plan_path,
        lambda f: f.filter(pl.col("treatment") == "as_is"),
        lambda f: f.select("shard", "split", "treatment", "duration"),
    )
    if plan.is_empty():
        if (root / "manifests" / f"{source}.json").is_file():
            raise ValueError(
                f"{source} was published before, but its plan has no row now: plan it with rows, or move its "
                "published files aside"
            )
        # `max_samples` can empty a source; it must not keep the other sources out of the shared files.
        log.warning("%s: the plan has no row (an empty cap?): skipped, no file or manifest written", source)
        return

    fragments = fragments_dir(cfg, source)
    # Shards are named `<source>/<split>/<tier>/<n>`, as in the plan.
    present = {p.relative_to(fragments.parent).with_suffix("").as_posix() for p in fragments.rglob("*.parquet")}
    augmented = plan.filter(pl.col("treatment") == "augmented")
    planned = set(augmented["shard"].unique())
    _check_fragments_belong_to_the_plan(cfg, source, plan_manifest, plan_sha256, fragments, present, planned)
    data = root / "data"
    finished = {s for s in present if _is_finished(data / f"{s}.tar", fragments.parent / f"{s}.parquet")}
    missing = sorted(planned - finished)
    orphans = sorted(p.relative_to(data).with_suffix("").as_posix() for p in (data / source).rglob("*.tar"))
    orphans = [shard for shard in orphans if shard not in finished]
    if orphans:
        log.warning("%s: %d tars are not finished and not published: %s", source, len(orphans), ", ".join(orphans))
    if missing:
        log.warning("%s: %d of %d planned shards are missing: interim", source, len(missing), len(planned))

    # shortcut: every row of the source is held in memory, as in `construct`; stream by split if one does not fit.
    fragment_rows = asyncio.run(read_parquets([fragments.parent / f"{s}.parquet" for s in sorted(finished)]))
    _check_shard_rows(fragments.parent, augmented, sorted(finished), fragment_rows)
    built = pl.concat(fragment_rows) if fragment_rows else as_is_plan.head(0)
    as_is = _as_is_with_labels(as_is_plan)
    rows = pl.concat([built, as_is]) if fragment_rows else as_is
    if rows.is_empty():
        published = (root / "manifests" / f"{source}.json").is_file()
        built_from = read_manifest(fragments) or {}
        if not present and not published and built_from.get("plan_sha256") == plan_sha256:
            # A tier run builds nothing of a source with only larger-tier rows; it must not keep the other sources out.
            log.warning(
                "%s: no shard of the built tiers exists and the plan has no as-is row: skipped, no file or manifest "
                "written",
                source,
            )
            return
        # Writing would replace a good set with empty files, which `verify` would then have to catch.
        raise ValueError(f"{fragments} has no fragment and the {source} plan has no as-is row: nothing to publish")
    if rows["sample_id"].n_unique() != rows.height:
        raise ValueError("a sample id is repeated across the fragments and the as-is rows")
    rows = rows.sort("rank", "sample_id")

    names = {source} | set(cfg.noise)
    # `librivad` rows can read the validation split of `librivad-val`, whose own manifest would otherwise go unrecorded.
    if rows["source_path"].str.starts_with(f"datasets/raw/{VAL_SOURCE}/").any():
        names.add(VAL_SOURCE)
    if _rir_ids(rows):
        names.add("rirs")
    noise = _noise_licences(rows)
    talkers = _talker_paths(rows)
    names |= {key.removeprefix("noise/") for key in noise} | {path.split("/")[2] for path in talkers}
    manifest_paths = {name: raw_dir(name) / "manifest.json" for name in sorted(names)}
    if absent := [name for name, path in manifest_paths.items() if not path.exists()]:
        raise FileNotFoundError(f"no raw manifest for {', '.join(absent)}: fetch them first")
    raw_sources = {name: raw_digest(raw_dir(name)) for name in manifest_paths}
    _check_raw_tree(work, source, raw_sources[source])

    samples = {split: rows.filter(pl.col("split") == split).height for split in SPLITS}
    written = {
        root / f"{source}-{split}.parquet": rows.filter(pl.col("split") == split).drop(PLAN_ONLY).lazy()
        for split in SPLITS
        if samples[split]
    }
    written[root / f"{source}-index.parquet"] = rows.select(INDEX_COLUMNS).lazy()
    fragments_manifest = read_manifest(fragments) or {}
    aligner, models, aligners = _aligner_of(work, source)
    state = "interim" if missing else "complete"
    # A tier holds the smaller ones, so the whole tiers are those before the smallest tier with a missing shard.
    whole = min((TIERS_ORDER.index(shard_tier(s)) for s in missing), default=len(TIERS_ORDER))
    manifest = {
        "stage": "publish",
        "config": cfg.name,
        "source": source,
        "state": state,
        "complete_tiers": list(TIERS_ORDER[:whole]),
        "plan_version": cfg.plan_version,
        "global_seed": cfg.global_seed,
        "plan_sha256": plan_sha256,
        # The re-split and the tier selection the plan was made under: `verify` compares them across sources.
        "resplit_sha256": plan_manifest["resplit_sha256"],
        "tiers_sha256": plan_manifest["tiers_sha256"],
        "config_sha256": config_hash(cfg),
        # The commit of construct, or of plan for a source that construct never ran on.
        "commit": (fragments_manifest or plan_manifest)["commit"],
        "commit_dirty": (fragments_manifest or plan_manifest)["commit_dirty"],
        "commit_changes": fragments_manifest.get("commit_changes", []),
        "plan_commit": plan_manifest["commit"],
        "plan_commit_dirty": plan_manifest["commit_dirty"],
        "publish_commit": publish_commit["commit"],
        "publish_commit_dirty": publish_commit["commit_dirty"],
        "ffmpeg": fragments_manifest.get("ffmpeg"),
        "aligner": aligner,
        "aligners": aligners,
        "models": models,
        "resampler_sha256": _resampler_sha256(),
        "delays": _delay_table(),
        "licences": {source: sorted(rows["licence"].unique())}
        | noise
        | _rir_licences(rows)
        | _talker_licences(work, talkers),
        "raw_sources": raw_sources,
        "samples": samples,
        "audio": _audio_of(cfg, plan, built, finished),
        "planned_shards": len(planned),
        "missing_shards": missing,
        "orphan_tars": orphans,
        "n_failed": fragments_manifest.get("n_failed"),
    }

    (root / "manifests").mkdir(parents=True, exist_ok=True)
    # Under the build lock, so that the `regenerate_shared` of another run never sees these files without their
    # manifest and reports the source as incomplete. The manifest is written last and the old one stays until then, so
    # a failure leaves the source as it was, never files without provenance. `write_parquet` writes every file aside
    # and renames them only once all are written.
    lock = _take_shared_lock(cfg.name)
    try:
        asyncio.run(write_parquet(written))
        for split in SPLITS:
            if not samples[split]:
                (root / f"{source}-{split}.parquet").unlink(missing_ok=True)
        write_json_atomic(root / "manifests" / f"{source}.json", manifest)
    finally:
        lock.unlink(missing_ok=True)
    log.info("published %d samples of %s to %s (%s)", rows.height, source, root, state)


def _audio_of(cfg: BuildConfig, plan: pl.DataFrame, built: pl.DataFrame, finished: set[str]) -> dict:
    """Per split, the hours and bytes this source planned to build and has built, and the hours of its as-is rows, so a
    build that stopped short shows how much of each dataset it holds. Planned bytes are the plan's estimate; built
    bytes are the tars of the finished shards.
    """
    data = dataset_root(cfg) / "data"
    tars: dict[str, int] = dict.fromkeys(SPLITS, 0)
    for shard in finished:
        tar = data / f"{shard}.tar"
        if tar.is_file():
            tars[shard.split("/")[1]] += tar.stat().st_size

    def hours(frame: pl.DataFrame, split: str, treatment: str | None = None) -> float:
        rows = frame.filter(pl.col("split") == split)
        rows = rows if treatment is None else rows.filter(pl.col("treatment") == treatment)
        return float(rows["duration"].sum()) / 3600

    return {
        split: {
            "planned_hours": hours(plan, split, "augmented"),
            "planned_bytes": round(hours(plan, split, "augmented") * cfg.flac_mb_per_hour * 1e6),
            "built_hours": hours(built, split),
            "built_bytes": tars[split],
            "as_is_hours": hours(plan, split, "as_is"),
        }
        for split in SPLITS
    }


def _resampler_sha256() -> str:
    # Little-endian float32 bytes, so the hash does not depend on the host's byte order.
    return hashlib.sha256(half_band_taps().astype("<f4").tobytes()).hexdigest()


def _take_shared_lock(build: str) -> Path:
    """The build-level lock, waited for up to `_SHARED_LOCK_WAIT_S`: whoever holds it is regenerating the shared files
    or writing one source's files.
    """
    deadline = time.monotonic() + _SHARED_LOCK_WAIT_S
    while True:
        try:
            return take_share_lock(f"publish-{build}")
        except SystemExit:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def regenerate_shared(cfg: BuildConfig) -> None:
    """Rebuild `manifest.json` and `README.md` from every `manifests/<source>.json`, each written atomically, under the
    build-level lock. Safe to run again at any time: after a crash between a source's publish and this call, it
    brings both files up to date.
    """
    root = dataset_root(cfg)
    cache_dir().mkdir(parents=True, exist_ok=True)
    lock = _take_shared_lock(cfg.name)
    try:
        by_source = {p.stem: json.loads(p.read_text()) for p in sorted((root / "manifests").glob("*.json"))}
        if not by_source:
            raise FileNotFoundError(f"{root / 'manifests'} has no source manifest: publish a source first")
        # Named before anything is written: a manifest of another build must not end this halfway with a KeyError.
        lacking = {s: [k for k in _SHARED_FIELDS if k not in m] for s, m in by_source.items()}
        if lacking := {s: keys for s, keys in lacking.items() if keys}:
            raise ValueError(
                "; ".join(
                    f"manifests/{s}.json lacks {', '.join(keys)}: publish {s} again" for s, keys in lacking.items()
                )
            )
        licences: dict[str, set[str]] = {}
        for m in by_source.values():
            for key, values in m["licences"].items():
                licences.setdefault(key, set()).update(values)
        # Files whose source has no manifest: a publish that was killed after it wrote them. They are in no config.
        on_disk = {m[1] for p in root.glob("*.parquet") if (m := _SOURCE_FILE.fullmatch(p.name))}
        incomplete = sorted(on_disk - by_source.keys())
        if incomplete:
            log.warning("files of %s have no manifest: publish them again", ", ".join(incomplete))
        write_json_atomic(
            root / "manifest.json",
            {
                "stage": "publish",
                "incomplete_sources": incomplete,
                "config": cfg.name,
                "state": {s: m["state"] for s, m in by_source.items()},
                "sources": {s: {k: m[k] for k in _VERSION_FIELDS} for s, m in by_source.items()},
                "samples": {s: m["samples"] for s, m in by_source.items()},
                "audio": {s: m["audio"] for s, m in by_source.items()},
                "licences": {key: sorted(values) for key, values in sorted(licences.items())},
                "resampler_sha256": _resampler_sha256(),
                "delays": _delay_table(),
            },
        )
        write_text_atomic(
            root / "README.md",
            _readme({s: [split for split in SPLITS if m["samples"][split]] for s, m in by_source.items()}),
        )
    finally:
        lock.unlink(missing_ok=True)


# The conditions whose `noise_source_ids` are speech from reserved speakers, not a noise file.
_DONOR_NOISE_CONDITIONS = ("babble", "ssn")
# What of a row says which files its talker reads took.
TALKER_COLUMNS = ("condition", "noise_source_ids", "segments", "talker_spares", "talker_used")


def _rir_ids(rows: pl.DataFrame) -> set[str]:
    """Every RIR a row reads: its room's, and those of its competing-talker segments."""
    with_segments = rows.filter(pl.col("segments").list.len() > 0)["segments"]
    return {*rows["rir_id"].drop_nulls(), *(s["rir_id"] for segments in with_segments for s in segments)} - {None}


def _noise_licences(rows: pl.DataFrame) -> dict[str, list[str]]:
    """`noise/<set>` to its licences, for every noise set a row's noise files come from (DEMAND, WHAM! and MUSAN).

    The set is the directory under `datasets/raw/` that the path points into. DEMAND and WHAM! have one licence in
    their raw manifest; MUSAN's differ per file, so its licences are those of the files the rows use.
    """
    ids = rows.filter(~pl.col("condition").is_in(_DONOR_NOISE_CONDITIONS))["noise_source_ids"].explode().drop_nulls()
    paths = sorted({i.partition("#")[0] for i in ids})
    licences: dict[str, list[str]] = {}
    for name in sorted({path.split("/")[2] for path in paths}):
        if name == "musan":
            table = musan_licences()
            used = {table[path.rpartition("/")[2].removesuffix(".wav")] for path in paths if path.split("/")[2] == name}
            licences[f"noise/{name}"] = sorted(used)
        elif licence := (read_manifest(raw_dir(name)) or {}).get("licence"):
            licences[f"noise/{name}"] = [licence]
        else:
            raise ValueError(f"the {name} manifest records no licence")
    return licences


def taken_talkers(row: Mapping) -> list[str]:
    """The file each talker read of `row` took, in read order: the primary, or the spare that `talker_used` names.
    An index that names no spare counts as the primary: `verify` reports it.
    """
    if row["segments"]:
        files = [segment["source_path"] for segment in row["segments"]]
    elif row["condition"] in _DONOR_NOISE_CONDITIONS:
        files = list(row["noise_source_ids"] or [])
    else:
        return []
    # Not strict: columns of other lengths than the reads are for `verify` to report, not to stop at.
    reads = zip(range(len(files)), row["talker_spares"] or [], row["talker_used"] or [], strict=False)
    for i, spares, used in reads:
        if 0 < used <= len(spares):
            files[i] = spares[used - 1]["source_path"]
    return files


def talker_column(rows: pl.DataFrame) -> pl.Series:
    """Per row of `rows`, the files `taken_talkers` gives, as the column `talker`."""
    taken = [taken_talkers(row) for row in rows.select(TALKER_COLUMNS).iter_rows(named=True)]
    return pl.Series("talker", taken, dtype=pl.List(pl.String))


def _talker_paths(rows: pl.DataFrame) -> set[str]:
    """The files of the reserved speakers that babble, speech-shaped noise and competing talkers read."""
    return set(talker_column(rows).explode().drop_nulls())


def _talker_licences(work: Path, paths: set[str]) -> dict[str, list[str]]:
    """`talkers/<source>` to the licences of the reserved clips whose speech the rows use, from the index stage.

    A source's licence can differ by clip (SWC by folder), so it is looked up per clip, not per source.
    """
    licences: dict[str, list[str]] = {}
    for name in sorted({path.split("/")[2] for path in paths}):
        index = asyncio.run(read_parquet(work / "index" / f"{name}.parquet", ["path", "licence"]))
        used = {p for p in paths if p.split("/")[2] == name}
        found = index.filter(pl.col("path").is_in(used))
        if missing := used - set(found["path"]):
            raise ValueError(f"{len(missing)} talker clips are not in the {name} index, first: {sorted(missing)[0]}")
        licences[f"talkers/{name}"] = sorted(found["licence"].unique())
    return licences


def _rir_licences(rows: pl.DataFrame) -> dict[str, list[str]]:
    """`rirs/<set>` to its licence, for every RIR set a row reads (BUT ReverbDB is CC BY 4.0 and needs credit).

    The set is the directory under `datasets/raw/rirs/` that `rir_id` points into; the licences are the fetcher's.
    """
    ids = _rir_ids(rows)
    if not ids:
        return {}
    licences = (read_manifest(raw_dir("rirs")) or {}).get("licences", {})
    sets = sorted({rir_id.split("/")[3] for rir_id in ids})
    if absent := [s for s in sets if s not in licences]:
        raise ValueError(f"the rirs manifest records no licence for {', '.join(absent)}")
    return {f"rirs/{s}": [licences[s]] for s in sets}


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset publish", description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    add_source_argument(parser)
    ns = parser.parse_args(args)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_publish(CONFIGS[ns.config], ns.source)
