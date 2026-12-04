# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import hashlib
import json
import shutil
import tarfile
import threading
from pathlib import Path

import polars as pl
import pytest
import yaml
from datasets import load_dataset

from build_support import (  # noqa: F401 (data_root is the fixture `data`)
    FAKE_ALIGNERS,
    FAKE_MFA_VERSION,
    FAKE_MODELS,
    PLAN_COMMIT,
    build,
    data_root,
    make_build,
    only_big,
    silence_the_competing_primary,
    write_plan,
)
from openvad_train.dataset import parquet_io, provenance, publish
from openvad_train.dataset.audio import load_audio
from openvad_train.dataset.config import FULL, SLICE, BuildConfig, config_hash, dataset_root, work_dir
from openvad_train.dataset.construct import PlanMismatch, run_construct
from openvad_train.dataset.labels import rasterise
from openvad_train.dataset.parquet_io import read_parquet
from openvad_train.dataset.plan import PLAN_SCHEMA, draw_sample
from openvad_train.dataset.publish import (
    PLAN_ONLY,
    _noise_licences,
    _rir_licences,
    _talker_licences,
    _talker_paths,
    regenerate_shared,
    run_publish,
)
from openvad_train.dataset.schema import Clip, Timing
from openvad_train.design_resampler import coefficients
from openvad_train.raw import file_hash, raw_digest, read_manifest, take_share_lock
from openvad_train.sources.musan.fetch import musan_licences


@pytest.fixture
def built(data) -> BuildConfig:
    return build(data)


@pytest.fixture
def built_with_as_is(data) -> BuildConfig:
    return build(data, as_is=True)


def frame(cfg: BuildConfig, name: str) -> pl.DataFrame:
    """`name` (a split or `index`) over every published source, by rank where the file has one."""
    parts = [asyncio.run(read_parquet(p)) for p in sorted(dataset_root(cfg).glob(f"*-{name}.parquet"))]
    both = pl.concat(parts)
    return both.sort("rank", "sample_id") if "rank" in both.columns else both


def source_manifest(cfg: BuildConfig, source: str) -> dict:
    return json.loads((dataset_root(cfg) / "manifests" / f"{source}.json").read_text())


def shared_manifest(cfg: BuildConfig) -> dict:
    manifest = read_manifest(dataset_root(cfg))
    assert manifest is not None
    return manifest


def readme_configs(cfg: BuildConfig) -> list[dict]:
    """The `configs` of the README's YAML front matter, read with the library that reads it for Hugging Face."""
    return yaml.safe_load((dataset_root(cfg) / "README.md").read_text().split("---")[1])["configs"]


def test_load_dataset_gives_splits_with_pointers(built, data):
    ds = load_dataset(str(dataset_root(built)), cache_dir=str(data / "hf-cache"))
    assert set(ds) == {"train", "validation", "test"}
    row = ds["train"][0]
    assert not row["audio_filepath"].startswith("/")
    assert len(row["labels"]) == round(len(load_audio(row)) / 160)


def test_every_published_pointer_decodes_to_its_labels(built_with_as_is):
    for split in ("train", "validation", "test"):
        for row in frame(built_with_as_is, split).iter_rows(named=True):
            assert round(len(load_audio(row)) / 160) == len(row["labels"]), row["sample_id"]


def test_as_is_points_into_raw_and_copies_nothing(built_with_as_is):
    cfg = built_with_as_is
    train = frame(cfg, "train")
    as_is = train.filter(pl.col("treatment") == "as_is")
    assert as_is.height == 2
    assert as_is["audio_filepath"].str.starts_with("datasets/raw/").all()
    members: set[str] = set()
    for path in (dataset_root(cfg) / "data").rglob("*.tar"):
        with tarfile.open(path) as tar:
            members |= {m.name.removesuffix(".flac") for m in tar.getmembers()}
    assert members.isdisjoint(set(as_is["sample_id"]))
    assert not list((dataset_root(cfg) / "data").glob("ami*"))
    assert not list((dataset_root(cfg) / "data").rglob("a0*"))


def test_publish_keeps_whole_plan_rows_only_of_the_rows_it_publishes_from_the_plan(data, monkeypatch):
    # The other published rows come from the fragments: of the plan they need only what is counted below.
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    kept, collect = [], publish.collect_parquet_hashed

    def recording(path, *queries):
        frames, digest = collect(path, *queries)
        kept.append(frames)
        return frames, digest

    monkeypatch.setattr(publish, "collect_parquet_hashed", recording)
    run_publish(cfg)
    assert len(kept) == len(cfg.sources)
    for whole, counted in kept:
        assert set(whole.columns) == set(PLAN_SCHEMA)
        assert set(whole["treatment"]) <= {"as_is"}
        assert set(counted.columns) == {"shard", "split", "treatment", "duration"}


def test_as_is_labels_are_the_plan_intervals_at_g_from_the_start(built_with_as_is):
    row = frame(built_with_as_is, "train").filter(pl.col("sample_id") == "ami/a0").row(0, named=True)
    assert row["labels"] == rasterise([(500, 1500), (2000, 3000)], [], 4 * 16000).tolist()


def test_frame_labels_keep_a_gap_under_g_after_publish(built_with_as_is):
    row = frame(built_with_as_is, "train").filter(pl.col("sample_id") == "librivad/l0").row(0, named=True)
    assert row["gap_ms"] == 0
    assert row["labels"][100:110] == [0] * 10
    assert row["labels"] == rasterise([(300, 1000), (1100, 2700)], [], 3 * 16000).tolist()


def test_as_is_labels_built_in_chunks_are_those_built_at_once(monkeypatch):
    clips = [
        Clip(f"a{i}", "ami", "en", "s", "train", "datasets/raw/ami/a.wav", 0.0, 1.0 + i, "x", None) for i in range(5)
    ]
    timings = [Timing(c.clip_id, "word", [(100 * i, 100 * i + 300)], [], None, "t") for i, c in enumerate(clips)]
    rows = pl.DataFrame([draw_sample(c, t, SLICE) for c, t in zip(clips, timings, strict=True)], schema=PLAN_SCHEMA)
    at_once = publish._as_is_with_labels(rows)
    monkeypatch.setattr(publish, "_LABEL_ROWS", 2)
    in_chunks = publish._as_is_with_labels(rows)
    assert in_chunks.equals(at_once)
    assert in_chunks.schema["labels"] == PLAN_SCHEMA["labels"]
    assert publish._as_is_with_labels(rows.head(0)).schema == rows.schema


def test_an_as_is_row_keeps_its_mask_and_closes_a_gap_under_g():
    clip = Clip("a0", "ami", "en", "s", "train", "datasets/raw/ami/a.wav", 0.0, 1.0, "x", None)
    timing = Timing("a0", "word", [(100, 300), (400, 500)], [(700, 800)], None, "t")
    row = draw_sample(clip, timing, SLICE)
    labels = publish._as_is_with_labels(pl.DataFrame([row], schema=PLAN_SCHEMA))["labels"].to_list()[0]
    # The 100 ms gap is under G = 200 ms, so the words are one block; the mask frames are 2.
    assert labels == [0] * 10 + [1] * 40 + [0] * 20 + [2] * 10 + [0] * 20


def test_plan_only_columns_are_dropped_and_dither_stays(built_with_as_is):
    expected = [c for c in PLAN_SCHEMA if c not in PLAN_ONLY]
    for split in ("train", "validation", "test"):
        assert frame(built_with_as_is, split).columns == expected
    assert "dither_dbfs" in expected
    assert frame(built_with_as_is, "train").filter(pl.col("sample_id") == "swc/c0")["dither_dbfs"].item() == -80.0


def test_splits_hold_their_own_samples_in_rank_order(built_with_as_is):
    train = frame(built_with_as_is, "train")
    assert sorted(train["sample_id"]) == ["ami/a0", "librivad/l0", "swc/c0", "swc/c1", "swc/c2"]
    assert train["rank"].is_sorted()
    assert frame(built_with_as_is, "validation")["sample_id"].sort().to_list() == ["ami/a1", "swc/c3"]


def test_index_has_each_sample_once(built_with_as_is):
    index = frame(built_with_as_is, "index")
    assert index["sample_id"].n_unique() == index.height == 9
    assert sorted(index["source"].unique()) == ["ami", "librivad", "swc"]
    assert index.columns == ["sample_id", "split", "in_small", "in_medium", "source", "treatment", "audio_filepath"]


def test_split_files_and_the_index_carry_the_flags_of_the_plan_in_every_split(built_with_as_is):
    cfg = built_with_as_is
    index = frame(cfg, "index")
    for name in ("train", "validation", "test", "index"):
        found = frame(cfg, name)
        assert found["in_small"].null_count() == found["in_medium"].null_count() == 0, name
        if name != "index":
            # The flags `build_support.tiers` gives each split.
            assert found["in_small"].to_list() == [name == "train"] * found.height
            assert found["in_medium"].to_list() == [name != "test"] * found.height
            same = found.join(index, on="sample_id", suffix="_index")
            assert same.height == found.height
            assert same["in_small"].to_list() == same["in_small_index"].to_list()
            assert same["in_medium"].to_list() == same["in_medium_index"].to_list()
    assert "small_hours" not in shared_manifest(cfg)


def test_the_readme_defines_small_and_medium_by_their_flags_in_every_split(built):
    body = (dataset_root(built) / "README.md").read_text().split("---")[2]
    assert 'ds.filter(lambda r: r["in_small"])' in body
    assert 'ds.filter(lambda r: r["in_medium"])' in body
    big = "Big is every row, once every source with planned rows has a `manifests/<source>.json` whose `complete_tiers`"
    big += " holds `big`"
    assert big in " ".join(body.split())
    assert "holds a tier once every shard of that tier and of the smaller ones is built" in " ".join(body.split())
    assert 'ds["train"]' not in body


def test_a_complete_source_is_marked_complete(built):
    manifest = source_manifest(built, "swc")
    assert (manifest["state"], manifest["missing_shards"], manifest["orphan_tars"]) == ("complete", [], [])
    assert manifest["samples"] == {"train": 3, "validation": 1, "test": 1}
    assert shared_manifest(built)["state"] == {"swc": "complete"}


def test_publish_complete_build(built_with_as_is):
    assert source_manifest(built_with_as_is, "swc")["complete_tiers"] == ["small", "medium", "big"]
    # No augmented row, so no shard of any tier is missing.
    assert source_manifest(built_with_as_is, "ami")["complete_tiers"] == ["small", "medium", "big"]


def test_publish_after_tier_medium(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1, tier="medium")
    run_publish(cfg)
    manifest = source_manifest(cfg, "swc")
    assert (manifest["state"], manifest["missing_shards"]) == ("interim", ["swc/test/big/00000"])
    assert manifest["complete_tiers"] == ["small", "medium"]
    plan = asyncio.run(read_parquet(work_dir(cfg) / "plan/swc.parquet"))
    medium = plan.filter(pl.col("in_medium") & (pl.col("treatment") == "augmented"))["sample_id"]
    assert sorted(frame(cfg, "index")["sample_id"]) == sorted(medium) == ["swc/c0", "swc/c1", "swc/c2", "swc/c3"]


def test_a_missing_medium_shard_leaves_only_small_whole(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    (work_dir(cfg) / "fragments/swc/validation/medium/00000.parquet").unlink()
    run_publish(cfg)
    assert source_manifest(cfg, "swc")["complete_tiers"] == ["small"]


def test_a_source_with_no_shard_of_the_built_tiers_is_skipped_and_the_others_still_publish(data, caplog):
    cfg = only_big(data, as_is=True)
    assert cfg.sources[0] == "swc"  # so a raise for it would leave every other source unpublished
    run_construct(cfg, workers=1, tier="medium")
    run_publish(cfg)
    assert "swc: no shard of the built tiers exists" in caplog.text
    assert sorted(shared_manifest(cfg)["state"]) == ["ami", "librivad"]
    assert not list(dataset_root(cfg).glob("swc-*.parquet"))
    assert not (dataset_root(cfg) / "manifests/swc.json").exists()


@pytest.mark.parametrize(
    "case", ["never constructed", "planned again since construct", "unfinished fragment", "published before"]
)
def test_a_source_with_nothing_to_publish_is_refused_unless_construct_just_built_no_shard_of_it(data, case):
    cfg = only_big(data)
    if case == "planned again since construct":
        run_construct(cfg, workers=1, tier="medium")
        write_plan(cfg, asyncio.run(read_parquet(work_dir(cfg) / "plan/swc.parquet")).head(-1).to_dicts())
    elif case != "never constructed":
        run_construct(cfg, workers=1)
        if case == "published before":
            run_publish(cfg)
            for fragment in (work_dir(cfg) / "fragments/swc").rglob("*.parquet"):
                fragment.unlink()
        else:
            shutil.rmtree(dataset_root(cfg) / "data/swc")
    with pytest.raises(ValueError, match="nothing to publish"):
        run_publish(cfg)
    assert (dataset_root(cfg) / "manifests/swc.json").exists() == (case == "published before")


def test_partial_build_is_marked_interim_and_publishes_only_finished_shards(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    (work_dir(cfg) / "fragments/swc/train/small/00001.parquet").unlink()
    run_publish(cfg)
    manifest = source_manifest(cfg, "swc")
    assert manifest["state"] == "interim"
    assert manifest["missing_shards"] == ["swc/train/small/00001"]
    assert manifest["complete_tiers"] == []
    # The tar is still there: an orphan, reported and not published.
    assert manifest["orphan_tars"] == ["swc/train/small/00001"]
    assert (dataset_root(cfg) / "data/swc/train/small/00001.tar").exists()
    assert sorted(frame(cfg, "train")["sample_id"]) == ["swc/c0", "swc/c1"]
    assert "swc/c2" not in frame(cfg, "index")["sample_id"].to_list()


@pytest.mark.parametrize("gone", ["tar", "sidecar", "truncated"])
def test_a_fragment_without_its_whole_tar_or_its_sidecar_is_not_published(data, gone):
    # Review finding 6: publish counts a shard as finished as `construct` does, not by its fragment alone.
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    tar = dataset_root(cfg) / "data/swc/train/small/00001.tar"
    if gone == "tar":
        tar.unlink()
    elif gone == "sidecar":
        tar.with_name(tar.name + ".sha256").unlink()
    else:
        tar.write_bytes(tar.read_bytes()[:100])
    run_publish(cfg)
    manifest = source_manifest(cfg, "swc")
    assert (manifest["state"], manifest["missing_shards"]) == ("interim", ["swc/train/small/00001"])
    assert sorted(frame(cfg, "train")["sample_id"]) == ["swc/c0", "swc/c1"]


def test_a_finished_shard_whose_rows_and_failures_do_not_add_up_to_the_plan_is_refused(data):
    # A fragment that lost a row (its last pointer intact) and has no failure for it is not the shard construct built.
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    fragment = work_dir(cfg) / "fragments/swc/train/small/00000.parquet"
    asyncio.run(parquet_io.write_parquet({fragment: asyncio.run(read_parquet(fragment)).tail(1).lazy()}))
    with pytest.raises(ValueError, match=r"swc/train/small/00000: 1 rows and 0 failures, the plan has 2"):
        run_publish(cfg)
    assert not (dataset_root(cfg) / "manifests/swc.json").exists()


def test_working_files_are_not_fragments(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    fragments = work_dir(cfg) / "fragments/swc"
    (fragments / "train/small/00002.parquet.tmp").write_bytes(b"half a file")
    (fragments / "train/small/00002.failures.jsonl").write_text("{}\n")
    run_publish(cfg)
    manifest = source_manifest(cfg, "swc")
    assert (manifest["state"], manifest["samples"]["train"]) == ("complete", 3)


def test_a_source_manifest_records_provenance(built_with_as_is, data):
    m = source_manifest(built_with_as_is, "swc")
    assert {"plan_version", "global_seed", "commit", "ffmpeg", "resampler_sha256", "delays", "licences"} <= set(m)
    # Computed from the design taps, not from the bindings the manifest reads them through.
    assert m["resampler_sha256"] == hashlib.sha256(coefficients().astype("<f4").tobytes()).hexdigest()
    assert m["ffmpeg"]["version"]
    assert "delays_ms" in m["delays"]
    assert m["licences"] == {"noise/demand": ["CC BY-SA 3.0"], "swc": ["CC0"]}
    assert set(m["raw_sources"]) == {"demand", "swc"}
    for name, digest in m["raw_sources"].items():
        assert digest == raw_digest(data / "datasets/raw" / name)
    assert shared_manifest(built_with_as_is)["licences"] == {
        "ami": ["CC0"],
        "librivad": ["CC0"],
        "noise/demand": ["CC BY-SA 3.0"],
        "swc": ["CC0"],
    }


def test_publish_refuses_a_raw_tree_that_changed_since_index(data):
    # Review finding 5: the digest index recorded must still be the raw manifest's at publish (a re-fetch changes it).
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    index_manifest = work_dir(cfg) / "index/swc.manifest.json"
    index_manifest.write_text(json.dumps({"stage": "index", "raw_tree_sha256": "0" * 64}))
    with pytest.raises(ValueError, match=r"swc: the raw tree digest is .*, index recorded 0{64}: re-index"):
        run_publish(cfg)
    # An index without the digest is refused by the same mismatch.
    index_manifest.write_text(json.dumps({"stage": "index"}))
    with pytest.raises(ValueError, match=r"swc: the raw tree digest is .*, index recorded None: re-index"):
        run_publish(cfg)
    index_manifest.unlink()
    with pytest.raises(FileNotFoundError, match="run the index stage for swc"):
        run_publish(cfg)
    assert not (dataset_root(cfg) / "manifests/swc.json").exists()
    index_manifest.write_text(json.dumps({"stage": "index", "raw_tree_sha256": raw_digest(data / "datasets/raw/swc")}))
    run_publish(cfg)


def test_manifest_records_the_librivad_val_hash_when_a_row_reads_that_tree(data):
    cfg = build(data, as_is=True, val=True)
    m = source_manifest(cfg, "librivad")
    assert set(m["raw_sources"]) == {"demand", "librivad", "librivad-val"}
    assert "librivad-val" not in source_manifest(cfg, "swc")["raw_sources"]
    assert m["raw_sources"]["librivad-val"] == raw_digest(data / "datasets/raw/librivad-val")
    assert "librivad-val" not in shared_manifest(cfg)["licences"]


def test_manifest_records_the_rirs_hash_when_a_row_has_a_room(data):
    cfg = build(data, room=True)
    m = source_manifest(cfg, "swc")
    assert set(m["raw_sources"]) == {"demand", "rirs", "swc"}
    assert m["raw_sources"]["rirs"] == raw_digest(data / "datasets/raw/rirs")


def test_a_row_with_a_room_lists_its_rir_set_and_licence(data):
    m = source_manifest(build(data, room=True), "swc")
    assert m["licences"] == {"noise/demand": ["CC BY-SA 3.0"], "rirs/but": ["CC BY 4.0"], "swc": ["CC0"]}


def test_a_rir_set_without_a_recorded_licence_fails(data):
    cfg = build(data, room=True)
    (data / "datasets/raw/rirs/manifest.json").write_text(
        json.dumps({"dataset": "rirs", "licences": {}, "tree_sha256": "f" * 64})
    )
    with pytest.raises(ValueError, match="no licence for but"):
        run_publish(cfg)


def test_a_missing_rirs_manifest_fails_when_a_row_has_a_room(data):
    cfg = build(data, room=True)
    (data / "datasets/raw/rirs/manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="rirs"):
        run_publish(cfg)


def test_a_missing_librivad_val_manifest_fails_when_a_row_reads_that_tree(data):
    cfg = make_build(data, as_is=True, val=True)
    (data / "datasets/raw/librivad-val/manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="librivad-val"):
        run_publish(cfg, ["librivad"])


def test_publish_copies_the_commits_of_plan_and_construct_and_records_its_own(data, monkeypatch):
    # Review finding 5: shards built over weeks are stamped with the commit that built them, not the one that merged.
    states = iter([("plan0", False), ("construct0", True)])
    monkeypatch.setattr(provenance, "git_state", lambda _repo: next(states))
    cfg = make_build(data)
    manifest_path = work_dir(cfg) / "plan/swc.manifest.json"
    plan_manifest = json.loads(manifest_path.read_text()) | provenance.commit_state(cfg, "plan")
    manifest_path.write_text(json.dumps(plan_manifest))
    run_construct(cfg, workers=1)
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("publish0", False))
    run_publish(cfg)
    m = source_manifest(cfg, "swc")
    assert (m["commit"], m["commit_dirty"], m["commit_changes"]) == ("construct0", True, [])
    assert (m["plan_commit"], m["plan_commit_dirty"]) == ("plan0", False)
    assert (m["publish_commit"], m["publish_commit_dirty"]) == ("publish0", False)
    assert (shared_manifest(cfg)["sources"]["swc"]["commit"]) == "construct0"


def test_a_source_that_construct_never_ran_on_records_the_commit_of_plan(data):
    cfg = make_build(data, as_is=True)
    run_publish(cfg, ["ami"])
    m = source_manifest(cfg, "ami")
    assert (m["commit"], m["commit_dirty"], m["commit_changes"]) == (*PLAN_COMMIT.values(), [])


def test_publish_of_the_full_build_refuses_a_dirty_tree(data, monkeypatch):
    # Fix round 1: publish computes the as-is labels, so the full build publishes only from the clean signed tag.
    cfg = dataclasses.replace(make_build(data), name=FULL.name)
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("c0", True))
    monkeypatch.setattr(provenance, "status_lines", lambda _repo: [" M plan.py"])
    with pytest.raises(
        provenance.ProvenanceError, match=r"publish of openvad-v1 .*c0 has uncommitted changes.*\n   M plan\.py"
    ):
        run_publish(cfg)


def test_a_missing_raw_manifest_fails_before_any_file_is_written(data):
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    (data / "datasets/raw/ami/manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="ami"):
        run_publish(cfg, ["ami"])
    assert not list(dataset_root(cfg).glob("ami-*"))


def test_readme_names_each_sources_files_and_no_data_directory(built_with_as_is):
    readme = (dataset_root(built_with_as_is) / "README.md").read_text()
    assert "path: swc-train.parquet" in readme
    assert "data/" not in readme.split("---")[1]


def test_publish_with_no_rows_refuses_and_leaves_a_good_set_alone(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    run_publish(cfg)
    root = dataset_root(cfg)
    before = {p.name: p.read_bytes() for p in root.rglob("*.*")}
    shutil.rmtree(work_dir(cfg) / "fragments")
    with pytest.raises(ValueError, match="nothing to publish"):
        run_publish(cfg)
    assert {p.name: p.read_bytes() for p in root.rglob("*.*")} == before


def test_fragments_of_an_older_plan_are_refused_before_anything_is_written(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    run_publish(cfg)
    root = dataset_root(cfg)
    before = {p.name: p.read_bytes() for p in root.rglob("*.*")}
    plan_path = work_dir(cfg) / "plan/swc.parquet"
    asyncio.run(parquet_io.write_parquet({plan_path: asyncio.run(read_parquet(plan_path)).head(4).lazy()}))
    with pytest.raises(PlanMismatch, match="plan_sha256"):
        run_publish(cfg)
    assert {p.name: p.read_bytes() for p in root.rglob("*.*")} == before


def test_publish_stamps_the_hash_of_the_plan_bytes_it_read(data, monkeypatch):
    # Review finding 9: the hash compared with the shards and recorded is that of the plan the rows come from.
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    plan_path = work_dir(cfg) / "plan/swc.parquet"
    read = file_hash(plan_path, "sha256")
    fragments_dir = publish.fragments_dir

    def replan(*args):
        asyncio.run(parquet_io.write_parquet({plan_path: asyncio.run(read_parquet(plan_path)).head(4).lazy()}))
        return fragments_dir(*args)

    monkeypatch.setattr(publish, "fragments_dir", replan)
    run_publish(cfg)
    assert file_hash(plan_path, "sha256") != read
    assert json.loads((dataset_root(cfg) / "manifests/swc.json").read_text())["plan_sha256"] == read


def stamp(cfg, name: str, digest: str | None, **by_source: str | None) -> None:
    """`plan/<name>.json` with `digest` as its `<name>_sha256`, and the one that each plan manifest records: `digest`
    unless `by_source` says otherwise. None leaves the file or the key out."""
    plan, key = work_dir(cfg) / "plan", f"{name}_sha256"
    (plan / f"{name}.json").unlink(missing_ok=True)
    if digest is not None:
        (plan / f"{name}.json").write_text(json.dumps({"stage": "plan", key: digest}))
    for source in cfg.sources:
        path = plan / f"{source}.manifest.json"
        manifest = {k: v for k, v in json.loads(path.read_text()).items() if k != key}
        if (own := by_source.get(source, digest)) is not None:
            manifest[key] = own
        path.write_text(json.dumps(manifest))


def stamp_resplit(cfg, digest: str | None, **by_source: str | None) -> None:
    stamp(cfg, "resplit", digest, **by_source)


def stamp_tiers(cfg, digest: str | None, **by_source: str | None) -> None:
    stamp(cfg, "tiers", digest, **by_source)


def test_a_source_planned_under_another_resplit_than_the_plan_has_is_refused_before_anything_is_written(data):
    # `plan` of one source rewrites `resplit.json`; a source planned before still holds the moves of the old one.
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    stamp_resplit(cfg, "ab" * 32)
    run_publish(cfg)
    root = dataset_root(cfg)
    before = {p.name: p.read_bytes() for p in root.rglob("*.*")}
    stamp_resplit(cfg, "cd" * 32, swc="ab" * 32)
    with pytest.raises(PlanMismatch, match=r"swc plan was made with re-split '(ab)+', .* '(cd)+': rerun plan"):
        run_publish(cfg)
    assert {p.name: p.read_bytes() for p in root.rglob("*.*")} == before
    stamp_resplit(cfg, "cd" * 32)
    run_publish(cfg)


def test_a_source_planned_under_another_tier_selection_than_the_plan_has_is_refused_before_anything_is_written(data):
    # A source re-aligned and planned alone: the re-split can stay while the tiers of its languages move.
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    stamp_resplit(cfg, "ab" * 32)
    stamp_tiers(cfg, "ef" * 32)
    run_publish(cfg)
    root = dataset_root(cfg)
    before = {p.name: p.read_bytes() for p in root.rglob("*.*")}
    stamp_tiers(cfg, "12" * 32, swc="ef" * 32)
    with pytest.raises(PlanMismatch, match=r"swc plan was made with tier selection '(ef)+', .* '(12)+': rerun plan"):
        run_publish(cfg)
    assert {p.name: p.read_bytes() for p in root.rglob("*.*")} == before
    stamp_tiers(cfg, "12" * 32)
    run_publish(cfg)


@pytest.mark.parametrize(
    ("stamper", "label"), [(stamp_resplit, "re-split"), (stamp_tiers, "tier selection")], ids=["resplit", "tiers"]
)
@pytest.mark.parametrize(("digest", "swc"), [(None, "ab" * 32), ("ab" * 32, None), (None, None)])
def test_a_plan_whose_digest_is_missing_on_either_side_or_both_is_refused(data, stamper, label, digest, swc):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    stamper(cfg, digest, swc=swc)
    with pytest.raises(PlanMismatch, match=f"made with {label}"):
        run_publish(cfg)


@pytest.mark.parametrize(
    ("stamper", "name"), [(stamp_resplit, "resplit"), (stamp_tiers, "tiers")], ids=["resplit", "tiers"]
)
def test_a_source_manifest_records_the_digest_of_its_plan(data, stamper, name):
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    # Not the digest `write_plan` stamps on both, or a copy of the other key would pass.
    stamper(cfg, "cd" * 32)
    run_publish(cfg)
    assert {source_manifest(cfg, s)[f"{name}_sha256"] for s in cfg.sources} == {"cd" * 32}


@pytest.mark.parametrize("key", ["commit", "commit_dirty"])
def test_a_plan_manifest_without_a_commit_is_refused_before_anything_is_written(data, key):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    path = work_dir(cfg) / "plan/swc.manifest.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != key}))
    with pytest.raises(PlanMismatch, match=f"the swc plan records no {key}: rerun plan"):
        run_publish(cfg)
    assert not (dataset_root(cfg) / "swc-train.parquet").exists()


def test_a_plan_of_another_version_is_refused(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    with pytest.raises(PlanMismatch, match="plan_version"):
        run_publish(dataclasses.replace(cfg, plan_version="v3"))
    assert not (dataset_root(cfg) / "swc-train.parquet").exists()


def test_a_fragment_outside_the_plan_is_refused(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    fragments = work_dir(cfg) / "fragments/swc"
    shutil.copy(fragments / "train/small/00001.parquet", fragments / "train/small/00007.parquet")
    with pytest.raises(PlanMismatch, match="swc/train/small/00007"):
        run_publish(cfg)
    assert not (dataset_root(cfg) / "swc-train.parquet").exists()


def test_shards_without_a_fragments_manifest_are_refused(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    (work_dir(cfg) / "fragments/swc/manifest.json").unlink()
    with pytest.raises(PlanMismatch, match="no manifest"):
        run_publish(cfg)


@pytest.mark.parametrize("key", ["plan_sha256", "config_sha256", "global_seed"])
def test_shards_built_from_another_plan_than_the_one_it_made_are_refused(data, key):
    # A re-plan rewrites the plan and its manifest, so only the manifest of the shards still names the old plan.
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    path = work_dir(cfg) / "fragments/swc/manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {key: "other"}))
    with pytest.raises(PlanMismatch, match=rf"{key} differ between the plan and the shards"):
        run_publish(cfg)
    assert not (dataset_root(cfg) / "swc-train.parquet").exists()


@pytest.mark.parametrize("source", ["ami", "swc"])
def test_a_plan_file_that_is_not_the_one_its_manifest_hashed_is_refused_for_as_is_sources_too(data, source):
    # `ami` has no shard to compare with the fragments; the plan file is still the one `plan` hashed, or it is not.
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    path = work_dir(cfg) / f"plan/{source}.manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps(manifest | {"plan_sha256": "0" * 64}))
    with pytest.raises(PlanMismatch, match=f"the {source} plan has plan_sha256 '0+'"):
        run_publish(cfg, [source])
    path.write_text(json.dumps({k: v for k, v in manifest.items() if k != "plan_sha256"}))
    with pytest.raises(PlanMismatch, match=f"the {source} plan has plan_sha256 None"):
        run_publish(cfg, [source])


def test_publish_refuses_without_a_plan(data):
    cfg = make_build(data)
    (work_dir(cfg) / "plan/swc.manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="plan stage"):
        run_publish(cfg)


def test_a_rerun_gives_the_same_files(built):
    root = dataset_root(built)
    before = {p.name: p.read_bytes() for p in root.glob("*.parquet")}
    manifests = {p.name: p.read_bytes() for p in root.glob("*.json")}
    run_publish(built)
    assert {p.name: p.read_bytes() for p in root.glob("*.parquet")} == before
    assert {p.name: p.read_bytes() for p in root.glob("*.json")} == manifests


@pytest.fixture
def constructed(data) -> BuildConfig:
    """A planned and constructed build of swc, ami and librivad, with nothing published yet."""
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    return cfg


def names(cfg: BuildConfig) -> set[str]:
    return {p.name for p in dataset_root(cfg).glob("*.parquet")}


def readme_config(cfg: BuildConfig, name: str) -> dict:
    (found,) = [c for c in readme_configs(cfg) if c["config_name"] == name]
    return found


def test_publish_of_one_source_writes_its_split_files_index_and_manifest(constructed):
    run_publish(constructed, ["swc"])
    assert names(constructed) == {f"swc-{s}.parquet" for s in ("train", "validation", "test", "index")}
    assert (dataset_root(constructed) / "manifests/swc.json").is_file()
    assert set(frame(constructed, "train")["source"]) == {"swc"}


def test_a_source_without_a_split_gets_no_file_for_it(constructed):
    run_publish(constructed, ["ami"])  # ami has no test rows
    assert "ami-test.parquet" not in names(constructed)
    assert [d["split"] for d in readme_config(constructed, "ami")["data_files"]] == ["train", "validation"]
    assert source_manifest(constructed, "ami")["samples"] == {"train": 1, "validation": 1, "test": 0}


def test_a_split_that_loses_all_its_rows_loses_its_file(constructed):
    run_publish(constructed, ["swc"])
    (work_dir(constructed) / "fragments/swc/validation/medium/00000.parquet").unlink()
    run_publish(constructed, ["swc"])
    assert "swc-validation.parquet" not in names(constructed)
    assert "validation" not in [d["split"] for d in readme_config(constructed, "swc")["data_files"]]


def test_the_source_manifest_records_versions_and_the_aligner(constructed):
    run_publish(constructed, ["swc", "ami"])
    m = source_manifest(constructed, "swc")
    assert m["config_sha256"] == config_hash(constructed)
    assert m["plan_sha256"] == file_hash(work_dir(constructed) / "plan/swc.parquet", "sha256")
    assert m["aligner"]["mfa"] == FAKE_MFA_VERSION
    # A language that was not aligned has no models.
    assert m["models"] == {"de": FAKE_MODELS}
    assert m["aligners"] == {"de": FAKE_ALIGNERS}  # the MFA of each language, where `aligner` is the last run's
    assert (m["plan_version"], m["global_seed"], m["config"], m["source"]) == ("v2", 0, "test-build", "swc")
    ami = source_manifest(constructed, "ami")
    assert (ami["aligner"], ami["models"], ami["aligners"]) == (None, None, None)


def test_an_interim_source_records_built_and_planned_hours_and_bytes_per_split(constructed):
    work = work_dir(constructed)
    (work / "fragments/swc/train/small/00001.parquet").unlink()
    run_publish(constructed, ["swc", "ami"])
    train = source_manifest(constructed, "swc")["audio"]["train"]
    plan = asyncio.run(read_parquet(work / "plan/swc.parquet")).filter(split="train")
    # c0 and c1 are in shard 00000, c2 in the shard without a fragment.
    assert train["planned_hours"] == pytest.approx(plan["duration"].sum() / 3600)
    assert train["built_hours"] == pytest.approx(plan.filter(shard="swc/train/small/00000")["duration"].sum() / 3600)
    assert 0 < train["built_hours"] < train["planned_hours"]
    assert train["planned_bytes"] == round(plan["duration"].sum() / 3600 * constructed.flac_mb_per_hour * 1e6)
    assert train["built_bytes"] == (dataset_root(constructed) / "data/swc/train/small/00000.tar").stat().st_size
    assert train["as_is_hours"] == 0
    # An as-is source builds nothing and plans nothing to build; its rows are counted apart.
    ami = source_manifest(constructed, "ami")["audio"]["train"]
    assert (ami["built_hours"], ami["built_bytes"], ami["planned_hours"], ami["planned_bytes"]) == (0, 0, 0, 0)
    assert ami["as_is_hours"] > 0
    audio = shared_manifest(constructed)["audio"]
    assert audio["swc"] == source_manifest(constructed, "swc")["audio"]
    assert set(audio) == {"swc", "ami"}


def test_publishing_a_new_source_leaves_the_other_sources_files_byte_equal(constructed):
    root = dataset_root(constructed)
    run_publish(constructed, ["swc"])
    before = {p: p.read_bytes() for p in [*root.glob("swc-*.parquet"), root / "manifests/swc.json"]}
    run_publish(constructed, ["ami"])
    assert before
    assert all(p.read_bytes() == b for p, b in before.items())


def test_two_publishes_both_reach_the_shared_files(constructed):
    run_publish(constructed, ["swc"])
    run_publish(constructed, ["ami"])
    manifest = shared_manifest(constructed)
    assert set(manifest["sources"]) == {"swc", "ami"}
    assert manifest["state"] == {"ami": "complete", "swc": "complete"}
    assert manifest["samples"]["ami"] == {"train": 1, "validation": 1, "test": 0}
    assert manifest["sources"]["swc"]["aligner"]["mfa"] == FAKE_MFA_VERSION
    assert {c["config_name"] for c in readme_configs(constructed)} == {"swc", "ami", "all"}


def test_a_source_whose_plan_has_no_row_is_skipped_with_a_warning_and_the_others_still_publish(constructed, caplog):
    # A `max_samples` that empties a source leaves a 0-row plan; the shared files must still list the other sources.
    plan_path = work_dir(constructed) / "plan/ami.parquet"
    asyncio.run(parquet_io.write_parquet({plan_path: asyncio.run(read_parquet(plan_path)).head(0).lazy()}))
    with caplog.at_level("WARNING"):
        run_publish(constructed)
    assert "ami" in caplog.text
    assert not (dataset_root(constructed) / "manifests/ami.json").exists()
    manifest = shared_manifest(constructed)
    assert set(manifest["sources"]) == {"swc", "librivad"}
    assert manifest["incomplete_sources"] == []
    assert {c["config_name"] for c in readme_configs(constructed)} == {"swc", "librivad", "all"}


def test_an_empty_plan_of_a_source_published_before_is_refused(constructed):
    # Skipping it would keep its old files and manifest listed, and verify would pass them.
    run_publish(constructed)
    plan_path = work_dir(constructed) / "plan/ami.parquet"
    asyncio.run(parquet_io.write_parquet({plan_path: asyncio.run(read_parquet(plan_path)).head(0).lazy()}))
    with pytest.raises(ValueError, match=r"ami.*published"):
        run_publish(constructed, ["ami"])
    assert (dataset_root(constructed) / "manifests/ami.json").is_file()


def test_the_shared_manifest_lists_each_sources_versions_and_the_build_totals(constructed):
    run_publish(constructed)
    manifest = shared_manifest(constructed)
    version_fields = {"commit", "commit_dirty", "ffmpeg", "plan_version", "global_seed", "plan_sha256"}
    assert version_fields | {"config_sha256", "aligner", "aligners", "models"} <= set(manifest["sources"]["swc"])
    assert manifest["config"] == "test-build"
    assert manifest["resampler_sha256"] == hashlib.sha256(coefficients().astype("<f4").tobytes()).hexdigest()
    assert "delays_ms" in manifest["delays"]
    assert manifest["licences"]["noise/demand"] == ["CC BY-SA 3.0"]


def test_the_all_config_is_the_default_and_lists_the_files_of_every_source_with_a_manifest(constructed):
    run_publish(constructed)
    configs = readme_configs(constructed)
    assert (configs[0]["config_name"], configs[0]["default"]) == ("all", True)
    assert {d["split"]: d["path"] for d in configs[0]["data_files"]} == {
        "train": ["ami-train.parquet", "librivad-train.parquet", "swc-train.parquet"],
        "validation": ["ami-validation.parquet", "swc-validation.parquet"],
        "test": ["librivad-test.parquet", "swc-test.parquet"],
    }
    assert all("default" not in c for c in configs[1:])


def test_a_failed_republish_leaves_the_source_as_it_was(constructed, monkeypatch):
    run_publish(constructed, ["swc"])
    root = dataset_root(constructed)
    before = {p.name: p.read_bytes() for p in [*root.glob("*"), *root.glob("manifests/*")] if p.is_file()}

    def broken(_queries):
        raise OSError("disk full")

    monkeypatch.setattr(parquet_io.pl, "collect_all_async", broken)
    with pytest.raises(OSError, match="disk full"):
        run_publish(constructed, ["swc"])
    assert {p.name: p.read_bytes() for p in [*root.glob("*"), *root.glob("manifests/*")] if p.is_file()} == before


def test_a_source_that_fails_leaves_the_shared_files_to_the_sources_already_rewritten(constructed, monkeypatch):
    run_publish(constructed, ["swc"])
    (dataset_root(constructed) / "manifest.json").unlink()  # to see the run write it again
    real = publish._publish_source

    def fails_on_ami(cfg, source):
        if source == "ami":
            raise OSError("share dropped")
        real(cfg, source)

    monkeypatch.setattr(publish, "_publish_source", fails_on_ami)
    with pytest.raises(OSError, match="share dropped"):
        run_publish(constructed, ["swc", "ami"])
    assert set(shared_manifest(constructed)["sources"]) == {"swc"}


def test_a_later_source_whose_lock_is_held_leaves_the_shared_files_to_the_sources_already_rewritten(constructed):
    run_publish(constructed, ["swc"])
    (dataset_root(constructed) / "manifest.json").unlink()
    lock = take_share_lock(f"construct-{constructed.name}-ami")  # another lane constructs ami
    try:
        with pytest.raises(SystemExit):
            run_publish(constructed, ["swc", "ami"])
    finally:
        lock.unlink(missing_ok=True)
    assert set(shared_manifest(constructed)["sources"]) == {"swc"}


def test_a_first_source_that_fails_writes_no_shared_file_and_raises_its_own_error(constructed, monkeypatch):
    def fails(_cfg, _source):
        raise OSError("share dropped")

    monkeypatch.setattr(publish, "_publish_source", fails)
    with pytest.raises(OSError, match="share dropped"):
        run_publish(constructed, ["swc"])
    assert not (dataset_root(constructed) / "manifest.json").exists()


def test_files_without_a_source_manifest_are_not_in_any_config_and_are_reported(constructed, caplog):
    run_publish(constructed, ["swc"])
    root = dataset_root(constructed)
    assert shared_manifest(constructed)["incomplete_sources"] == []
    shutil.copy(root / "swc-train.parquet", root / "x-train.parquet")
    shutil.copy(root / "swc-index.parquet", root / "x-index.parquet")
    with caplog.at_level("WARNING"):
        regenerate_shared(constructed)
    assert shared_manifest(constructed)["incomplete_sources"] == ["x"]
    assert "x" in caplog.text
    assert {c["config_name"] for c in readme_configs(constructed)} == {"swc", "all"}
    assert readme_config(constructed, "all")["data_files"][0]["path"] == ["swc-train.parquet"]
    loaded = load_dataset(str(root), "all", cache_dir=str(root.parent / "hf-cache"))
    assert loaded["train"].num_rows == 3


def test_a_missing_shared_manifest_is_rebuilt_from_the_sources(constructed):
    run_publish(constructed, ["swc"])
    root = dataset_root(constructed)
    (root / "manifest.json").unlink()
    (root / "README.md").unlink()
    regenerate_shared(constructed)
    assert set(shared_manifest(constructed)["sources"]) == {"swc"}
    assert {c["config_name"] for c in readme_configs(constructed)} == {"swc", "all"}


def test_regenerating_with_no_published_source_fails(constructed):
    with pytest.raises(FileNotFoundError, match="publish a source first"):
        regenerate_shared(constructed)


def test_a_manifest_without_aligners_is_named_and_does_not_replace_the_refusal_being_handled(data, caplog):
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    run_publish(cfg)
    root = dataset_root(cfg)
    path = root / "manifests/ami.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "aligners"}))
    shared = (root / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match=r"manifests/ami\.json lacks aligners: publish ami again"):
        regenerate_shared(cfg)
    assert (root / "manifest.json").read_bytes() == shared
    plan = work_dir(cfg) / "plan/swc.manifest.json"
    plan.write_text(json.dumps(json.loads(plan.read_text()) | {"plan_sha256": "0" * 64}))
    with pytest.raises(PlanMismatch, match="the swc plan has plan_sha256"):
        run_publish(cfg, ["swc"])
    assert "manifests/ami.json lacks aligners" in caplog.text


def test_load_dataset_reads_one_source_and_all(constructed, data):
    run_publish(constructed)
    cache = str(data / "hf-cache")
    root = str(dataset_root(constructed))
    swc = load_dataset(root, "swc", cache_dir=cache)
    every = load_dataset(root, "all", cache_dir=cache)
    assert swc["train"].num_rows == frame(constructed, "train").filter(source="swc").height == 3
    assert set(every["train"].unique("source")) == {"swc", "ami", "librivad"}
    assert every["train"].num_rows == frame(constructed, "train").height == 5
    assert set(load_dataset(root, "ami", cache_dir=cache)) == {"train", "validation"}


def test_publish_refuses_a_source_the_configuration_does_not_have(constructed):
    with pytest.raises(ValueError, match="no source 'mls'"):
        run_publish(constructed, ["mls"])


def test_a_publish_waits_for_the_shared_lock_and_then_writes(constructed):
    run_publish(constructed, ["swc"])
    lock = take_share_lock(f"publish-{constructed.name}")
    timer = threading.Timer(0.3, lambda: lock.unlink())
    timer.start()
    try:
        run_publish(constructed, ["ami"])
    finally:
        timer.join()
    assert set(shared_manifest(constructed)["sources"]) == {"swc", "ami"}


def test_a_publish_gives_up_on_a_shared_lock_that_stays_held(constructed, monkeypatch):
    monkeypatch.setattr(publish, "_SHARED_LOCK_WAIT_S", 0.0)
    run_publish(constructed, ["swc"])
    lock = take_share_lock(f"publish-{constructed.name}")
    try:
        with pytest.raises(SystemExit, match="publish-test-build"):
            regenerate_shared(constructed)
    finally:
        lock.unlink()


SEGMENT = pl.Struct({"rir_id": pl.String, "source_path": pl.String})


LICENCE_SCHEMA = {
    "condition": pl.String,
    "noise_source_ids": pl.List(pl.String),
    "segments": pl.List(SEGMENT),
    "rir_id": pl.String,
    "talker_spares": PLAN_SCHEMA["talker_spares"],
    "talker_used": PLAN_SCHEMA["talker_used"],
}


def licence_rows(*rows: tuple) -> pl.DataFrame:
    """Rows of (condition, noise_source_ids, segments, rir_id[, talker_spares, talker_used]), with the columns the
    licence tables read.
    """
    full = [(*r, [], [])[:6] for r in rows]
    return pl.DataFrame(
        {name: [r[i] for r in full] for i, name in enumerate(LICENCE_SCHEMA)},
        schema=LICENCE_SCHEMA,
    )


def write_raw_manifest(data: Path, name: str, **fields) -> None:
    (data / "datasets/raw" / name).mkdir(parents=True, exist_ok=True)
    (data / "datasets/raw" / name / "manifest.json").write_text(
        json.dumps({"dataset": name, "tree_sha256": "f" * 64} | fields)
    )


def test_noise_sets_are_listed_with_the_licence_of_their_manifest(data):
    write_raw_manifest(data, "demand", licence="CC BY-SA 3.0")
    write_raw_manifest(data, "wham", licence="CC BY-NC 4.0")
    rows = licence_rows(
        ("office", ["datasets/raw/demand/OOFFICE/ch01.wav"], [], None),
        ("city", ["datasets/raw/wham/wham_noise/tr/a.wav#1"], [], None),
        ("clean", [], [], None),
    )
    assert _noise_licences(rows) == {"noise/demand": ["CC BY-SA 3.0"], "noise/wham": ["CC BY-NC 4.0"]}


def test_musan_lists_the_licences_of_the_files_the_rows_use(data):
    table = musan_licences()
    one_per_licence = {}
    for file_id, licence in table.items():
        if file_id.startswith("noise-sound-bible"):
            one_per_licence.setdefault(licence, file_id)
    assert len(one_per_licence) >= 2
    ids = [f"datasets/raw/musan/musan/noise/sound-bible/{f}.wav" for f in one_per_licence.values()]
    got = _noise_licences(licence_rows(("nature", ids[:1], [], None), ("street", ids[1:], [], None)))
    assert got == {"noise/musan": sorted(one_per_licence)}


def test_a_noise_set_without_a_licence_in_its_manifest_fails(data):
    write_raw_manifest(data, "demand")
    with pytest.raises(ValueError, match="demand manifest records no licence"):
        _noise_licences(licence_rows(("office", ["datasets/raw/demand/OOFFICE/ch01.wav"], [], None)))


def test_the_donor_files_of_babble_ssn_and_competing_rows_are_the_talkers_not_noise(data):
    segment = {"rir_id": "datasets/raw/rirs/but/r.wav", "source_path": "datasets/raw/mls/c.flac"}
    rows = licence_rows(
        ("babble", ["datasets/raw/mls/a.flac", "datasets/raw/mls/b.flac"], [], None),
        ("ssn", ["datasets/raw/common-voice/s.mp3"], [], None),
        ("competing", [], [segment], None),
        ("clean", [], [], None),
    )
    assert _noise_licences(rows) == {}
    assert _talker_paths(rows) == {f"datasets/raw/mls/{n}.flac" for n in "abc"} | {"datasets/raw/common-voice/s.mp3"}


def test_the_talker_files_are_those_the_reads_took_not_the_silent_primaries(data):
    def spares(*names):
        return [{"source_path": f"datasets/raw/mls/{n}.flac", "source_offset_n": 0} for n in names]

    segment = {"rir_id": None, "source_path": "datasets/raw/mls/c.flac"}
    babble = ["datasets/raw/mls/a.flac", "datasets/raw/mls/b.flac"]
    rows = licence_rows(
        ("babble", babble, [], None, [spares("x"), spares("y", "z")], [0, 2]),
        ("competing", [], [segment], None, [spares("w")], [1]),
    )
    assert _talker_paths(rows) == {f"datasets/raw/mls/{n}.flac" for n in "azw"}


def test_publish_lists_the_talker_files_construct_read_and_keeps_the_record_of_them(data):
    cfg = make_build(data, room=True, kinds=True)
    silence_the_competing_primary(cfg, data)
    run_construct(cfg, workers=1)
    run_publish(cfg)  # the silent primary is not in the mls index, so listing it would fail
    assert source_manifest(cfg, "swc")["licences"]["talkers/mls"] == ["CC BY 4.0"]
    rows = {r["sample_id"]: r for r in frame(cfg, "train").iter_rows(named=True)}
    assert rows["swc/k4"]["talker_used"] == [1]
    assert rows["swc/k2"]["talker_used"] == [0] * 6
    assert rows["swc/c0"]["talker_used"] == []
    assert len(rows["swc/k4"]["talker_spares"]) == 1


def test_talkers_list_the_licences_of_the_clips_used_by_source(data):
    cfg = dataclasses.replace(SLICE, name="licence-test")
    index = work_dir(cfg) / "index"
    index.mkdir(parents=True)
    for name, clips in {
        "mls": [("datasets/raw/mls/a.flac", "CC BY 4.0"), ("datasets/raw/mls/b.flac", "CC BY 4.0"), ("x", "CC0")],
        "swc": [("datasets/raw/swc/s1.ogg", "CC BY-SA"), ("datasets/raw/swc/s2.ogg", "CC BY")],
    }.items():
        frame_ = pl.DataFrame(clips, schema={"path": pl.String, "licence": pl.String}, orient="row")
        asyncio.run(parquet_io.write_parquet({index / f"{name}.parquet": frame_.lazy()}))
    paths = {"datasets/raw/mls/a.flac", "datasets/raw/mls/b.flac", "datasets/raw/swc/s1.ogg", "datasets/raw/swc/s2.ogg"}
    assert _talker_licences(work_dir(cfg), paths) == {
        "talkers/mls": ["CC BY 4.0"],
        "talkers/swc": ["CC BY", "CC BY-SA"],
    }
    with pytest.raises(ValueError, match="not in the mls index"):
        _talker_licences(work_dir(cfg), {"datasets/raw/mls/missing.flac"})


def test_the_rirs_of_competing_segments_are_listed_with_those_of_rooms(data):
    write_raw_manifest(data, "rirs", licences={"but": "CC BY 4.0", "openslr28": "Apache-2.0"})
    rows = licence_rows(
        ("competing", [], [{"rir_id": "datasets/raw/rirs/openslr28/r.wav", "source_path": "p"}], None),
        ("clean", [], [], "datasets/raw/rirs/but/Q/rir.wav"),
    )
    assert _rir_licences(rows) == {"rirs/but": ["CC BY 4.0"], "rirs/openslr28": ["Apache-2.0"]}


def test_a_build_with_every_noise_kind_lists_every_set_and_talker_source_with_its_licence(data):
    cfg = build(data, room=True, kinds=True)
    m = source_manifest(cfg, "swc")
    assert m["licences"] == {
        "noise/demand": ["CC BY-SA 3.0"],
        "noise/musan": [musan_licences()["noise-sound-bible-0003"]],
        "noise/wham": ["CC BY-NC 4.0"],
        "rirs/but": ["CC BY 4.0"],
        "swc": ["CC0"],
        "talkers/mls": ["CC BY 4.0"],
    }
    assert {"demand", "musan", "wham", "mls", "rirs"} <= set(m["raw_sources"])
    assert m["samples"]["train"] == 8
    assert shared_manifest(cfg)["licences"] == m["licences"]
    train = frame(cfg, "train")
    assert {"city", "nature", "babble", "ssn", "competing"} <= set(train["condition"])
    assert all(len(r["transients"]) == 1 for r in train.iter_rows(named=True) if r["sample_id"] >= "swc/k")


def test_a_fleurs_row_with_donor_talkers_lists_the_donor_source(data):
    write_raw_manifest(data, "common-voice", licence="CC0")
    cfg = dataclasses.replace(SLICE, name="fleurs-licence")
    index = work_dir(cfg) / "index"
    index.mkdir(parents=True)
    donors = ["datasets/raw/common-voice/en/a.mp3", "datasets/raw/common-voice/en/b.mp3"]
    asyncio.run(
        parquet_io.write_parquet(
            {index / "common-voice.parquet": pl.DataFrame({"path": donors, "licence": ["CC0", "CC0"]}).lazy()}
        )
    )
    rows = licence_rows(("babble", donors, [], None)).with_columns(source=pl.lit("fleurs"))
    assert _talker_paths(rows) == set(donors)
    assert _talker_licences(work_dir(cfg), _talker_paths(rows)) == {"talkers/common-voice": ["CC0"]}
