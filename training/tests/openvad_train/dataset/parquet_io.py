# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import os
import subprocess
import sys

import polars as pl
import pytest

from openvad_train.dataset import parquet_io
from openvad_train.dataset.parquet_io import (
    collect_parquet_hashed,
    read_parquet,
    read_parquet_row,
    read_parquets,
    write_parquet,
)
from openvad_train.raw import file_hash
from polars_support import record_parquet_plans, selections


def test_parquet_round_trip_keeps_labels(tmp_path):
    p = tmp_path / "a.parquet"
    df = pl.DataFrame(
        {"sample_id": ["a"], "labels": [[0, 1, 2]]}, schema={"sample_id": pl.String, "labels": pl.List(pl.UInt8)}
    )
    asyncio.run(write_parquet({p: df.lazy()}))
    assert asyncio.run(read_parquet(p)).equals(df)


def test_read_selects_columns(tmp_path):
    p = tmp_path / "a.parquet"
    asyncio.run(write_parquet({p: pl.LazyFrame({"a": [1], "b": [2]})}))
    assert asyncio.run(read_parquet(p, ["b"])).columns == ["b"]


def test_several_files_in_one_call(tmp_path):
    frames = {tmp_path / "a.parquet": pl.LazyFrame({"a": [1]}), tmp_path / "b.parquet": pl.LazyFrame({"a": [2]})}
    asyncio.run(write_parquet(frames))
    assert [asyncio.run(read_parquet(p))["a"][0] for p in frames] == [1, 2]
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.parquet", "b.parquet"]


def test_a_failed_frame_leaves_no_file_for_itself_or_the_others(tmp_path):
    good, bad = tmp_path / "good.parquet", tmp_path / "bad.parquet"
    frames = {good: pl.LazyFrame({"a": [1]}), bad: pl.LazyFrame({"a": [1]}).select(pl.col("missing"))}
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        asyncio.run(write_parquet(frames))
    assert list(tmp_path.iterdir()) == []


def test_a_failure_while_moving_into_place_leaves_no_temporary_file(tmp_path, monkeypatch):
    def refuse(src, dst):
        raise OSError("refused")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError, match="refused"):
        asyncio.run(write_parquet({tmp_path / "a.parquet": pl.LazyFrame({"a": [1]})}))
    assert list(tmp_path.iterdir()) == []


def test_write_replaces_an_existing_file_only_on_success(tmp_path):
    p = tmp_path / "a.parquet"
    asyncio.run(write_parquet({p: pl.LazyFrame({"a": [1]})}))
    bad = pl.LazyFrame({"a": [2]}).select(pl.col("missing"))
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        asyncio.run(write_parquet({p: bad}))
    assert asyncio.run(read_parquet(p))["a"].to_list() == [1]
    asyncio.run(write_parquet({p: pl.LazyFrame({"a": [2]})}))
    assert asyncio.run(read_parquet(p))["a"].to_list() == [2]


def test_read_parquet_row_returns_one_row_as_a_dict(tmp_path):
    path = tmp_path / "a.parquet"
    asyncio.run(write_parquet({path: pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).lazy()}))
    assert asyncio.run(read_parquet_row(path, 1, ["b"])) == {"b": "y"}


def test_read_parquet_row_past_the_end_is_an_error(tmp_path):
    path = tmp_path / "a.parquet"
    asyncio.run(write_parquet({path: pl.DataFrame({"a": [1]}).lazy()}))
    with pytest.raises(IndexError, match="row 1"):
        asyncio.run(read_parquet_row(path, 1, ["a"]))


def test_reading_many_files_stays_within_the_blocking_pool(tmp_path):
    """Hundreds of drop tables on a slow share once hung `align`: every read in flight held a pool thread."""
    for i in range(700):
        pl.DataFrame({"clip_id": [str(i)], "reason": ["x"]}).write_parquet(tmp_path / f"{i:05d}.parquet")
    code = (
        "import sys, pathlib\n"
        "from openvad_train.dataset.align import DROPPED_SCHEMA, _read_tables\n"
        "paths = sorted(pathlib.Path(sys.argv[1]).glob('*.parquet'))\n"
        "print(_read_tables(paths, DROPPED_SCHEMA, ['clip_id']).height)\n"
    )
    # A pool of 16 makes the hang certain on a local disk; the default 512 needs a share slow enough to hold 512 reads.
    env = {**os.environ, "POLARS_MAX_BLOCKING_THREAD_COUNT": "16"}
    args = [sys.executable, "-c", code, str(tmp_path)]
    run = subprocess.run(args, env=env, capture_output=True, text=True, timeout=60)
    assert run.stdout.strip() == "700", run.stderr


def test_read_parquets_keeps_the_order_and_never_has_more_reads_in_flight_than_allowed(tmp_path, monkeypatch):
    paths = [tmp_path / f"{i}.parquet" for i in range(3 * parquet_io._READS_IN_FLIGHT)]
    for i, p in enumerate(paths):
        pl.DataFrame({"a": [i], "b": [0]}).write_parquet(p)
    in_flight = peak = 0
    read = parquet_io.read_parquet

    async def counting(path, columns=None, where=None):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        try:
            await asyncio.sleep(0)  # let every read the gate admits start before any finishes
            return await read(path, columns, where)
        finally:
            in_flight -= 1

    monkeypatch.setattr(parquet_io, "read_parquet", counting)
    frames = asyncio.run(read_parquets(paths, ["a"]))
    assert [f.columns for f in frames] == [["a"]] * len(paths)
    assert [f["a"][0] for f in frames] == list(range(len(paths)))
    assert peak == parquet_io._READS_IN_FLIGHT


def test_read_parquets_filters_each_file_while_it_is_read(tmp_path):
    paths = [tmp_path / f"{i}.parquet" for i in range(2)]
    for i, p in enumerate(paths):
        pl.DataFrame({"a": [i, i + 10], "b": [0, 1]}).write_parquet(p)
    frames = asyncio.run(read_parquets(paths, ["b"], pl.col("a").is_in([1, 10])))
    assert [f.to_dict(as_series=False) for f in frames] == [{"b": [1]}, {"b": [0]}]


def test_collect_parquet_hashed_runs_each_query_on_the_bytes_it_hashes(tmp_path):
    p = tmp_path / "a.parquet"
    asyncio.run(write_parquet({p: pl.LazyFrame({"a": [1, 2, 3], "b": ["x", "y", "x"]})}))
    (kept, names), digest = collect_parquet_hashed(
        p, lambda f: f.filter(pl.col("a") > 1), lambda f: f.select(pl.col("b").unique().sort())
    )
    assert kept.to_dict(as_series=False) == {"a": [2, 3], "b": ["y", "x"]}
    assert names["b"].to_list() == ["x", "y"]
    assert digest == file_hash(p, "sha256")


def test_collect_parquet_hashed_gives_each_query_its_own_scan(tmp_path, monkeypatch):
    """Queries that start alike would otherwise share one cached scan of all that their common filter keeps."""
    p = tmp_path / "a.parquet"
    asyncio.run(write_parquet({p: pl.LazyFrame({"a": [1, 2, 3], "b": ["x", "y", "x"]})}))
    plans = record_parquet_plans(monkeypatch)
    common = pl.col("b") == "x"
    collect_parquet_hashed(p, lambda f: f.filter(common & (pl.col("a") > 1)), lambda f: f.filter(common).select("b"))
    assert not any("CACHE" in plan for plan in plans)
    narrow, wide = selections(plans)
    assert 'col("a")' in narrow
    assert 'col("b")' in narrow
    assert 'col("a")' not in wide
