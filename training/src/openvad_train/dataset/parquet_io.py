# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The one module that reads and writes Parquet: asynchronous Polars, atomic per file."""

import asyncio
import hashlib
import io
import os
from collections.abc import Callable
from pathlib import Path

import polars as pl


# Every `collect_async` in flight holds a thread of Polars' blocking pool (`POLARS_MAX_BLOCKING_THREAD_COUNT`, 512 by
# default). With more reads in flight than the pool has threads, none can finish and the process hangs, so a fan-out
# over hundreds of files on a slow share must stay far below it.
_READS_IN_FLIGHT = 8


async def read_parquet(path: Path, columns: list[str] | None = None, where: pl.Expr | None = None) -> pl.DataFrame:
    """`path` as a frame; `where` keeps the matching rows, filtered before they are collected."""
    lazy = pl.scan_parquet(path)
    if where is not None:
        lazy = lazy.filter(where)
    if columns is not None:
        lazy = lazy.select(columns)
    return await lazy.collect_async()


def collect_parquet_hashed(
    path: Path, *queries: Callable[[pl.LazyFrame], pl.LazyFrame]
) -> tuple[list[pl.DataFrame], str]:
    """Each of `queries` run on `path` as a lazy frame, and the SHA-256 of the bytes they all read, read once:
    hashing the file in a second read would pair the rows of one file with the hash of another if it was rewritten in
    between. Each query is collected on its own, so what Polars can push of its filter and select goes into its own
    scan. One `collect_all` would give queries that start alike a shared, cached scan with only their common filter
    and every column any of them needs (common subplan elimination).

    shortcut: the file's bytes are held beside the frames while they are parsed; hash while streaming if a plan file
    ever nears the memory its frames take.
    """
    data = path.read_bytes()
    lazy = pl.scan_parquet(io.BytesIO(data))
    return [query(lazy).collect() for query in queries], hashlib.sha256(data).hexdigest()


async def read_parquets(
    paths: list[Path], columns: list[str] | None = None, where: pl.Expr | None = None
) -> list[pl.DataFrame]:
    """Each of `paths` as a frame, in order, with at most `_READS_IN_FLIGHT` reads running at once; `where` as in
    `read_parquet`.
    """
    gate = asyncio.Semaphore(_READS_IN_FLIGHT)

    async def one(path: Path) -> pl.DataFrame:
        async with gate:
            return await read_parquet(path, columns, where)

    return await asyncio.gather(*(one(p) for p in paths))


async def read_parquet_row(path: Path, row: int, columns: list[str]) -> dict:
    """One row as a dict, without decoding the rest of a file whose cells may hold whole recordings."""
    frame = await pl.scan_parquet(path).select(columns).slice(row, 1).collect_async()
    if frame.is_empty():
        raise IndexError(f"{path} has no row {row}")
    return frame.row(0, named=True)


async def write_parquet(frames: dict[Path, pl.LazyFrame]) -> None:
    """Write every frame to its path; a failure leaves no file visible at any path."""
    tmps = {path: path.with_name(path.name + ".tmp") for path in frames}
    try:
        await pl.collect_all_async([frame.sink_parquet(tmps[path], lazy=True) for path, frame in frames.items()])
        for path, tmp in tmps.items():
            os.replace(tmp, path)
    finally:
        for tmp in tmps.values():
            tmp.unlink(missing_ok=True)
