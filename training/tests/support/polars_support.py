# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""How Polars is about to run a Parquet read, for the tests of what such a read pushes into its scan."""

import polars as pl
import pytest


def record_parquet_plans(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The plan of every Parquet read run from here on in this process, explained with the flags it runs with: one
    entry for each `collect`, and one for each `collect_all` as a whole, so a scan its queries share shows as `CACHE`.
    """
    plans: list[str] = []
    collect, collect_all = pl.LazyFrame.collect, pl.collect_all

    def keep(plan: str) -> None:
        if "Parquet SCAN" in plan:
            plans.append(plan)

    def flags(kwargs: dict) -> dict:
        return {key: value for key, value in kwargs.items() if key == "optimizations"}

    def one(frame, *args, **kwargs):
        keep(frame.explain(**flags(kwargs)))
        return collect(frame, *args, **kwargs)

    def several(frames, **kwargs):
        frames = list(frames)
        keep(pl.explain_all(frames, **flags(kwargs)))
        return collect_all(frames, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", one)
    monkeypatch.setattr(pl, "collect_all", several)
    return plans


def selections(plans: list[str]) -> list[str]:
    """The filter each scan in `plans` applies while it reads, in order."""
    return [line.split("SELECTION: ")[1] for plan in plans for line in plan.splitlines() if "SELECTION: " in line]
