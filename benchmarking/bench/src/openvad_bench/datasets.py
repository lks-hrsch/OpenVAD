# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The registry of benchmark datasets: what each one is, whether it is scored, and who prepares it."""

from dataclasses import dataclass


UPSAMPLING_KEY = "upsampling"  # manifest metadata written by prepare: "none" or INTERPOLATE_2X
RESAMPLER_DELAY_KEY = "resampler_delay_ms"  # decimal string, written with INTERPOLATE_2X
INTERPOLATE_2X = "interpolate_2x"
SAMPLE_RATE_KEY = "sample_rate"  # manifest metadata the driver reads (`manifest_rate`); absent at 16 kHz


@dataclass(frozen=True)
class Dataset:
    name: str
    family: str  # the base dataset whose strata, BG-FAR and notes it uses (its own name for a base)
    rate: int  # 16_000 or 8_000: the sample rate of the audio the systems are fed
    condition: str  # "16k" | "8k" | "tel" | "tel5" | "8k-native" | "tel-native"
    scored: bool  # has a labels.parquet; `run --dataset` accepts it
    accuracy: bool  # in the selection of a bare `just bench`


DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in (
        Dataset("librivad-medium", "librivad-medium", 16_000, "16k", True, True),
        Dataset("openvad-medium", "openvad-medium", 16_000, "16k", True, True),
        Dataset("librivad-small", "librivad-small", 16_000, "16k", True, False),
        Dataset("librivad-medium-8k", "librivad-medium", 16_000, "8k", True, False),
        Dataset("librivad-medium-tel", "librivad-medium", 16_000, "tel", True, False),
        Dataset("librivad-medium-tel5", "librivad-medium", 16_000, "tel5", True, False),
        Dataset("openvad-medium-8k", "openvad-medium", 16_000, "8k", True, False),
        Dataset("openvad-medium-tel", "openvad-medium", 16_000, "tel", True, False),
        Dataset("openvad-medium-tel5", "openvad-medium", 16_000, "tel5", True, False),
        Dataset("librivad-medium-8k-native", "librivad-medium", 8_000, "8k-native", True, False),
        Dataset("librivad-medium-tel-native", "librivad-medium", 8_000, "tel-native", True, False),
        Dataset("openvad-medium-8k-native", "openvad-medium", 8_000, "8k-native", True, False),
        Dataset("openvad-medium-tel-native", "openvad-medium", 8_000, "tel-native", True, False),
        Dataset("librivad-small-8k-native", "librivad-small", 8_000, "8k-native", True, False),  # for `verify`
        Dataset("ava", "ava", 16_000, "16k", True, False),
        Dataset("simsamu", "simsamu", 16_000, "8k", True, False),  # native 8 kHz, upsampled by prepare
        Dataset("simsamu-8k-native", "simsamu", 8_000, "8k-native", True, False),  # the same, at its own rate
        Dataset("picovoice", "picovoice", 16_000, "16k", True, False),
    )
}
# fixed at import and bound by name in `__main__`, `prepare`, `schedule`, `score` and `speed`: a test that needs other
# values patches the consuming module (for example `openvad_bench.__main__.SCORED_DATASETS`), not this one
SCORED_DATASETS = tuple(n for n, d in DATASETS.items() if d.scored)
ACCURACY_DATASETS = tuple(n for n, d in DATASETS.items() if d.accuracy)
# dataset name -> importable module with `prepare(dataset: str, workers: int) -> None`; the three bases are built by
# `openvad_bench.prepare.prepare` itself
PREPARERS: dict[str, str] = {
    "librivad-medium-8k": "openvad_bench.conditions",
    "librivad-medium-tel": "openvad_bench.conditions",
    "librivad-medium-tel5": "openvad_bench.conditions",
    "openvad-medium-8k": "openvad_bench.conditions",
    "openvad-medium-tel": "openvad_bench.conditions",
    "openvad-medium-tel5": "openvad_bench.conditions",
    "librivad-medium-8k-native": "openvad_bench.conditions",
    "librivad-medium-tel-native": "openvad_bench.conditions",
    "openvad-medium-8k-native": "openvad_bench.conditions",
    "openvad-medium-tel-native": "openvad_bench.conditions",
    "librivad-small-8k-native": "openvad_bench.conditions",
    "ava": "openvad_bench.ava",
    "simsamu": "openvad_bench.simsamu",
    "simsamu-8k-native": "openvad_bench.simsamu",
    "picovoice": "openvad_bench.picovoice",
}


def family(name: str) -> str:
    """The base dataset whose strata and notes `name` uses."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, expected one of {tuple(DATASETS)}")
    return DATASETS[name].family
