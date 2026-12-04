# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""DEMAND environmental noise from Zenodo, checked against the record's MD5s (copied into this file): the 16 kHz zips,
and for a scene that exists only at 48 kHz (SCAFE) its 48 kHz zip, downsampled to 16 kHz with ffmpeg (ADR 0009).
"""

import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from openvad_train.raw import cache_dir, download, raw_dir, write_manifest
from openvad_train.sources.noise_frames import noise_frames


DEMAND_RECORD = 1227121
# The MD5 that the Zenodo record lists for each zip, as recorded by the fetch of 2026-11-20.
DEMAND_MD5 = {
    "DKITCHEN_16k.zip": "7ffbf52d7f4699f96927846103dc8788",
    "DLIVING_16k.zip": "46741384d9e434a0bd8b3ec1830b6052",
    "DWASHING_16k.zip": "7e5ee9437ce9409c5f9a779b6212a240",
    "NFIELD_16k.zip": "a740046c6f4e174e16f5d568aaec5024",
    "NPARK_16k.zip": "80f1385a34d7f1705758926b57f138ce",
    "NRIVER_16k.zip": "54264db61d3fe073fb81f2e40e0d19b5",
    "OHALLWAY_16k.zip": "fe918bbb0e63e73d09ba7f4843ef33f1",
    "OMEETING_16k.zip": "62f7cfe7fe6d30b7d8a215fe37c2dfd2",
    "OOFFICE_16k.zip": "7b61cc2d182d5a654cb9c3101ddd4041",
    "PCAFETER_16k.zip": "99927d148128254141a9417d051510bb",
    "PRESTO_16k.zip": "b98d2e6854eeebb397f29a8ad7457092",
    "PSTATION_16k.zip": "d7448009f6c2aeb6ba570375df1750a3",
    "SCAFE_48k.zip": "1a4ee387f1900f4b15ba219481c76556",
    "SPSQUARE_16k.zip": "205d0e7b8fe74504a2f8d252fc414b9e",
    "STRAFFIC_16k.zip": "2efa87262f272bbf9ba578088e81939c",
    "TBUS_16k.zip": "706b11b0d8504f9f3b3f3211e91b3863",
    "TCAR_16k.zip": "4d930012796bd298932245a26189f973",
    "TMETRO_16k.zip": "95daf4df678e13b120e14211e6d89571",
}
CHANNELS = 16
SAMPLE_RATE = 16000
# ffmpeg's default resampler (libswresample), as ADR 0009 says for rates the one FIR resampler does not cover; the
# header of the output is without a version tag, so a re-run gives the same bytes.
RESAMPLE_ARGS = ["-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-bitexact", "-f", "wav"]


def demand_entries(keys: list[str]) -> tuple[list[str], list[str]]:
    """The 16 kHz zips, and the 48 kHz zips of the scenes published only at 48 kHz (SCAFE), each sorted."""
    entries = sorted(k for k in keys if k.endswith("_16k.zip"))
    only_48k = sorted(k for k in keys if k.endswith("_48k.zip") and k.replace("_48k", "_16k") not in keys)
    return entries, only_48k


def _resampled(entries_48k: list[str]) -> dict[str, dict]:
    """The manifest's record of each scene made from a 48 kHz zip: the zip, the target rate, the ffmpeg and
    libswresample versions and the arguments.
    """
    lines = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout.splitlines()
    versions = {
        k: next(x for x in lines if x.startswith(prefix))
        for k, prefix in (("ffmpeg", "ffmpeg version "), ("libswresample", "libswresample"))
    }
    return {
        e.removesuffix("_48k.zip"): {
            "from": e,
            "to_hz": SAMPLE_RATE,
            **versions,
            "args": " ".join(RESAMPLE_ARGS),
        }
        for e in entries_48k
    }


def _downsample_scene(archive: Path, out: Path, scene: str) -> None:
    """The 16 `chNN.wav` of the 48 kHz zip as 16 kHz files in `out/<scene>`, each written aside and renamed."""
    with zipfile.ZipFile(archive) as z:
        members = {Path(n).name: n for n in z.namelist() if re.fullmatch(r"ch\d\d\.wav", Path(n).name)}
        if sorted(members) != [f"ch{c:02d}.wav" for c in range(1, CHANNELS + 1)]:
            raise RuntimeError(
                f"{archive.name}: expected {CHANNELS} channel files ch01.wav to ch16.wav, got {sorted(members)}"
            )
        (out / scene).mkdir(exist_ok=True)
        for name, member in sorted(members.items()):
            part = out / scene / f".{name}.part"  # a dotfile, which `count_tree` skips, until it is whole
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", "pipe:0", *RESAMPLE_ARGS, str(part)]
            done = subprocess.run(cmd, input=z.read(member), capture_output=True)
            if done.returncode or done.stderr:  # ffmpeg exits 0 on a damaged stream and reports it on stderr only
                raise RuntimeError(f"{archive.name}/{member}: ffmpeg failed: {done.stderr.decode(errors='replace')}")
            os.replace(part, out / scene / name)


def fetch_demand() -> None:
    out = raw_dir("demand")
    out.mkdir(parents=True, exist_ok=True)
    entries, entries_48k = demand_entries(list(DEMAND_MD5))
    if entries_48k and not shutil.which("ffmpeg"):
        raise RuntimeError(
            "ffmpeg not found on PATH; it downsamples SCAFE from 48 kHz (ADR 0009): install it and retry"
        )
    sources = []
    markers = []
    for key in sorted(entries + entries_48k):
        md5 = DEMAND_MD5[key]
        url = f"https://zenodo.org/api/records/{DEMAND_RECORD}/files/{key}/content"
        sources.append({"url": url, "md5": md5})
        markers.append(marker := out / f".{key}-extracted")
        archive = cache_dir() / key
        if marker.exists():
            archive.unlink(missing_ok=True)  # left behind by a crash after the marker
            continue
        download(url, archive, md5=md5)
        if key in entries_48k:
            _downsample_scene(archive, out, key.removesuffix("_48k.zip"))
        else:
            with zipfile.ZipFile(archive) as z:
                z.extractall(out)
        marker.touch()
        archive.unlink()
    info = {
        "dataset": "demand",
        # The record metadata says CC BY 4.0, its description CC BY-SA 3.0; the stricter one is assumed.
        "licence": "CC BY-SA 3.0 (record metadata says CC BY 4.0)",
        "use": "noise for augmentation, split by scene (ADR 0018); also mixed into the Picovoice benchmark (ADR 0020)",
        "record": DEMAND_RECORD,
        "sources": sources,
        **({"resampled": _resampled(entries_48k)} if entries_48k else {}),
        "frames": noise_frames(out, "demand"),
    }
    write_manifest(out, info)
    for marker in markers:
        marker.unlink()
