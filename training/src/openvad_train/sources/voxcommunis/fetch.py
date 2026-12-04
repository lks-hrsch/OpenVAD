# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""VoxCommunis (HF `pacscilab/VoxCommunis`): word and phone TextGrids of Common Voice, as the zips they ship in.

The TextGrids are the output of the MFA acoustic model that VoxCommunis trained on the same validated clips (Ahn and
Chodroff 2022). They are read only, by `ready-compare`, to see how they differ from our own MFA labels (owner ruling
Q39, 2026-11-21); no label, no release and no training example is made from them. The zips stay zips: unpacking them
would write millions of small files to a share that is limited by its operations per second, and `zipfile` reads a
member without it.
"""

from pathlib import Path

from openvad_train.raw import download, hf_source, hf_token, hf_tree, raw_dir, write_manifest


VOXCOMMUNIS_REPO = "pacscilab/VoxCommunis"
# The revision of our MFA models too (`dataset/mfa_models.tsv`).
VOXCOMMUNIS_REV = "54d61df1ca273798563e1a48ef9d781ad2a04bc9"
# Our language code to the archive `textgrids/<name>.zip`: the languages that `ready-compare` compares. They are the new
# Common Voice languages of the build and the six languages of the hand check that the archives cover (es, fr, it, ja,
# nl, pl). Catalan is left out: its VoxCommunis model is defective and ours is `ca_openvad` (owner, 2026-11-21).
# Cantonese has two archives (`yue_epi` and the toned `yue_vxc`); the scoping of 2026-11-21 counted the toned one.
VOXCOMMUNIS_ARCHIVES = {
    "ab": "ab_xpf_textgrids17_acoustic16",
    "ba": "ba_xpf_textgrids17_acoustic16",
    "bg": "bg_xpf_textgrids16_acoustic16",
    "bn": "bn_epi_textgrids17_acoustic17",
    "cs": "cs_xpf_textgrids17_acoustic17",
    "cv": "cv_xpf_textgrids17_acoustic17",
    "cy": "cy_cvu_textgrids20_acoustic20",
    "el": "el_xpf_textgrids16_acoustic16",
    "es": "es_mfa_textgrids20_acoustic20",
    "et": "et_cvu_textgrids20_acoustic20",
    "eu": "eu_xpf_textgrids17_acoustic17",
    "fi": "fi_cvu_textgrids20_acoustic20",
    "fr": "fr_mfa_textgrids23_acoustic23",
    "gn": "gn_xpf_textgrids17_acoustic17",
    "hsb": "hsb_xpf_textgrids17_acoustic17",
    "hu": "hu_xpf_textgrids17_acoustic17",
    "hy": "hy-AM_xpf_textgrids17_acoustic17",
    "it": "it_vxc_textgrids17_acoustic17",
    "ja": "ja_epi_textgrids17_acoustic17",
    "ka": "ka_xpf_textgrids17_acoustic16",
    "kmr": "kmr_epi_textgrids17_acoustic17",
    "ky": "ky_epi_textgrids17_acoustic17",
    "lg": "lg_vxc_textgrids20_acoustic20",
    "mn": "mn_epi_textgrids19_acoustic19",
    "nl": "nl_epi_textgrids17_acoustic16",
    "pl": "pl_epi_textgrids17_acoustic17",
    "ro": "ro_xpf_textgrids17_acoustic17",
    "sr": "sr_chr_textgrid20_acoustic17",
    "ta": "ta_epi_textgrids17_acoustic17",
    "tt": "tt_xpf_textgrids20_acoustic20",
    "ug": "ug_xpf_textgrids17_acoustic17",
    "uk": "uk_xpf_textgrids17_acoustic17",
    "uz": "uz_epi_textgrids17_acoustic17",
    "yue": "yue_vxc_textgrids21_acoustic21_toned",
    "zh-TW": "zh-TW_mfa_textgrids21_acoustic21_toned",
}


def archive_path(language: str) -> Path:
    """Where the fetch puts the archive of `language`."""
    return raw_dir("voxcommunis") / "textgrids" / f"{VOXCOMMUNIS_ARCHIVES[language]}.zip"


def voxcommunis_files(tree: list[dict]) -> list[dict]:
    """The listing entries of our archives, by path. Each must be listed and be an LFS file, which carries a SHA-256."""
    wanted = {f"textgrids/{name}.zip" for name in VOXCOMMUNIS_ARCHIVES.values()}
    files = {e["path"]: e for e in tree if e["type"] == "file" and e["path"] in wanted}
    if missing := sorted(wanted - files.keys()):
        raise RuntimeError(f"VoxCommunis: the listing lacks {len(missing)} of {len(wanted)} archives: {missing[0]} ...")
    if unhashed := sorted(p for p, e in files.items() if not e.get("lfs", {}).get("oid")):
        raise RuntimeError(f"VoxCommunis: no SHA-256 in the listing for {unhashed[0]} and {len(unhashed) - 1} more")
    return [files[p] for p in sorted(files)]


def fetch_voxcommunis() -> None:
    out = raw_dir("voxcommunis")
    out.mkdir(parents=True, exist_ok=True)
    token = hf_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    base = f"https://huggingface.co/datasets/{VOXCOMMUNIS_REPO}/resolve/{VOXCOMMUNIS_REV}"
    files = voxcommunis_files(hf_tree(VOXCOMMUNIS_REPO, VOXCOMMUNIS_REV, "textgrids", headers))
    for e in files:
        download(f"{base}/{e['path']}", out / e["path"], sha256=e["lfs"]["oid"], headers=headers)
    write_manifest(
        out,
        {
            "dataset": "voxcommunis",
            "licence": "CC0-1.0",
            "use": "read only, by ready-compare: how ready-made word TextGrids differ from our MFA labels "
            "(owner ruling Q39, 2026-11-21); no label, release or training example is made from them",
            "revision": VOXCOMMUNIS_REV,
            "sources": [hf_source(base, e) for e in files],
            "languages": VOXCOMMUNIS_ARCHIVES,
        },
    )
