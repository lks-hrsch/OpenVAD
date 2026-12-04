# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests of `ffmpeg_support`; its name is taken, so this file carries the `test_` prefix."""

import pytest

import ffmpeg_support
from ffmpeg_support import REQUIRE_ENV, fail_if_required, require_encoders, require_tool, required
from openvad_train.dataset.codecs import MissingCodec


def missing_amr(_required):
    raise MissingCodec("this ffmpeg has no encoder libopencore_amrnb")


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("", False), ("0", False), ("1", True)])
def test_only_one_requires_ffmpeg(monkeypatch, value, expected):
    monkeypatch.delenv(REQUIRE_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(REQUIRE_ENV, value)
    assert required() is expected


def test_a_missing_tool_skips_without_the_requirement(monkeypatch):
    monkeypatch.delenv(REQUIRE_ENV, raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(pytest.skip.Exception, match="ffmpeg is not installed"):
        require_tool("ffmpeg")


def test_a_missing_tool_fails_under_the_requirement(monkeypatch):
    monkeypatch.setenv(REQUIRE_ENV, "1")
    monkeypatch.setenv("PATH", "")
    with pytest.raises(pytest.fail.Exception, match=r"ffprobe is not installed.*forbids going without"):
        require_tool("ffprobe")


def test_a_present_tool_neither_skips_nor_fails(monkeypatch):
    monkeypatch.setenv(REQUIRE_ENV, "1")
    monkeypatch.setattr(ffmpeg_support.shutil, "which", lambda name: f"/bin/{name}")
    require_tool("ffmpeg")


def test_a_missing_encoder_skips_without_the_requirement(monkeypatch):
    monkeypatch.delenv(REQUIRE_ENV, raising=False)
    monkeypatch.setattr(ffmpeg_support, "preflight", missing_amr)
    with pytest.raises(pytest.skip.Exception, match="lacks libopencore_amrnb"):
        require_encoders("libopencore_amrnb")


def test_a_missing_encoder_fails_under_the_requirement(monkeypatch):
    monkeypatch.setenv(REQUIRE_ENV, "1")
    monkeypatch.setattr(ffmpeg_support, "preflight", missing_amr)
    with pytest.raises(pytest.fail.Exception, match=r"lacks libopencore_amrnb.*forbids going without"):
        require_encoders("libopencore_amrnb")


def test_the_encoders_are_asked_for_by_name(monkeypatch):
    asked = []
    monkeypatch.setattr(ffmpeg_support, "preflight", lambda names: asked.append(names) or {})
    require_encoders("g722", "libopus")
    assert asked == [{"g722", "libopus"}]


def test_fail_if_required_fails_only_under_the_requirement(monkeypatch):
    monkeypatch.delenv(REQUIRE_ENV, raising=False)
    fail_if_required("no AMR-NB")
    monkeypatch.setenv(REQUIRE_ENV, "1")
    with pytest.raises(pytest.fail.Exception, match="no AMR-NB"):
        fail_if_required("no AMR-NB")
