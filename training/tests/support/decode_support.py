# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The two routes through `decode_16k`, for the tests that run on both."""

import pytest

from openvad_train.dataset import codecs


@pytest.fixture(params=["whole_file", "seek"], name="route")
def decode_route(request, monkeypatch) -> None:
    """The fixture `route`, named apart from its function so that importing it does not shadow the `route` parameters.
    A limit of 0 sends every file down the seek route, as real SWC articles go.
    """
    if request.param == "seek":
        monkeypatch.setattr(codecs, "_LONG_FILE_S", 0.0)
