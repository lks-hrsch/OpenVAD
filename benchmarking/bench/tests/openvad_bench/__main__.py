# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pytest

from openvad_bench import __main__ as cli


def test_the_stub_exits_with_a_message():
    with pytest.raises(SystemExit, match="not implemented"):
        cli.main()
