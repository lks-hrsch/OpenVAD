# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Benchmark adapter librivad-vit."""

from .adapter import SYSTEMS, fetch, make_detector


__all__ = ["SYSTEMS", "fetch", "make_detector"]
