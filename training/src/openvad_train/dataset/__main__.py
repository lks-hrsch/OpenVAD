# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Run one dataset stage: `python -m openvad_train.dataset <stage> [args]`."""

import argparse
from collections.abc import Callable

from openvad_train.dataset import (
    align,
    construct,
    handcheck,
    index,
    plan,
    publish,
    ready,
    release,
    report,
    train_model,
    verify,
)
from openvad_train.raw import stop_on_signals


# Every stage of the pipeline, by its command line name.
STAGES: dict[str, Callable[[list[str]], None]] = {
    "index": index.main,
    "align": align.main,
    "align-release": release.main,
    "train-g2p": align.main_train_g2p,
    "handcheck-sample": handcheck.main_sample,
    "handcheck-add-user": handcheck.main_add_user,
    "handcheck-assign": handcheck.main_assign,
    "handcheck-score": handcheck.main_score,
    "ready-compare": ready.main,
    "plan": plan.main,
    "construct": construct.main,
    "publish": publish.main,
    "verify": verify.main,
    "report": report.main,
    "train-model": train_model.main,
    "train-model-check": train_model.main_check,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="passed to the stage")
    ns = parser.parse_args(argv)
    if ns.stage not in STAGES:
        raise SystemExit(f"unknown stage {ns.stage!r}; stages: {', '.join(STAGES)}")
    STAGES[ns.stage](ns.args)


if __name__ == "__main__":
    stop_on_signals()
    main()
