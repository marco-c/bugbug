# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

from typing import cast

from bugbug import repository
from scripts.generate_landings_risk_report import LandingsRiskReportGenerator


def _generator() -> LandingsRiskReportGenerator:
    # Skip __init__, which downloads the databases and the model.
    generator = LandingsRiskReportGenerator.__new__(LandingsRiskReportGenerator)
    generator.path_to_component = {}
    return generator


def _past_bugs_by(**dimensions: dict) -> dict:
    return {"component": {}, "directory": {}, "file": {}, "function": {}, **dimensions}


def _commit(*files: str) -> repository.CommitDict:
    # get_prev_bugs only reads these two fields.
    return cast(repository.CommitDict, {"files": list(files), "functions": {}})


def test_get_prev_bugs_by_file() -> None:
    past_bugs_by = _past_bugs_by(file={"a.cpp": [{"id": 1}], "b.cpp": [{"id": 2}]})

    prev_bugs = _generator().get_prev_bugs(past_bugs_by, _commit("a.cpp", "b.cpp"))

    assert prev_bugs == [{"id": 1}, {"id": 2}]


def test_get_prev_bugs_by_directory() -> None:
    past_bugs_by = _past_bugs_by(
        directory={"dom/media": [{"id": 1}], "gfx": [{"id": 2}]}
    )
    commit = _commit("dom/media/MediaDecoder.cpp", "gfx/layers/Compositor.cpp")

    prev_bugs = _generator().get_prev_bugs(past_bugs_by, commit)

    assert prev_bugs == [{"id": 1}, {"id": 2}]
