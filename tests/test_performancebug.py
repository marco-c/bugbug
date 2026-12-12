# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

from bugbug.models.performancebug import PerformanceBugModel


def test_get_performancebug_labels():
    model = PerformanceBugModel()
    classes, _ = model.get_labels()
    assert classes[1461247] == 1
    assert classes[1457988] == 1
    assert classes[446261] == 0
    assert classes[452258] == 0


def test_performancebug_overwrite_classes():
    def bug(keywords):
        return {
            "product": "Core",
            "component": "Layout",
            "cf_performance_impact": "---",
            "keywords": keywords,
            "whiteboard": "",
        }

    bugs = [bug(["perf"]), bug([])]
    model = PerformanceBugModel()
    assert model.overwrite_classes(bugs, [[0.9, 0.1], [0.9, 0.1]], True) == [
        [0.0, 1.0],
        [0.9, 0.1],
    ]
    assert model.overwrite_classes(bugs, [0, 0], False) == [1, 0]
