# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

from bugbug import bugzilla
from bugbug.models.performancebug import PerformanceBugModel


def test_get_performancebug_labels(monkeypatch):
    def bug(bug_id, **kwargs):
        return {
            "id": bug_id,
            "type": "defect",
            "product": "Core",
            "component": "Layout",
            "cf_performance_impact": "---",
            "keywords": [],
            "whiteboard": "",
            "comments": [{"text": "Something is wrong."}],
            "attachments": [],
            "blocks": [],
            **kwargs,
        }

    bugs = [
        bug(1, cf_performance_impact="low"),
        bug(2, keywords=["perf"]),
        bug(3, component="Performance: Responsiveness"),
        bug(4),
        bug(5, cf_performance_impact="none"),
        bug(6, cf_performance_impact="?"),
        bug(7, keywords=["perf-alert"]),
        bug(8, type="task", keywords=["perf"]),
        bug(
            9,
            comments=[
                {"text": "It is slow."},
                {"text": "Profile: https://share.firefox.dev/abc"},
            ],
        ),
        bug(10, keywords=["memory-leak"]),
        bug(
            11,
            attachments=[{"is_patch": False, "file_name": "memory-report.json.gz"}],
        ),
        bug(12, blocks=[8]),
        bug(13, blocks=[4]),
        bug(14, attachments=[{"is_patch": True, "file_name": "profile.json"}]),
    ]
    monkeypatch.setattr(bugzilla, "get_bugs", lambda: bugs)

    classes, _ = PerformanceBugModel().get_labels()
    assert classes == {
        1: 1,
        2: 1,
        3: 1,
        4: 0,
        5: 0,
        9: 1,
        10: 1,
        11: 1,
        12: 1,
        13: 0,
        14: 0,
    }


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
