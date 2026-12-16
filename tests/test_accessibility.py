# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

from bugbug.models.accessibility import AccessibilityModel


def test_accessibility_overwrite_classes():
    def bug(keywords):
        return {
            "product": "Core",
            "component": "Layout",
            "cf_accessibility_severity": "---",
            "keywords": keywords,
        }

    bugs = [bug(["access"]), bug([])]
    model = AccessibilityModel()
    assert model.overwrite_classes(bugs, [[0.9, 0.1], [0.9, 0.1]], True) == [
        [0.0, 1.0],
        [0.9, 0.1],
    ]
    assert model.overwrite_classes(bugs, [0, 0], False) == [1, 0]
