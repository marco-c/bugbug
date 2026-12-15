# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

from bugbug import profiling


def test_marker(monkeypatch):
    markers = []
    monkeypatch.setattr(
        profiling,
        "record_marker",
        lambda name, start, end, text: markers.append((name, text)),
    )

    with profiling.marker("Step", "a {block}"):
        pass

    @profiling.marker("Download", "{url} to {path}")
    def download(url, path=None):
        return url

    assert download("https://example.com/a") == "https://example.com/a"
    assert download("https://example.com/b", path="b") == "https://example.com/b"
    assert markers == [
        ("Step", "a {block}"),
        ("Download", "https://example.com/a to None"),
        ("Download", "https://example.com/b to b"),
    ]
