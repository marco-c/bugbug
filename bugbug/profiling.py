# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

"""Resource usage profiles which the Firefox Profiler (https://profiler.firefox.com) loads.

A profile records the CPU, memory and I/O usage of the whole system, and the markers recorded with
`marker` by the process which started it (see `profile`) and by its child processes, including the
ones forked or started before the marker is recorded. Markers are not recorded when no profile is.
"""

import functools
import inspect
import json
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Callable, Iterator, ParamSpec, TypeVar

from mozsystemmonitor.basemonitor import FORWARD_ENV, BaseResourceMonitor

PROFILE_ENV = "BUGBUG_PROFILE"

P = ParamSpec("P")
R = TypeVar("R")


def record_marker(name: str, start: float, end: float, text: str) -> None:
    """Record a marker spanning the given time.monotonic() timestamps."""
    BaseResourceMonitor.forward_marker(name, start, end, {"type": "Text", "text": text})


def record_marker_since(name: str, since: datetime, text: str) -> None:
    """Record a marker spanning from a past datetime (UTC when naive) to now."""
    if since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    end = time.monotonic()
    elapsed = (datetime.now(timezone.utc) - since).total_seconds()
    record_marker(name, end - elapsed, end, text)


class marker:
    """Record the time a block or each call of a decorated function takes as a marker.

    Prefer decorating the function to time, with `text` formatted with the arguments of each call
    by name. Use a `with` block when that isn't possible: to time part of a function or code that
    isn't a function of bugbug (e.g. an hg command), or when the text needs computed values (e.g.
    a number of items).
    """

    def __init__(self, name: str, text: str) -> None:
        self.name = name
        self.text = text

    def __enter__(self) -> None:
        self.start = time.monotonic()

    def __exit__(self, *exc_info) -> None:
        record_marker(self.name, self.start, time.monotonic(), self.text)

    def __call__(self, func: Callable[P, R]) -> Callable[P, R]:
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            arguments = signature.bind(*args, **kwargs)
            arguments.apply_defaults()
            with marker(self.name, self.text.format(**arguments.arguments)):
                return func(*args, **kwargs)

        return wrapper


@contextmanager
def profile(
    path: str | None, product: str, poll_interval: float = 0.1
) -> Iterator[None]:
    """Record a profile of the block to `path`, if any."""
    if not path:
        yield
        return

    monitor = BaseResourceMonitor(
        poll_interval=poll_interval, metadata={"product": product}
    )
    monitor.start()
    fd, forward_path = tempfile.mkstemp(prefix="bugbug-profile-", suffix=".jsonl")
    os.close(fd)
    monitor.accept_forwarded(forward_path)
    os.environ[FORWARD_ENV] = forward_path
    try:
        yield
    finally:
        monitor.stop()
        del os.environ[FORWARD_ENV]
        os.unlink(forward_path)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(monitor.as_profile(), f, separators=(",", ":"))
        os.replace(tmp_path, path)
