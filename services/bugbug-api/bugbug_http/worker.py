#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import os
import subprocess
import sys
from urllib.parse import urlparse

from redis import Redis
from rq import Worker
from sentry_sdk.integrations.rq import RqIntegration

import bugbug_http.boot

# Import the job functions (and the ML libraries they use) once, as each job runs in a process
# forked from this one, which would otherwise import them again (~2 s).
import bugbug_http.models
from bugbug import profiling
from bugbug_http.sentry import setup_sentry

if os.environ.get("SENTRY_DSN"):
    setup_sentry(dsn=os.environ.get("SENTRY_DSN"), integrations=[RqIntegration()])


class ProfiledWorker(Worker):
    def execute_job(self, job, queue):
        text = f"{job.func_name} {job.id}"
        if job.enqueued_at is not None:
            profiling.record_marker_since("Queue", job.enqueued_at, text)
        with profiling.marker("Job", text):
            return super().execute_job(job, queue)

    def perform_job(self, job, queue, execution):
        with profiling.marker("Work horse", f"{job.func_name} {job.id}"):
            return super().perform_job(job, queue, execution)


def run():
    # Refresh the data retrieved at boot in the background, as workers can run for weeks. It runs in
    # its own process, so that the jobs (forked from this one) don't inherit its state.
    subprocess.Popen(["bugbug-http-refresh-data"])

    # Bootstrap the worker assets
    bugbug_http.boot.boot_worker()

    # Provide queue names to listen to as arguments to this script,
    # similar to rq worker
    url = urlparse(os.environ.get("REDIS_URL", "redis://localhost/0"))
    assert url.hostname is not None
    redis_conn = Redis(
        host=url.hostname,
        port=url.port if url.port is not None else 6379,
        password=url.password,
        ssl=(url.scheme == "rediss"),
        ssl_cert_reqs=None,
    )
    qs = sys.argv[1:] or ["default"]
    w = ProfiledWorker(qs, connection=redis_conn)

    # Write readiness probe file.
    open(bugbug_http.boot.READY_PATH, "w").close()

    w.work()


def main():
    with profiling.profile(
        os.environ.get(profiling.PROFILE_ENV), "bugbug-http-worker", poll_interval=1.0
    ):
        run()


if __name__ == "__main__":
    main()
