# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import logging
import subprocess
import time

import requests

from bugbug import profiling, utils

logger = logging.getLogger(__name__)


START_RETRIES = 14
# How many times to check whether a started server is ready, 0.05 seconds apart.
PING_RETRIES = 100
# How many times to send a metrics request, restarting the server in between when it
# drops the connection or crashes.
METRICS_RETRIES = 5
HEADERS = {"Content-type": "application/octet-stream"}


class RustCodeAnalysisServer:
    @profiling.marker("Mining", "start the rust-code-analysis server")
    def __init__(self, thread_num: int | None = None):
        self.thread_num = thread_num
        self.start()

    def start(self) -> None:
        for _ in range(START_RETRIES):
            self.start_process(self.thread_num)

            for _ in range(PING_RETRIES):
                if self.ping():
                    logger.info("Rust code analysis server is ready to accept queries")
                    return
                else:
                    if self.proc.poll() is not None:
                        break

                    time.sleep(0.05)

        self.terminate()
        raise RuntimeError("Unable to run rust-code-analysis server")

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}"

    def start_process(self, thread_num: int | None = None):
        self.port = utils.get_free_tcp_port()

        try:
            cmd = ["rust-code-analysis-web", "--port", str(self.port)]
            if thread_num is not None:
                cmd += ["-j", str(thread_num)]
            self.proc = subprocess.Popen(cmd)
        except FileNotFoundError as exc:
            raise RuntimeError(
                "rust-code-analysis is required for code analysis"
            ) from exc

    def restart(self) -> None:
        self.terminate()
        self.start()

    def terminate(self):
        if self.proc is not None:
            self.proc.terminate()

    def __str__(self):
        return f"Server running at {self.base_url}"

    def ping(self):
        try:
            r = requests.get(f"{self.base_url}/ping")
            return r.ok
        except requests.exceptions.ConnectionError:
            return False

    def metrics(self, filename, code, unit=True):
        """Get code metrics for a file.

        Args:
            filename: the path for the file that we want to analyze
            code: the content of the file
            unit: when unit is True, then only metrics for top-level is
                returned, when False, then we get detailed metrics for all
                classes, functions, nested functions, ...
        """
        unit = 1 if unit else 0
        for _ in range(METRICS_RETRIES):
            # The URL changes when the server is restarted.
            url = f"{self.base_url}/metrics?file_name={filename}&unit={unit}"
            try:
                r = requests.post(url, data=code, headers=HEADERS)
                break
            except requests.exceptions.ConnectionError:
                logger.warning(
                    "Connection error when getting metrics for %s, restarting the rust-code-analysis server",
                    filename,
                )
                self.restart()
        else:
            logger.error("Failed to get metrics for %s", filename)
            return {}

        if not r.ok:
            return {}

        return r.json()
