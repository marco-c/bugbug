# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import pytest
import requests
import responses

from bugbug import rust_code_analysis_server

URL = "http://127.0.0.1:1234/metrics?file_name=file.cpp&unit=0"
RESTARTED_URL = "http://127.0.0.1:5678/metrics?file_name=file.cpp&unit=0"


@pytest.fixture
def server(monkeypatch):
    server = object.__new__(rust_code_analysis_server.RustCodeAnalysisServer)
    server.port = 1234
    server.restarts = 0

    def restart():
        server.port = 5678
        server.restarts += 1

    monkeypatch.setattr(server, "restart", restart)
    return server


@responses.activate
def test_metrics_restarts_server_on_connection_error(server):
    responses.add(responses.POST, URL, body=requests.exceptions.ConnectionError())
    responses.add(responses.POST, RESTARTED_URL, json={"spaces": {}})

    assert server.metrics("file.cpp", b"int x;", unit=False) == {"spaces": {}}
    assert server.restarts == 1


@responses.activate
def test_metrics_gives_up_after_retries(server):
    responses.add(responses.POST, URL, body=requests.exceptions.ConnectionError())
    responses.add(
        responses.POST, RESTARTED_URL, body=requests.exceptions.ConnectionError()
    )

    assert server.metrics("file.cpp", b"int x;", unit=False) == {}
    assert server.restarts == rust_code_analysis_server.METRICS_RETRIES


def test_restart_failure_raises(monkeypatch):
    class ExitedProcess:
        def poll(self):
            return 1

        def terminate(self):
            pass

    server = object.__new__(rust_code_analysis_server.RustCodeAnalysisServer)
    server.thread_num = 1
    server.proc = ExitedProcess()
    monkeypatch.setattr(rust_code_analysis_server, "START_RETRIES", 1)
    monkeypatch.setattr(
        server,
        "start_process",
        lambda thread_num: setattr(server, "proc", ExitedProcess()),
    )
    monkeypatch.setattr(server, "ping", lambda: False)

    with pytest.raises(RuntimeError):
        server.restart()
