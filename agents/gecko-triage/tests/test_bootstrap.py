"""Tests for `mach bootstrap` at the start of a run."""

import os
import subprocess
import sys
import time

import pytest
from hackbot_agents.gecko_triage import bootstrap


def _done(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def test_bootstraps_the_checkout_in_artifact_mode(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        bootstrap, "_run", lambda cmd, repo: calls.append((cmd, repo)) or _done()
    )
    assert bootstrap.bootstrap(tmp_path)
    assert calls == [(bootstrap.BOOTSTRAP, tmp_path)]
    assert "--application-choice=browser_artifact_mode" in bootstrap.BOOTSTRAP


def test_the_bootstrap_gets_no_secret_not_even_the_clis():
    env = bootstrap.bootstrap_env(
        {"PATH": "/usr/bin", "SOME_API_KEY": "s", "ANTHROPIC_API_KEY": "k"}
    )
    assert env["PATH"] == "/usr/bin"
    assert env["SOME_API_KEY"] == env["ANTHROPIC_API_KEY"] == ""


def test_a_failed_bootstrap_returns_false_and_the_run_goes_on(
    tmp_path, capsys, monkeypatch
):
    def failing(cmd, repo):
        return _done(returncode=1, stderr="Could not install node.")

    def timed_out(cmd, repo):
        raise subprocess.TimeoutExpired(cmd, 1)

    def missing(cmd, repo):
        raise FileNotFoundError(cmd[0])

    for run in (failing, timed_out, missing):
        monkeypatch.setattr(bootstrap, "_run", run)
        assert not bootstrap.bootstrap(tmp_path)
    err = capsys.readouterr().err
    assert err.count("mach bootstrap") == 3
    assert "Could not install node." in err


def test_a_mozconfig_that_the_bootstrap_writes_is_removed(tmp_path, monkeypatch):
    def writes_mozconfig(cmd, repo):
        (repo / "mozconfig").write_text("ac_add_options --enable-artifact-builds\n")
        return _done()

    monkeypatch.setattr(bootstrap, "_run", writes_mozconfig)
    assert bootstrap.bootstrap(tmp_path)
    assert not (tmp_path / "mozconfig").exists()

    (tmp_path / "mozconfig").write_text("mine\n")
    assert bootstrap.bootstrap(tmp_path)
    assert (tmp_path / "mozconfig").exists()


def test_the_command_runs_in_a_new_session_with_no_stdin(tmp_path, monkeypatch):
    seen = {}
    real = subprocess.Popen

    def popen(cmd, **kwargs):
        seen.update(kwargs)
        return real([sys.executable, "-c", "print('ok')"], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    done = bootstrap._run(bootstrap.BOOTSTRAP, tmp_path)
    assert (done.returncode, done.stdout.strip()) == (0, "ok")
    assert seen["start_new_session"] is True
    assert seen["stdin"] is subprocess.DEVNULL
    assert seen["errors"] == "replace"


def test_a_timeout_kills_the_whole_process_group(tmp_path, monkeypatch):
    real = subprocess.Popen
    monkeypatch.setattr(bootstrap, "BOOTSTRAP_TIMEOUT", 0.3)
    child = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time;"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        f"open({str(child)!r}, 'w').write(str(p.pid));"
        "time.sleep(60)"
    )
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kwargs: real([sys.executable, "-c", script], **kwargs),
    )
    with pytest.raises(subprocess.TimeoutExpired):
        bootstrap._run(bootstrap.BOOTSTRAP, tmp_path)
    pid = int(child.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError("the grandchild still runs")
