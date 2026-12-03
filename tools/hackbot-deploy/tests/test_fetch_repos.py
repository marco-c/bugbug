"""scripts/fetch_repos.py: the Dockerfile side of the [build] table."""

import importlib.util
import subprocess
from pathlib import Path

import pytest
from hackbot_deploy import build_tokens

REV = "8" * 40
TABLE = f"""
[[build.github]]
repository = "mozilla/internal-aidev-plugins"
rev = "{REV}"
"""


@pytest.fixture
def script():
    # A standalone script, not part of the package: load it from its path.
    path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_repos.py"
    spec = importlib.util.spec_from_file_location("fetch_repos", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def hackbot_toml(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text(TABLE)
    return path


@pytest.fixture
def token_file(tmp_path):
    path = tmp_path / "token"
    path.write_text("secret-t\n")
    return path


def test_it_reads_the_table_as_the_token_step_does(script, hackbot_toml):
    from_script = script.dependencies(hackbot_toml)
    from_model = build_tokens.load(hackbot_toml).github

    assert [(d["repository"], d["rev"]) for d in from_script] == [
        (d.repository, d.rev) for d in from_model
    ]


def test_each_repository_is_fetched_whole_at_its_commit(
    script, hackbot_toml, token_file, monkeypatch
):
    commands = []
    monkeypatch.setattr(
        script.subprocess, "run", lambda cmd, check: commands.append(cmd)
    )

    assert script.main([str(hackbot_toml), str(token_file), "/repos"]) == 0

    init, fetch, checkout = commands
    assert init == ["git", "init", "-q", "/repos/internal-aidev-plugins"]
    assert fetch[-2:] == ["https://github.com/mozilla/internal-aidev-plugins", REV]
    # base64("x-access-token:secret-t"): a header for this command only, never
    # written to .git/config.
    assert (
        "http.extraHeader=Authorization: Basic eC1hY2Nlc3MtdG9rZW46c2VjcmV0LXQ="
        in fetch
    )
    assert checkout[-1] == "FETCH_HEAD"


def test_a_failed_fetch_does_not_echo_the_token(
    script, hackbot_toml, token_file, monkeypatch, capsys
):
    def fail(cmd, check):
        raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(script.subprocess, "run", fail)

    assert script.main([str(hackbot_toml), str(token_file), "/repos"]) == 1
    err = capsys.readouterr().err
    assert "exit 128" in err
    assert "secret-t" not in err
    assert "Basic" not in err


def test_an_empty_token_is_named_before_git_runs(
    script, hackbot_toml, tmp_path, monkeypatch, capsys
):
    empty = tmp_path / "empty-token"
    empty.write_text("\n")

    def no_git(cmd, check):
        raise AssertionError("git should not run")

    monkeypatch.setattr(script.subprocess, "run", no_git)
    assert script.main([str(hackbot_toml), str(empty), "/repos"]) == 1
    err = capsys.readouterr().err
    assert "GITHUB_TOKEN" in err
    assert "mozilla/internal-aidev-plugins" in err
