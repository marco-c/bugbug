import stat
from pathlib import Path

import google.auth.exceptions
import pytest
import requests
from hackbot_deploy import build_tokens, cli

REV = "8" * 40
PLUGINS = (
    f'[[build.github]]\nrepository = "mozilla/internal-aidev-plugins"\nrev = "{REV}"\n'
)
NO_BUILD = "[[deploy.runner]]\nname = 'default'\nruntime = 'cloud_run_job'\n"


def _agent(root: Path, name: str, toml: str) -> None:
    agent = root / "agents" / name
    agent.mkdir(parents=True)
    (agent / "hackbot.toml").write_text(toml)


def _run(args: list[str]) -> int:
    """The command's exit code: Typer exits by itself, even on success."""
    try:
        return cli.main(args)
    except SystemExit as exc:
        return exc.code or 0


def test_check_build_reports_every_invalid_table(tmp_path, capsys):
    _agent(tmp_path, "good", PLUGINS)
    _agent(tmp_path, "plain", NO_BUILD)
    _agent(
        tmp_path,
        "bad-rev",
        '[[build.github]]\nrepository = "mozilla/x"\nrev = "main"\n',
    )
    _agent(
        tmp_path, "bad-key", f'[[build.github]]\nrepo = "mozilla/x"\nrev = "{REV}"\n'
    )

    assert _run(["check-build", "--agents-dir", str(tmp_path / "agents")]) == 1
    err = capsys.readouterr().err
    assert "agents/bad-rev/hackbot.toml" in err
    assert "agents/bad-key/hackbot.toml" in err
    assert "good" not in err and "plain" not in err


def test_check_build_names_a_file_that_is_not_valid_toml_and_carries_on(
    tmp_path, capsys
):
    _agent(tmp_path, "a-broken", '[[build.github]]\nrepository = "mozilla/x\n')
    _agent(
        tmp_path,
        "b-bad-rev",
        '[[build.github]]\nrepository = "mozilla/x"\nrev = "main"\n',
    )

    assert _run(["check-build", "--agents-dir", str(tmp_path / "agents")]) == 1
    err = capsys.readouterr().err
    assert "agents/a-broken/hackbot.toml: not valid TOML" in err
    # The broken file doesn't stop the check of the ones after it.
    assert "agents/b-bad-rev/hackbot.toml: invalid [build] table" in err


def test_check_build_passes_when_every_table_is_valid(tmp_path):
    _agent(tmp_path, "good", PLUGINS)
    _agent(tmp_path, "plain", NO_BUILD)
    assert _run(["check-build", "--agents-dir", str(tmp_path / "agents")]) == 0


def test_a_dotted_repository_name_is_fine(tmp_path):
    _agent(
        tmp_path, "a", f'[[build.github]]\nrepository = "mozilla/a.b"\nrev = "{REV}"\n'
    )
    assert (
        build_tokens.load(tmp_path / "agents/a/hackbot.toml").github[0].repository
        == "mozilla/a.b"
    )


def test_no_build_table_means_no_repositories(tmp_path):
    _agent(tmp_path, "a", NO_BUILD)
    assert build_tokens.load(tmp_path / "agents/a/hackbot.toml").github == []


@pytest.mark.parametrize(
    "toml",
    [
        # Not org/repo.
        f'[[build.github]]\nrepository = "x"\nrev = "{REV}"\n',
        # The name becomes a directory; these would escape it.
        f'[[build.github]]\nrepository = "mozilla/.."\nrev = "{REV}"\n',
        f'[[build.github]]\nrepository = "mozilla/."\nrev = "{REV}"\n',
        # A branch would make the image depend on when it was built.
        '[[build.github]]\nrepository = "mozilla/x"\nrev = "main"\n',
        # One repository for now.
        f'[[build.github]]\nrepository = "mozilla/a"\nrev = "{REV}"\n'
        f'[[build.github]]\nrepository = "mozilla/b"\nrev = "{REV}"\n',
        f'[[build.github]]\nrepository = "mozilla/a"\nrev = "{REV}"\npath = "p"\n',
    ],
)
def test_an_invalid_build_table_is_rejected(tmp_path, toml):
    _agent(tmp_path, "a", toml)
    with pytest.raises(build_tokens.BuildTokensError, match=r"invalid \[build\] table"):
        build_tokens.load(tmp_path / "agents/a/hackbot.toml")


def test_only_agents_with_a_build_table_get_a_private_token_file(tmp_path):
    _agent(tmp_path, "perf-triage", PLUGINS)
    _agent(tmp_path, "bug-fix", NO_BUILD)
    asked = []

    def token(repo):
        asked.append(repo)
        return "ghs_x"

    out = tmp_path / "tokens"
    configs = {
        name: build_tokens.load(tmp_path / name / "hackbot.toml")
        for name in ["agents/perf-triage", "agents/bug-fix"]
    }
    failed = build_tokens.write_tokens(configs, out, token)

    assert failed == []
    assert asked == ["mozilla/internal-aidev-plugins"]
    assert [p.name for p in out.iterdir()] == ["perf-triage"]
    assert (out / "perf-triage").read_text() == "ghs_x"
    assert stat.S_IMODE((out / "perf-triage").stat().st_mode) == 0o600


def test_a_failed_token_skips_that_agent_only(tmp_path, capsys):
    _agent(tmp_path, "a", PLUGINS)
    _agent(tmp_path, "b", PLUGINS)
    calls = []

    def token(repo):
        calls.append(repo)
        if len(calls) == 1:
            raise build_tokens.BuildTokensError("no read token (HTTP 403)")
        return "ghs_x"

    out = tmp_path / "tokens"
    configs = {
        name: build_tokens.load(tmp_path / name / "hackbot.toml")
        for name in ["agents/a", "agents/b"]
    }
    failed = build_tokens.write_tokens(configs, out, token)

    assert failed == ["agents/a"]
    assert [p.name for p in out.iterdir()] == ["b"]
    assert "agents/a: BuildTokensError: no read token" in capsys.readouterr().err


def test_the_command_reads_the_plan(tmp_path, monkeypatch):
    _agent(tmp_path, "perf-triage", PLUGINS)
    _agent(tmp_path, "bug-fix", NO_BUILD)
    plan = tmp_path / "plan.txt"
    plan.write_text("agents/perf-triage 1.0 - abc broker\nagents/bug-fix 2.0 - def -\n")
    got = {}

    def source(project, location, connection):
        got.update(project=project, location=location, connection=connection)
        return lambda repo: "ghs_x"

    monkeypatch.setattr(build_tokens, "cloud_build_token", source)
    monkeypatch.setenv("PROJECT_ID", "p")
    monkeypatch.setenv("LOCATION", "us-west1")
    out = tmp_path / "tokens"

    args = ["build-tokens", "--plan", str(plan), "--output", str(out)]
    assert _run([*args, "--root", str(tmp_path)]) == 0
    assert got == {
        "project": "p",
        "location": "us-west1",
        "connection": "github-mozilla",
    }
    assert (out / "perf-triage").read_text() == "ghs_x"


def test_no_credentials_are_touched_when_no_agent_needs_a_token(tmp_path, monkeypatch):
    _agent(tmp_path, "bug-fix", NO_BUILD)
    plan = tmp_path / "plan.txt"
    plan.write_text("agents/bug-fix 2.0 - def -\n")

    def source(*a):
        raise AssertionError("no token expected")

    monkeypatch.setattr(build_tokens, "cloud_build_token", source)
    args = ["build-tokens", "--plan", str(plan), "--output", str(tmp_path / "t")]
    assert _run([*args, "--root", str(tmp_path)]) == 0


def test_it_needs_the_project_and_location(tmp_path, monkeypatch):
    _agent(tmp_path, "perf-triage", PLUGINS)
    plan = tmp_path / "plan.txt"
    plan.write_text("agents/perf-triage 1.0 - abc broker\n")
    monkeypatch.delenv("PROJECT_ID", raising=False)
    monkeypatch.delenv("LOCATION", raising=False)
    args = ["build-tokens", "--plan", str(plan), "--output", str(tmp_path / "t")]
    assert _run([*args, "--root", str(tmp_path)]) == 1


class _Resp:
    def __init__(self, status=200, body=None, bad_json=False):
        self.status_code = status
        self.ok = status < 400
        self._body = body
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not JSON")
        return self._body


def _session(post):
    class Session:
        def __init__(self, credentials):
            pass

        def post(self, url, json, timeout):
            return post(url)

    return Session


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setattr(build_tokens.google.auth, "default", lambda scopes: ("c", "p"))


def test_a_token_comes_from_the_linked_repository(credentials, monkeypatch):
    urls = []

    def post(url):
        urls.append(url)
        return _Resp(body={"token": "ghs_x"})

    monkeypatch.setattr(build_tokens, "AuthorizedSession", _session(post))
    token = build_tokens.cloud_build_token("p", "us-west1", "github-mozilla")

    assert token("mozilla/internal-aidev-plugins") == "ghs_x"
    assert urls == [
        "https://cloudbuild.googleapis.com/v2/projects/p/locations/us-west1"
        "/connections/github-mozilla/repositories/internal-aidev-plugins"
        ":accessReadToken"
    ]


def _raise(exc):
    def post(url):
        raise exc

    return post


@pytest.mark.parametrize(
    "post",
    [
        _raise(requests.Timeout()),
        _raise(requests.ConnectionError()),
        _raise(google.auth.exceptions.RefreshError("refresh")),
        lambda url: _Resp(status=403),
        lambda url: _Resp(bad_json=True),
        lambda url: _Resp(body={"no": "token"}),
    ],
    ids=["timeout", "connection", "auth refresh", "403", "not json", "no token"],
)
def test_any_failure_costs_only_that_agent(credentials, monkeypatch, tmp_path, post):
    _agent(tmp_path, "a", PLUGINS)
    monkeypatch.setattr(build_tokens, "AuthorizedSession", _session(post))
    token = build_tokens.cloud_build_token("p", "us-west1", "github-mozilla")
    configs = {"agents/a": build_tokens.load(tmp_path / "agents/a/hackbot.toml")}

    out = tmp_path / "tokens"
    assert build_tokens.write_tokens(configs, out, token) == ["agents/a"]
    assert list(out.iterdir()) == []


def test_missing_credentials_stop_the_step(monkeypatch, tmp_path, capsys):
    # The Build and Deploy steps need the same credentials, so nothing would be
    # released anyway: fail at once, saying why.
    def default(scopes):
        raise google.auth.exceptions.DefaultCredentialsError("no credentials")

    monkeypatch.setattr(build_tokens.google.auth, "default", default)
    monkeypatch.setenv("PROJECT_ID", "p")
    monkeypatch.setenv("LOCATION", "us-west1")
    _agent(tmp_path, "a", PLUGINS)
    plan = tmp_path / "plan.txt"
    plan.write_text("agents/a 1.0 - abc -\n")

    args = ["build-tokens", "--plan", str(plan), "--output", str(tmp_path / "t")]
    with pytest.raises(google.auth.exceptions.DefaultCredentialsError):
        _run([*args, "--root", str(tmp_path)])


def test_a_timeout_for_one_agent_does_not_stop_the_step(
    credentials, monkeypatch, tmp_path
):
    _agent(tmp_path, "a", PLUGINS)
    _agent(tmp_path, "b", PLUGINS)
    plan = tmp_path / "plan.txt"
    plan.write_text("agents/a 1.0 - abc -\nagents/b 1.0 - def -\n")
    calls = []

    def post(url):
        calls.append(url)
        if len(calls) == 1:
            raise requests.ReadTimeout()
        return _Resp(body={"token": "ghs_b"})

    monkeypatch.setattr(build_tokens, "AuthorizedSession", _session(post))
    monkeypatch.setenv("PROJECT_ID", "p")
    monkeypatch.setenv("LOCATION", "us-west1")
    out = tmp_path / "tokens"

    args = ["build-tokens", "--plan", str(plan), "--output", str(out)]
    assert _run([*args, "--root", str(tmp_path)]) == 0
    assert [p.name for p in out.iterdir()] == ["b"]
