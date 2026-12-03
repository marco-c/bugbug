from pathlib import Path

import pytest
from hackbot_deploy import build_tokens, cli

REV = "8" * 40
PLUGINS = (
    f'[[build.github]]\nrepository = "mozilla/internal-aidev-plugins"\nrev = "{REV}"\n'
)
NO_BUILD = "[deploy]\nruntime = 'cloud_run_job'\n"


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
