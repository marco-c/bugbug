"""Tests for hackbot.toml parsing into HackbotConfig."""

from pathlib import Path

import pytest
from hackbot_runtime.config import HackbotConfig, load_config
from pydantic import ValidationError

FULL_TOML = """
[source]
repo_url = "https://example.com/repo.git"
checkout_path = "/workspace/repo"

[firefox]
enabled = true
objdir = "objdir-custom"
"""

RUNNER = '\n[[deploy.runner]]\nname = "default"\nruntime = "cloud_run_job"\ncpu = "6"\n'


def test_load_full_config(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text(FULL_TOML + RUNNER)

    cfg = load_config(path)

    assert cfg.source is not None
    assert cfg.source.repo_url == "https://example.com/repo.git"
    assert cfg.source.checkout_path == Path("/workspace/repo")
    assert cfg.firefox is not None
    assert cfg.firefox.enabled is True
    assert cfg.firefox.objdir == "objdir-custom"


def test_missing_file_raises(tmp_path):
    # load_config is strict; the "no config" fallback lives in discovery
    # (_resolve_config), which never hands a missing path to load_config.
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does-not-exist.toml")


def test_missing_tables_default_to_none(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text('[source]\nrepo_url = "https://example.com/repo.git"\n' + RUNNER)

    cfg = load_config(path)

    assert cfg.source is not None
    # checkout_path falls back to the SourceConfig default.
    assert cfg.source.checkout_path == Path("/workspace/source")
    assert cfg.firefox is None


def test_firefox_defaults(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text("[firefox]\n" + RUNNER)

    cfg = load_config(path)

    assert cfg.firefox is not None
    assert cfg.firefox.enabled is True
    assert cfg.firefox.objdir == "objdir-ff-asan"


def test_llm_provider_defaults_to_anthropic(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text(FULL_TOML + RUNNER)

    cfg = load_config(path)

    assert [p.name for p in cfg.llm_provider] == ["anthropic"]


def test_llm_provider_entries_are_read(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text(FULL_TOML + RUNNER + '\n[[llm_provider]]\nname = "openai"\n')

    cfg = load_config(path)

    assert [p.name for p in cfg.llm_provider] == ["openai"]


# The [deploy] table belongs to tools/hackbot-deploy. It sits in the same file,
# and the runtime reads only whether a runner has a broker: making HackbotConfig
# strict about the rest would stop every deployed agent from starting.
REPO_AGENT_TOMLS = sorted((Path(__file__).parents[3] / "agents").glob("*/hackbot.toml"))


def test_deploy_table_tells_only_whether_there_is_a_broker(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text(
        FULL_TOML
        + RUNNER
        + "\n[deploy.runner.broker]\n"
        + '\n[[deploy.runner]]\nname = "android"\nruntime = "cloud_batch"\n'
    )

    cfg = load_config(path)

    assert cfg.source is not None
    assert cfg.has_broker


def test_an_agent_without_a_broker_has_none(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text(FULL_TOML + RUNNER)

    assert not load_config(path).has_broker
    assert not HackbotConfig.empty().has_broker


def test_a_config_without_a_runner_does_not_load(tmp_path):
    path = tmp_path / "hackbot.toml"
    path.write_text(FULL_TOML)

    with pytest.raises(ValidationError):
        load_config(path)


@pytest.mark.parametrize("path", REPO_AGENT_TOMLS, ids=lambda p: p.parent.name)
def test_every_agent_config_loads(path):
    load_config(path)
