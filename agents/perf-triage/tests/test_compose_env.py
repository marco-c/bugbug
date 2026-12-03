"""Every AgentInputs field must be passed through by compose, or Docker drops it."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

COMPOSE = Path(__file__).resolve().parents[1] / "compose.yml"


def _env() -> dict[str, str | None]:
    spec = yaml.safe_load(COMPOSE.read_text())
    env = spec["services"]["perf-triage-agent"]["environment"]
    return {
        item.split("=", 1)[0].strip(): (item.split("=", 1)[1] if "=" in item else None)
        for item in env
    }


def test_every_agent_input_is_passed_through():
    from hackbot_agents.perf_triage.__main__ import AgentInputs

    missing = {n.upper() for n in AgentInputs.model_fields} - set(_env())
    assert not missing


def test_calculator_and_rankings_are_passed_through():
    env = _env()
    assert "PERF_TRIAGE_PATH" in env
    assert "PERF_TRIAGE_TOP_SITES" not in env


def test_the_build_token_never_reaches_the_container():
    spec = yaml.safe_load(COMPOSE.read_text())
    agent = spec["services"]["perf-triage-agent"]
    assert agent["build"]["secrets"] == ["github_token"]
    assert spec["secrets"]["github_token"] == {"environment": "GITHUB_TOKEN"}
    # Blanked, so a GITHUB_TOKEN in ../../.env (env_file) can't reach the model.
    assert _env()["GITHUB_TOKEN"] == ""


def test_the_dockerfile_copies_from_a_repository_the_build_table_names():
    import tomllib

    agent = Path(__file__).resolve().parents[1]
    build = tomllib.loads((agent / "hackbot.toml").read_text())["build"]
    assert [d["repository"] for d in build["github"]] == [
        "mozilla/internal-aidev-plugins"
    ]
    dockerfile = (agent / "Dockerfile").read_text()
    assert (
        "COPY --from=repo-fetch /repos/internal-aidev-plugins/plugins/perf"
        in dockerfile
    )
    assert "source=agents/perf-triage/hackbot.toml" in dockerfile
    assert (agent.parents[1] / "tools/hackbot-deploy/scripts/fetch_repos.py").is_file()


def test_a_local_checkout_is_mounted_where_plugin_py_looks():
    from hackbot_agents.perf_triage import plugin

    spec = yaml.safe_load(COMPOSE.read_text())
    volumes = spec["services"]["perf-triage-agent"]["volumes"]
    assert (
        "${PERF_PLUGIN_LOCAL_DIR:-${HOME}/hackbot/no-local-plugin}"
        f":{plugin.MOUNTED_PERF_PLUGIN_DIR}:ro"
    ) in volumes
    # Passed through so plugin.py knows it was asked for.
    assert _env()["PERF_PLUGIN_LOCAL_DIR"] is None


def test_every_module_the_dockerfile_runs_exists():
    # Left out of the first split from perf-repro-agent: every run then failed
    # closed as "bug lookup failed", which no other test noticed.
    import importlib
    import re
    from pathlib import Path

    dockerfile = (Path(__file__).parents[1] / "Dockerfile").read_text()
    modules = re.findall(r'CMD \["python", "-m", "([\w.]+)"\]', dockerfile)
    assert "hackbot_agents.perf_triage.broker" in modules
    for module in modules:
        assert importlib.util.find_spec(module) is not None, module
