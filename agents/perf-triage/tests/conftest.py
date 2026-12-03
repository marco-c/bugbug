from pathlib import Path

import pytest
from hackbot_agents.perf_triage import plugin


@pytest.fixture(autouse=True)
def _perf_plugin_env(monkeypatch):
    """Run every test as the agent runs, after ensure_perf_plugin().

    The plugin is in place, with no rankings override. Going through
    monkeypatch also undoes what ensure_perf_plugin() writes to os.environ.
    """
    monkeypatch.setattr(plugin, "BAKED_PERF_PLUGIN_DIR", Path("/plugins/perf"))
    monkeypatch.setenv("PERF_TRIAGE_TOP_SITES", "")
    monkeypatch.delenv("PERF_TRIAGE_TOP_SITES")
