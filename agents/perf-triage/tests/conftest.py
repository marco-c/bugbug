from pathlib import Path

import pytest
from hackbot_agents.perf_triage import plugin


@pytest.fixture(autouse=True)
def _perf_plugin_env(monkeypatch):
    """Run every test as the agent runs, after ensure_perf_plugin().

    The plugin is chosen, with no rankings override and no local plugin. Going
    through monkeypatch also undoes what ensure_perf_plugin() writes to
    os.environ.
    """
    monkeypatch.setattr(plugin, "selected", lambda: Path("/plugins/perf"))
    for v in ("PERF_TRIAGE_TOP_SITES", "PERF_PLUGIN_LOCAL_DIR"):
        monkeypatch.setenv(v, "")
        monkeypatch.delenv(v)
