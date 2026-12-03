import os

import pytest
from hackbot_agents.perf_triage import plugin


def _make_plugin(root):
    p = root / "plugins" / "perf"
    (p / "skills" / "triage-perf-bug").mkdir(parents=True)
    (p / "skills" / "triage-perf-bug" / "SKILL.md").write_text("x")
    (p / "data").mkdir()
    (p / "data" / "top_sites.json").write_text("{}")
    return p


@pytest.fixture
def baked(tmp_path, monkeypatch):
    p = _make_plugin(tmp_path / "baked")
    monkeypatch.setattr(plugin, "BAKED_PERF_PLUGIN_DIR", p)
    return p


def test_the_baked_in_plugin_is_used_and_supplies_the_rankings(baked):
    assert plugin.ensure_perf_plugin() == baked
    assert os.environ["PERF_TRIAGE_TOP_SITES"] == str(baked / "data" / "top_sites.json")
    assert plugin.perf_plugin() == [{"type": "local", "path": str(baked)}]


def test_an_explicit_rankings_path_is_kept(baked, monkeypatch):
    monkeypatch.setenv("PERF_TRIAGE_TOP_SITES", "/elsewhere.json")
    plugin.ensure_perf_plugin()
    assert os.environ["PERF_TRIAGE_TOP_SITES"] == "/elsewhere.json"


def test_a_plugin_without_the_rankings_stops_the_run(baked):
    (baked / "data" / "top_sites.json").unlink()
    with pytest.raises(RuntimeError, match="no perf plugin"):
        plugin.ensure_perf_plugin()


def test_no_plugin_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(plugin, "BAKED_PERF_PLUGIN_DIR", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="no perf plugin"):
        plugin.ensure_perf_plugin()
