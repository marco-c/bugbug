import functools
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


@pytest.fixture(autouse=True)
def _real_selection(monkeypatch):
    # conftest pins the choice for the other tests; these test it, each with a
    # fresh cache.
    monkeypatch.setattr(plugin, "selected", functools.cache(plugin._select))


@pytest.fixture
def baked(tmp_path, monkeypatch):
    p = _make_plugin(tmp_path / "baked")
    monkeypatch.setattr(plugin, "BAKED_PERF_PLUGIN_DIR", p)
    return p


@pytest.fixture
def local(tmp_path, monkeypatch):
    p = _make_plugin(tmp_path / "local")
    monkeypatch.setattr(plugin, "MOUNTED_PERF_PLUGIN_DIR", p)
    return p


def test_the_baked_in_plugin_is_used_and_supplies_the_rankings(baked):
    assert plugin.ensure_perf_plugin() == baked
    assert os.environ["PERF_TRIAGE_TOP_SITES"] == str(baked / "data" / "top_sites.json")
    assert plugin.perf_plugin() == [{"type": "local", "path": str(baked)}]


def test_a_local_checkout_is_ignored_unless_asked_for(baked, local):
    # Compose always mounts something there; only the variable opts in.
    assert plugin.ensure_perf_plugin() == baked


def test_asking_for_the_local_checkout_uses_it(baked, local, monkeypatch):
    monkeypatch.setenv(
        "PERF_PLUGIN_LOCAL_DIR", "/Users/me/internal-aidev-plugins/plugins/perf"
    )
    assert plugin.ensure_perf_plugin() == local
    assert plugin.perf_plugin() == [{"type": "local", "path": str(local)}]


def test_asking_for_a_local_checkout_that_is_not_there_stops_the_run(
    baked, tmp_path, monkeypatch
):
    # The empty placeholder compose mounts, or a wrong path: never a silent
    # fallback to the baked-in plugin.
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(plugin, "MOUNTED_PERF_PLUGIN_DIR", empty)
    monkeypatch.setenv("PERF_PLUGIN_LOCAL_DIR", "/Users/me/wrong")
    with pytest.raises(RuntimeError, match="PERF_PLUGIN_LOCAL_DIR=/Users/me/wrong"):
        plugin.ensure_perf_plugin()


def test_the_choice_is_made_once_per_run(baked, tmp_path, monkeypatch):
    assert plugin.ensure_perf_plugin() == baked
    # Even if the baked-in plugin went away, the run keeps what it chose.
    monkeypatch.setattr(plugin, "BAKED_PERF_PLUGIN_DIR", tmp_path / "gone")
    assert plugin.perf_plugin() == [{"type": "local", "path": str(baked)}]


def test_an_explicit_rankings_path_is_kept(baked, monkeypatch):
    monkeypatch.setenv("PERF_TRIAGE_TOP_SITES", "/elsewhere.json")
    plugin.ensure_perf_plugin()
    assert os.environ["PERF_TRIAGE_TOP_SITES"] == "/elsewhere.json"


def test_a_plugin_without_the_rankings_stops_the_run(baked):
    (baked / "data" / "top_sites.json").unlink()
    with pytest.raises(RuntimeError, match="no perf plugin"):
        plugin.ensure_perf_plugin()


def test_a_local_checkout_without_the_rankings_stops_the_run(baked, local, monkeypatch):
    (local / "data" / "top_sites.json").unlink()
    monkeypatch.setenv("PERF_PLUGIN_LOCAL_DIR", "/Users/me/checkout/plugins/perf")
    with pytest.raises(RuntimeError, match="is not the perf plugin"):
        plugin.ensure_perf_plugin()


def test_no_plugin_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(plugin, "BAKED_PERF_PLUGIN_DIR", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="no perf plugin"):
        plugin.ensure_perf_plugin()
