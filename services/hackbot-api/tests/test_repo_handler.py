"""Tests for the apply-side backout handler."""

import pytest
from app.action_handlers import ApplyContext, repo_handler
from app.action_handlers.registry import get_handler
from lando_client import LandoClient, LandoUnavailableError

_PARAMS = {"repo_name": "firefox-autoland", "commits": ["b" * 40, "a" * 40]}


@pytest.fixture(autouse=True)
def _lando_env(monkeypatch):
    monkeypatch.setenv("LANDO_ACCESS_TOKEN", "token")
    repo_handler._client.cache_clear()
    yield
    repo_handler._client.cache_clear()


def _ctx():
    async def download(key):
        raise AssertionError("a backout reads no artifact")

    return ApplyContext(
        run_id="run-1",
        agent="test-repair",
        download_artifact=download,
        hackbot_client=object(),
    )


def test_handler_is_registered():
    assert isinstance(get_handler("repo.backout"), repo_handler.BackoutHandler)


async def test_apply_reverts_the_recorded_commits(monkeypatch):
    calls = []

    async def fake_revert(
        self, repo_name, commits, *, failed_task_type=None, failed_test_path=None
    ):
        calls.append((repo_name, commits, failed_task_type, failed_test_path))
        return 77

    monkeypatch.setattr(LandoClient, "revert_commits", fake_revert)

    params = {
        **_PARAMS,
        "failed_task_type": "xpcshell",
        "failed_test_path": "dom/test/test_a.js",
    }
    result = await repo_handler.BackoutHandler().apply(params, _ctx())

    assert result.status == "applied"
    assert calls == [
        ("firefox-autoland", ["b" * 40, "a" * 40], "xpcshell", "dom/test/test_a.js")
    ]
    assert result.result == {
        "job_id": 77,
        "url": "https://lando.moz.tools/api/jobs/77/",
    }


async def test_apply_reports_a_lando_rejection(monkeypatch):
    async def fake_revert(self, *args, **kwargs):
        raise RuntimeError("Lando returned HTTP 403: not allowed to revert commits")

    monkeypatch.setattr(LandoClient, "revert_commits", fake_revert)

    result = await repo_handler.BackoutHandler().apply(_PARAMS, _ctx())

    assert result.status == "failed"
    assert "not allowed to revert commits" in result.error


async def test_apply_says_when_lando_is_only_temporarily_unavailable(monkeypatch):
    async def fake_revert(self, *args, **kwargs):
        raise LandoUnavailableError("Lando returned HTTP 503", status=503)

    monkeypatch.setattr(LandoClient, "revert_commits", fake_revert)

    result = await repo_handler.BackoutHandler().apply(_PARAMS, _ctx())

    assert result.status == "failed"
    assert result.error.startswith("Lando is unavailable, retry later")
