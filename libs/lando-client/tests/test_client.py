"""Tests for the shared Lando client."""

import json
import re
from base64 import b64decode

import httpx
import pytest
from lando_client import (
    LandoAPIError,
    LandoClient,
    LandoRequestError,
    LandoSettings,
    LandoUnavailableError,
    encode_patch,
)
from lando_client import client as client_module
from pydantic import ValidationError


def _client(**kwargs) -> LandoClient:
    return LandoClient(LandoSettings(access_token="token", **kwargs))


def _capture_post(monkeypatch, *answers: httpx.Response | Exception) -> dict:
    """Answer requests with `answers` in turn (the last one repeats); capture them."""
    captured: dict = {"calls": 0}
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content)
        captured["headers"] = request.headers
        answer = answers[min(captured["calls"], len(answers) - 1)]
        captured["calls"] += 1
        if isinstance(answer, Exception):
            raise answer
        return answer

    def fake_async_client(**kwargs):
        return real_async_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(client_module.httpx, "AsyncClient", fake_async_client)
    return captured


def test_access_token_is_required():
    with pytest.raises(ValidationError):
        LandoSettings(access_token="")


def test_urls_are_built_from_the_configured_host():
    client = _client(url="https://lando-dev.allizom.org/")

    # A trailing slash in config must not double up in the URLs.
    assert client.job_url(7) == "https://lando-dev.allizom.org/landings/7"
    assert client.automation_job_url(7) == "https://lando-dev.allizom.org/api/jobs/7/"
    # Pointing at another deployment moves the Treeherder link with it, with no
    # second setting to keep in step.
    assert client.treeherder_url(7) == (
        "https://treeherder.mozilla.org/jobs?repo=try"
        "&landoInstance=lando-dev-2025&landoCommitID=7"
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://lando.moz.tools", "lando-prod-2025"),
        ("https://lando-dev.allizom.org", "lando-dev-2025"),
        ("https://api.lando.services.mozilla.com", "lando-prod"),
        ("https://api.dev.lando.nonprod.cloudops.mozgcp.net", "lando-dev"),
    ],
)
def test_instance_id_is_derived_from_the_host(url, expected):
    """Matches Treeherder's own instance -> host map (ui/helpers/url.js)."""
    assert _client(url=url).settings.instance_id == expected


def test_instance_id_defaults_to_prod_without_any_configuration():
    assert LandoSettings(access_token="t").instance_id == "lando-prod-2025"


def test_explicit_instance_id_wins_for_an_unknown_host():
    settings = LandoSettings(
        access_token="t", url="https://lando.example.test", instance_id="lando-local"
    )
    assert settings.instance_id == "lando-local"


def test_unknown_host_without_an_instance_id_is_rejected():
    """A wrong id points Treeherder at the wrong Lando, so never guess one."""
    with pytest.raises(ValidationError, match="Unknown Lando host"):
        LandoSettings(access_token="t", url="https://lando.example.test")


def test_treeherder_url_follows_the_repo():
    assert "repo=try-comm-central" in _client().treeherder_url(7, "try-comm-central")


def test_encode_patch_is_plain_base64():
    # Lando's schema rejects anything but `^[A-Za-z0-9+/]+={0,2}$`, so a long
    # patch must not come back wrapped across lines.
    patch = b"From abc\nSubject: [PATCH] a fix\n" * 50
    encoded = encode_patch(patch)

    assert re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", encoded)
    assert b64decode(encoded) == patch


async def test_submit_try_patches_posts_the_series_and_returns_the_job_id(monkeypatch):
    captured = _capture_post(monkeypatch, httpx.Response(201, json={"id": 4321}))

    job_id = await _client().submit_try_patches(["cGF0Y2g="], "a" * 40)

    assert job_id == 4321
    assert captured["url"] == "https://lando.moz.tools/api/try/patches"
    assert captured["headers"]["Authorization"] == "Bearer token"
    assert captured["headers"]["User-Agent"] == "Lando-User/Hackbot"
    assert captured["json"] == {
        "repo_name": "try",
        "base_commit": "a" * 40,
        "base_commit_vcs": "git",
        "patch_format": "git-format-patch",
        "patches": ["cGF0Y2g="],
    }


async def test_submit_try_patches_raises_with_lando_problem_detail(monkeypatch):
    _capture_post(
        monkeypatch,
        httpx.Response(
            400,
            json={
                "title": "Not a Try repository",
                "detail": "Repo autoland is not a Try repository.",
                "status": 400,
                "type": "about:blank",
            },
        ),
    )

    with pytest.raises(LandoAPIError) as excinfo:
        await _client().submit_try_patches(["cGF0Y2g="], "a" * 40)

    assert "Not a Try repository" in str(excinfo.value)
    assert "Repo autoland is not a Try repository." in str(excinfo.value)


async def test_submit_try_patches_raises_on_a_non_json_error(monkeypatch):
    """A 5xx from a proxy answers with HTML, not a problem detail."""
    _capture_post(
        monkeypatch, httpx.Response(503, text="<html>Service Unavailable</html>")
    )

    with pytest.raises(LandoAPIError) as excinfo:
        await _client().submit_try_patches(["cGF0Y2g="], "a" * 40)

    assert "HTTP 503" in str(excinfo.value)


async def test_submit_try_patches_raises_when_no_job_id_comes_back(monkeypatch):
    _capture_post(monkeypatch, httpx.Response(201, json={}))

    with pytest.raises(LandoAPIError) as excinfo:
        await _client().submit_try_patches(["cGF0Y2g="], "a" * 40)

    assert "no job id" in str(excinfo.value)


async def test_revert_commits_queues_a_revert_action(monkeypatch):
    captured = _capture_post(
        monkeypatch, httpx.Response(202, json={"job_id": 99, "status": "SUBMITTED"})
    )

    job_id = await _client().revert_commits("firefox-autoland", ["c" * 40])

    assert job_id == 99
    assert captured["url"] == "https://lando.moz.tools/api/repo/firefox-autoland"
    assert captured["headers"]["Authorization"] == "Bearer token"
    assert captured["json"] == {"actions": [{"action": "revert", "commit": "c" * 40}]}


async def test_revert_commits_sends_the_failure(monkeypatch):
    captured = _capture_post(monkeypatch, httpx.Response(202, json={"job_id": 99}))

    await _client().revert_commits(
        "firefox-autoland",
        ["c" * 40],
        failed_task_type="xpcshell",
        failed_test_path="dom/test/test_a.js",
    )

    assert captured["json"] == {
        "actions": [
            {
                "action": "revert",
                "commit": "c" * 40,
                "failed_task_type": "xpcshell",
                "failed_test_path": "dom/test/test_a.js",
            }
        ]
    }


async def test_revert_commits_queues_one_job_for_all_commits_in_order(monkeypatch):
    captured = _capture_post(monkeypatch, httpx.Response(202, json={"job_id": 99}))

    await _client().revert_commits(
        "firefox-autoland", ["b" * 40, "a" * 40], failed_task_type="xpcshell"
    )

    assert captured["calls"] == 1
    assert captured["json"] == {
        "actions": [
            {"action": "revert", "commit": "b" * 40, "failed_task_type": "xpcshell"},
            {"action": "revert", "commit": "a" * 40, "failed_task_type": "xpcshell"},
        ]
    }


async def test_revert_commits_raises_with_the_headless_error_details(monkeypatch):
    _capture_post(
        monkeypatch,
        httpx.Response(403, json={"details": "User is not allowed to revert commits."}),
    )

    with pytest.raises(LandoAPIError, match="not allowed to revert commits"):
        await _client().revert_commits("firefox-autoland", ["c" * 40])


async def _revert(monkeypatch, *answers) -> tuple[dict, int | Exception]:
    captured = _capture_post(monkeypatch, *answers)
    try:
        result = await _client().revert_commits("firefox-autoland", ["c" * 40])
    except LandoAPIError as exc:
        result = exc
    return captured, result


@pytest.mark.parametrize("status", [400, 403, 404])
async def test_a_rejected_request_raises_a_request_error(monkeypatch, status):
    captured, result = await _revert(
        monkeypatch, httpx.Response(status, json={"details": "no"})
    )

    assert isinstance(result, LandoRequestError)
    assert result.status == status
    assert captured["calls"] == 1


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_a_server_error_raises_unavailable_and_is_not_resent(monkeypatch, status):
    captured, result = await _revert(monkeypatch, httpx.Response(status))

    assert isinstance(result, LandoUnavailableError)
    assert result.status == status
    assert captured["calls"] == 1
