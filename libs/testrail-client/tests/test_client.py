"""Tests for the shared TestRail client."""

import httpx
import pytest
from pydantic import ValidationError
from testrail_client import CaseResult, CaseStep, CaseType, Suite
from testrail_client import TestRailClient as Client
from testrail_client import TestRailSettings as Settings
from testrail_client import client as client_module


class _FakeResponse:
    is_error = False

    def __init__(self, payload=None, content: bytes | None = None):
        self._payload = payload
        self.content = b"{}" if content is None else content

    def json(self):
        return self._payload


def _settings(**kwargs) -> Settings:
    defaults = {
        "username": "qa@example.com",
        "api_key": "secret",
        "project_id": 73,
    }
    defaults.update(kwargs)
    return Settings(**defaults)


def _client(**kwargs) -> Client:
    return Client(_settings(**kwargs))


def _capture_request(monkeypatch, payload) -> dict:
    captured: dict = {"clients": []}

    class _FakeAsyncClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            captured["clients"].append(self)
            self.closed = False

        async def aclose(self):
            self.closed = True

        async def request(self, method, url, **kwargs):
            captured.update(method=method, url=url, **kwargs)
            return _FakeResponse(payload(url) if callable(payload) else payload)

    monkeypatch.setattr(client_module.httpx, "AsyncClient", _FakeAsyncClient)
    return captured


async def test_request_uses_basic_authentication(monkeypatch):
    captured = _capture_request(monkeypatch, {"id": 10})

    result = await _client(url="https://testrail.example/").request(
        "POST", "add_suite/73", {"name": "Suite"}
    )

    assert result == {"id": 10}
    assert captured["url"] == (
        "https://testrail.example/index.php?/api/v2/add_suite/73"
    )
    assert captured["auth"] == ("qa@example.com", "secret")
    assert captured["headers"] == {"Content-Type": "application/json"}
    assert captured["json"] == {"name": "Suite"}
    assert captured["timeout"] == 30


async def test_request_allows_empty_response(monkeypatch):
    class _FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def request(self, method, url, **kwargs):
            return _FakeResponse(content=b"")

    monkeypatch.setattr(client_module.httpx, "AsyncClient", _FakeAsyncClient)

    assert await _client().request("POST", "add_suite/73") == {}


async def test_request_requires_json_object_or_array(monkeypatch):
    _capture_request(monkeypatch, "not-json-object")

    with pytest.raises(RuntimeError, match="unexpected response"):
        await _client().request("GET", "get_projects")


async def test_endpoint_response_is_typed(monkeypatch):
    _capture_request(
        monkeypatch,
        [{"id": "6", "name": "Functional", "future": True}],
    )

    result = await _client().get_case_types()

    assert result == [CaseType(id=6, name="Functional")]


async def test_single_resource_response_is_typed(monkeypatch):
    _capture_request(monkeypatch, {"id": "10", "name": "Suite"})

    assert await _client().add_suite("Suite") == Suite(id=10)


async def test_endpoint_response_is_validated(monkeypatch):
    _capture_request(monkeypatch, [{"name": "Functional"}])

    with pytest.raises(ValidationError):
        await _client().get_case_types()


@pytest.mark.parametrize(
    ("method_name", "response"),
    [
        ("get_case_types", {"case_types": [{"id": 1, "name": "Functional"}]}),
        ("get_templates", {"templates": [{"id": 1, "name": "Steps"}]}),
        ("get_statuses", {"statuses": [{"id": 1, "name": "passed"}]}),
        ("add_results_for_cases", {"results": [{"id": 1}]}),
    ],
)
async def test_list_endpoints_reject_unexpected_response_shape(
    monkeypatch, method_name, response
):
    _capture_request(monkeypatch, response)
    client = _client()

    with pytest.raises(ValidationError):
        if method_name == "add_results_for_cases":
            await client.add_results_for_cases(1, [])
        else:
            await getattr(client, method_name)()


async def test_endpoint_wrappers(monkeypatch):
    captured = _capture_request(
        monkeypatch,
        lambda url: (
            [{"id": 10, "name": "Functional"}]
            if "/get_" in url or "/add_results_for_cases/" in url
            else {"id": 10}
        ),
    )
    client = _client()

    await client.get_case_types()
    assert captured["method"] == "GET"
    assert captured["url"].endswith("/get_case_types")

    await client.get_templates()
    assert captured["url"].endswith("/get_templates/73")

    await client.get_statuses()
    assert captured["url"].endswith("/get_statuses")

    await client.add_suite("Suite")
    assert captured["url"].endswith("/add_suite/73")
    assert captured["json"] == {"name": "Suite"}

    await client.add_section(10, "Cases")
    assert captured["url"].endswith("/add_section/73")
    assert captured["json"] == {"suite_id": 10, "name": "Cases"}

    await client.add_case(
        20,
        title="Case",
        type_id=6,
        template_id=2,
        steps=[CaseStep(content="Open", expected="It opens")],
        preconditions="A PDF is available.",
        labels=["AI Generated"],
        custom_fields={"custom_automation_status": 1},
    )
    assert captured["url"].endswith("/add_case/20")
    assert captured["json"] == {
        "title": "Case",
        "type_id": 6,
        "template_id": 2,
        "custom_steps_separated": [{"content": "Open", "expected": "It opens"}],
        "custom_preconds": "A PDF is available.",
        "labels": ["AI Generated"],
        "custom_automation_status": 1,
    }

    await client.add_run(suite_id=10, case_ids=[101], name="Run", description="Summary")
    assert captured["url"].endswith("/add_run/73")
    assert captured["json"] == {
        "name": "Run",
        "suite_id": 10,
        "include_all": False,
        "case_ids": [101],
        "description": "Summary",
    }

    await client.add_results_for_cases(
        301, [CaseResult(case_id=101, status_id=1, comment="ok")]
    )
    assert captured["url"].endswith("/add_results_for_cases/301")
    assert captured["json"] == {
        "results": [{"case_id": 101, "status_id": 1, "comment": "ok"}]
    }


async def test_optional_fields_are_left_out_when_empty(monkeypatch):
    captured = _capture_request(monkeypatch, {"id": 10})
    client = _client()

    await client.add_case(20, title="Case", type_id=6, template_id=2, steps=[])
    assert captured["json"] == {
        "title": "Case",
        "type_id": 6,
        "template_id": 2,
        "custom_steps_separated": [],
    }

    await client.add_run(suite_id=10, case_ids=[101], name="Run", description="")
    assert "description" not in captured["json"]


async def test_error_includes_testrail_reason(monkeypatch):
    class _ErrorClient:
        def __init__(self, **kwargs):
            pass

        async def request(self, method, url, **kwargs):
            return httpx.Response(
                400,
                json={"error": "Field :custom_automation_status is a required field."},
            )

    monkeypatch.setattr(client_module.httpx, "AsyncClient", _ErrorClient)

    with pytest.raises(
        client_module.TestRailError,
        match="add_case/20: Field :custom_automation_status",
    ):
        await _client().add_case(20, title="Case", type_id=6, template_id=2, steps=[])


def test_suite_url_default_base():
    assert (
        _client().suite_url(42)
        == "https://mozilla.testrail.io/index.php?/suites/view/42"
    )


def test_suite_url_injected_base():
    assert (
        _client(url="https://testrail.example/").suite_url(42)
        == "https://testrail.example/index.php?/suites/view/42"
    )


def test_from_env_reads_environment(monkeypatch):
    monkeypatch.setenv("TESTRAIL_USERNAME", "qa@example.com")
    monkeypatch.setenv("TESTRAIL_API_KEY", "secret")
    monkeypatch.setenv("TESTRAIL_PROJECT_ID", "73")
    monkeypatch.setenv("TESTRAIL_URL", "https://testrail.env.example")

    settings = Settings.from_env()

    assert isinstance(settings, Settings)
    assert settings.username == "qa@example.com"
    assert settings.api_key == "secret"
    assert settings.project_id == 73
    assert settings.url == "https://testrail.env.example"


def test_missing_required_env_rejected(monkeypatch):
    monkeypatch.delenv("TESTRAIL_USERNAME", raising=False)
    monkeypatch.delenv("TESTRAIL_API_KEY", raising=False)
    monkeypatch.delenv("TESTRAIL_PROJECT_ID", raising=False)

    with pytest.raises(ValidationError):
        Settings.from_env()


def test_invalid_project_id_rejected():
    with pytest.raises(ValidationError):
        Settings(
            username="qa@example.com",
            api_key="secret",
            project_id="grave-yard",
        )


async def test_custom_timeout_is_passed(monkeypatch):
    captured = _capture_request(monkeypatch, {})
    await _client(timeout_seconds=5).request("GET", "get_projects")
    assert captured["timeout"] == 5


async def test_requests_share_one_http_client(monkeypatch):
    captured = _capture_request(monkeypatch, {"id": 10})
    client = _client()

    await client.request("GET", "get_case_types")
    await client.request("GET", "get_statuses")

    assert len(captured["clients"]) == 1


async def test_context_manager_closes_http_client(monkeypatch):
    captured = _capture_request(monkeypatch, {"id": 10})

    async with _client() as client:
        assert isinstance(client, Client)
        await client.request("GET", "get_case_types")
        assert not captured["clients"][0].closed

    assert captured["clients"][0].closed


async def test_close_closes_http_client(monkeypatch):
    captured = _capture_request(monkeypatch, {})
    client = _client()

    await client.close()

    assert captured["clients"][0].closed


def test_defaults_from_env_when_no_settings(monkeypatch):
    monkeypatch.setenv("TESTRAIL_USERNAME", "qa@example.com")
    monkeypatch.setenv("TESTRAIL_API_KEY", "secret")
    monkeypatch.setenv("TESTRAIL_PROJECT_ID", "73")

    client = Client()

    assert client.settings.username == "qa@example.com"
    assert client.settings.project_id == 73


def test_client_uses_httpx():
    assert client_module.httpx is httpx
