"""Small shared TestRail API client.

The client reuses one connection pool across requests. Close it when done,
either with ``async with`` or by calling :meth:`TestRailClient.close`.
"""

from types import TracebackType
from typing import Any, Self

import httpx

from testrail_client.config import TestRailSettings
from testrail_client.models import (
    Case,
    CaseResult,
    CaseStep,
    CaseType,
    Result,
    Run,
    Section,
    Status,
    Suite,
    Template,
    _CaseTypesResponse,
    _ResultsResponse,
    _StatusesResponse,
    _TemplatesResponse,
)


class TestRailError(RuntimeError):
    """TestRail rejected a request; the message includes TestRail's reason."""


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text
    if isinstance(body, dict) and body.get("error"):
        return str(body["error"])
    return response.text


class TestRailClient:
    def __init__(self, settings: TestRailSettings | None = None) -> None:
        self.settings = settings or TestRailSettings.from_env()
        self._http = httpx.AsyncClient(
            auth=(self.settings.username, self.settings.api_key),
            headers={"Content-Type": "application/json"},
            timeout=self.settings.timeout_seconds,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    @property
    def base_url(self) -> str:
        return self.settings.url.rstrip("/")

    def suite_url(self, suite_id: int) -> str:
        return f"{self.base_url}/index.php?/suites/view/{suite_id}"

    def _api_url(self, endpoint: str) -> str:
        return f"{self.base_url}/index.php?/api/v2/{endpoint.lstrip('/')}"

    async def request(
        self, method: str, endpoint: str, data: dict[str, Any] | None = None
    ) -> dict[str, Any] | list[Any]:
        response = await self._http.request(method, self._api_url(endpoint), json=data)
        if response.is_error:
            raise TestRailError(
                f"TestRail returned {response.status_code} for {endpoint}: "
                f"{_error_detail(response)}"
            )
        if not response.content:
            return {}
        result = response.json()
        if not isinstance(result, (dict, list)):
            raise RuntimeError("TestRail returned an unexpected response")
        return result

    async def get_case_types(self) -> list[CaseType]:
        response = await self.request("GET", "get_case_types")
        return _CaseTypesResponse.model_validate(response).root

    async def get_templates(self) -> list[Template]:
        response = await self.request(
            "GET", f"get_templates/{self.settings.project_id}"
        )
        return _TemplatesResponse.model_validate(response).root

    async def get_statuses(self) -> list[Status]:
        response = await self.request("GET", "get_statuses")
        return _StatusesResponse.model_validate(response).root

    async def add_suite(self, name: str) -> Suite:
        response = await self.request(
            "POST",
            f"add_suite/{self.settings.project_id}",
            {"name": name},
        )
        return Suite.model_validate(response)

    async def add_section(self, suite_id: int, name: str) -> Section:
        response = await self.request(
            "POST",
            f"add_section/{self.settings.project_id}",
            {"suite_id": suite_id, "name": name},
        )
        return Section.model_validate(response)

    async def add_case(
        self,
        section_id: int,
        *,
        title: str,
        type_id: int,
        template_id: int,
        steps: list[CaseStep],
        preconditions: str | None = None,
        labels: list[str] | None = None,
        custom_fields: dict[str, Any] | None = None,
    ) -> Case:
        payload: dict[str, Any] = {
            "title": title,
            "type_id": type_id,
            "template_id": template_id,
            "custom_steps_separated": [step.model_dump() for step in steps],
        }
        if preconditions:
            payload["custom_preconds"] = preconditions
        if labels:
            payload["labels"] = labels
        if custom_fields:
            payload.update(custom_fields)
        response = await self.request("POST", f"add_case/{section_id}", payload)
        return Case.model_validate(response)

    async def add_run(
        self,
        *,
        suite_id: int,
        case_ids: list[int],
        name: str,
        description: str | None = None,
    ) -> Run:
        payload: dict[str, Any] = {
            "name": name,
            "suite_id": suite_id,
            "include_all": False,
            "case_ids": case_ids,
        }
        if description:
            payload["description"] = description
        response = await self.request(
            "POST",
            f"add_run/{self.settings.project_id}",
            payload,
        )
        return Run.model_validate(response)

    async def add_results_for_cases(
        self, run_id: int, results: list[CaseResult]
    ) -> list[Result]:
        response = await self.request(
            "POST",
            f"add_results_for_cases/{run_id}",
            {"results": [result.model_dump() for result in results]},
        )
        return _ResultsResponse.model_validate(response).root
