"""Small shared Lando API client.

Config is injected: pass a :class:`LandoSettings`, or let the client load one
from the environment when none is provided. The API is asynchronous.

The client reuses one connection pool across requests. Close it when done,
either with ``async with`` or by calling :meth:`LandoClient.close`.
"""

import base64
from types import TracebackType
from typing import Any, Self

import httpx

from lando_client.config import LandoSettings

TREEHERDER_URL = "https://treeherder.mozilla.org"

# The patch formats Lando accepts (`PatchFormat` in lando.main.scm.helpers).
PATCH_FORMAT_GIT = "git-format-patch"
PATCH_FORMAT_HG = "hgexport"


class LandoAPIError(Exception):
    """Lando rejected a request (or answered with something unusable)."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class LandoRequestError(LandoAPIError):
    """A 4xx: the request is wrong (bad input, token, permission); resending fails too."""


class LandoUnavailableError(LandoAPIError):
    """A 5xx or a rate limit: Lando could not handle the request now, e.g. while deploying."""


def encode_patch(patch: bytes) -> str:
    """Base64-encode one patch for the ``patches`` array."""
    return base64.b64encode(patch).decode("ascii")


class LandoClient:
    def __init__(self, settings: LandoSettings | None = None) -> None:
        self.settings = settings or LandoSettings.from_env()
        self._http = httpx.AsyncClient(
            base_url=f"{self.base_url}/api/",
            headers={
                "Authorization": f"Bearer {self.settings.access_token}",
                "User-Agent": self.settings.user_agent,
            },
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

    def job_url(self, job_id: int) -> str:
        """Lando's own page for a landing job (its live status)."""
        return f"{self.base_url}/landings/{job_id}"

    def automation_job_url(self, job_id: int) -> str:
        """Lando's page for a headless API job."""
        return f"{self.base_url}/api/jobs/{job_id}/"

    def treeherder_url(self, job_id: int, repo_name: str = "try") -> str:
        """Treeherder's view of a Lando try job.

        Keyed by ``landoCommitID`` rather than a revision because the push has
        no revision yet: Lando applies the patches asynchronously, so this URL
        is valid (if initially empty) the moment the job is created.
        """
        return (
            f"{TREEHERDER_URL}/jobs?repo={repo_name}"
            f"&landoInstance={self.settings.instance_id}"
            f"&landoCommitID={job_id}"
        )

    async def request(
        self, method: str, path: str, /, *, json: dict[str, Any]
    ) -> dict[str, Any]:
        """Call an API endpoint (relative to ``/api/``) and return its JSON body.

        Nothing is resent: Lando's write endpoints are not idempotent.

        Raises :class:`LandoRequestError` for a 4xx, :class:`LandoUnavailableError`
        for a 5xx or a 429, and :class:`LandoAPIError` for an unusable answer.
        """
        response = await self._http.request(method, path, json=json)
        return _parse(response)

    async def submit_try_patches(
        self,
        patches: list[str],
        base_commit: str,
        *,
        base_commit_vcs: str = "git",
        patch_format: str = PATCH_FORMAT_GIT,
        repo_name: str = "try",
    ) -> int:
        """Submit a base64-encoded patch series to a Try repo; return the job id.

        ``patches`` are applied in order on top of ``base_commit``, which must be
        a full 40-character hash of a *published* commit (Lando maps it to the
        try repo's own SCM when ``base_commit_vcs`` differs, so a firefox git
        sha is fine for the Mercurial ``try``).
        """
        body = await self.request(
            "POST",
            "try/patches",
            json={
                "repo_name": repo_name,
                "base_commit": base_commit,
                "base_commit_vcs": base_commit_vcs,
                "patch_format": patch_format,
                "patches": patches,
            },
        )
        return _job_id(body, "id")

    async def revert_commits(
        self,
        repo_name: str,
        commits: list[str],
        *,
        failed_task_type: str | None = None,
        failed_test_path: str | None = None,
    ) -> int:
        """Back out recently landed ``commits`` from a repo; return the job id.

        Lando runs ``git revert`` on the repo's head for each commit in the order
        given, so pass the newest first, and pushes the reverts together or not at
        all. ``failed_task_type`` and ``failed_test_path`` name the failure the
        commits caused; Lando validates them and builds the reason in each revert's
        subject from its own template.
        """
        failure = {}
        if failed_task_type:
            failure["failed_task_type"] = failed_task_type
        if failed_test_path:
            failure["failed_test_path"] = failed_test_path
        actions = [
            {"action": "revert", "commit": commit, **failure} for commit in commits
        ]
        body = await self.request(
            "POST", f"repo/{repo_name}", json={"actions": actions}
        )
        return _job_id(body, "job_id")


def _job_id(body: dict[str, Any], key: str) -> int:
    try:
        return int(body[key])
    except (ValueError, KeyError, TypeError) as exc:
        raise LandoAPIError(
            "Lando accepted the request but returned no job id"
        ) from exc


def _parse(response: httpx.Response) -> dict[str, Any]:
    """Return the JSON body, raising the :class:`LandoAPIError` that fits the status."""
    status = response.status_code
    if status == 429 or response.is_server_error:
        raise LandoUnavailableError(_error_detail(response), status=status)
    if response.is_client_error:
        raise LandoRequestError(_error_detail(response), status=status)
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise LandoAPIError(_error_detail(response), status=status)
    return body


def _error_detail(response: httpx.Response) -> str:
    """A readable message for a failed Lando response.

    Lando reports errors as RFC 7807 problem details (``title``/``detail``),
    but a proxy or a 5xx can still answer with HTML, so fall back to the status
    line rather than raising a ``JSONDecodeError`` over the real failure.
    """
    try:
        problem = response.json()
    except ValueError:
        problem = None

    if isinstance(problem, dict):
        parts = [
            str(problem[key])
            for key in ("title", "detail", "details")
            if problem.get(key)
        ]
        if parts:
            return f"Lando returned HTTP {response.status_code}: {': '.join(parts)}"

    return (
        f"Lando returned HTTP {response.status_code} ({response.reason_phrase}) "
        f"for {response.request.url}"
    )
