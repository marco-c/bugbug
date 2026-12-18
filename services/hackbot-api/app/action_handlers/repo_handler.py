"""Apply-side repo action: back out landed commits."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from lando_client import LandoClient, LandoUnavailableError

from app.action_handlers.base import ActionResult, ApplyContext

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _client() -> LandoClient:
    return LandoClient()


class BackoutHandler:
    """Applies ``repo.backout``: Lando reverts the commits on the repo's head."""

    async def apply(self, params: dict[str, Any], ctx: ApplyContext) -> ActionResult:
        repo_name = params["repo_name"]
        commits = params["commits"]
        try:
            client = _client()
            job_id = await client.revert_commits(
                repo_name,
                commits,
                failed_task_type=params.get("failed_task_type"),
                failed_test_path=params.get("failed_test_path"),
            )
        except LandoUnavailableError as exc:
            log.warning("Lando unavailable backing out %s: %s", commits, exc)
            return ActionResult.failed(f"Lando is unavailable, retry later: {exc}")
        except Exception as exc:
            log.exception("Failed to back out %s from %s", commits, repo_name)
            return ActionResult.failed(str(exc))

        return ActionResult.ok(
            {"job_id": job_id, "url": client.automation_job_url(job_id)}
        )
