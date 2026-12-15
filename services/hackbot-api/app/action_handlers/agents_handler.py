"""Apply-side agent chaining: starts the recorded agent on the finished run.

Goes through the public API like the webhook receivers, so the new run is
validated, deduplicated and started exactly like any other. The dedupe key is
the parent run, so a redelivered completion event cannot start it twice.

The new run always gets the parent's run id, and the bug id too when the action
recorded one. Which of the two it uses is up to the started agent's input
schema: one that continues a run declares `parent_run_id`, and one that works
from a bug, like bug-fix, declares `bug_id` and ignores the parent.
"""

from typing import Any

from hackbot_client import RunStatus

from app.action_handlers.base import ActionResult, ApplyContext
from app.config import settings


class StartRunHandler:
    async def apply(self, params: dict[str, Any], ctx: ApplyContext) -> ActionResult:
        inputs: dict[str, Any] = {"parent_run_id": ctx.run_id}
        if params.get("bug_id"):
            inputs["bug_id"] = params["bug_id"]
        run = await ctx.hackbot_client.trigger_run(
            params["agent"],
            inputs,
            dedupe_key=f"parent-{ctx.run_id}",
        )
        if run.status == RunStatus.failed:
            return ActionResult.failed(f"{run.agent} run {run.run_id} failed to start")
        return ActionResult.ok(
            {
                "run_id": str(run.run_id),
                "agent": run.agent,
                "url": f"{settings.hackbot_ui_url}/runs/{run.run_id}",
            }
        )
