import base64
import json
import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from hackbot_client import HackbotClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import notifications
from app.actions_applier import on_run_completed
from app.auth import require_push_auth
from app.database.connection import get_db
from app.database.models import Run
from app.hackbot_client import get_hackbot_client
from app.routers.runs import finalize_run

log = logging.getLogger(__name__)

router = APIRouter(
    prefix="/internal/events",
    dependencies=[Depends(require_push_auth)],
)


def _decode_pubsub_push_body(body: dict) -> dict:
    """Decode a Pub/Sub push envelope's `message.data` as JSON."""
    message = body.get("message") or {}
    data = message.get("data")
    if not data:
        return {}
    return json.loads(base64.b64decode(data))


def _execution_name_from_completion_log(entry: dict) -> str | None:
    """Cloud Run Jobs adapter: pull the Execution name from a completion LogEntry.

    A logging sink routes the control-plane `system_event` audit log that fires
    when an execution's `Completed` condition changes (success or failure);
    Pub/Sub delivers that LogEntry as the message body. The execution resource
    name can appear in a few places depending on the log format, so check the
    likely ones. Correlation to `Run.execution_name` (set from the run_v2
    execution name) tolerates prefix differences via a suffix match in the
    route, so returning any of these forms is fine.

    Only this half is Cloud-Run-specific: a future platform adds a sibling
    parser feeding the same platform-neutral finalize path below.
    """
    proto_payload = entry.get("protoPayload") or {}
    response = proto_payload.get("response") or {}
    metadata = response.get("metadata") or {}
    labels = entry.get("labels") or {}
    return (
        proto_payload.get("resourceName")
        or metadata.get("name")
        or labels.get("run.googleapis.com/execution_name")
    )


async def _find_run_for_execution(db: AsyncSession, execution_name: str) -> Run | None:
    """Find the Run for a completion event's execution name.

    Prefers an exact match on the stored execution_name; falls back to matching
    the execution short-name (last path segment) as a suffix, so a v1
    (`namespaces/...`) vs v2 (`projects/.../executions/E`) prefix mismatch
    between the log entry and what run_v2 stored doesn't break correlation.
    """
    result = await db.execute(select(Run).where(Run.execution_name == execution_name))
    run = result.scalar_one_or_none()
    if run is not None:
        return run

    short = execution_name.rsplit("/", 1)[-1]
    if short and short != execution_name:
        result = await db.execute(
            select(Run).where(Run.execution_name.like(f"%/{short}"))
        )
        run = result.scalar_one_or_none()
    return run


@router.post("/agent-run-finished", status_code=204)
async def agent_run_finished(
    request: Request, db: Annotated[AsyncSession, Depends(get_db)]
) -> None:
    """Ingress for 'an agent run's underlying execution reached a terminal state'.

    Named by the domain outcome, not the platform mechanism: it's fed by a
    Cloud Logging sink on Cloud Run Jobs `system_event` completion logs (which
    fire for success and failure alike, incl. OOM/crash). The name and the
    finalize path stay valid if agents move to / add another execution platform
    — only the payload parsing (see `_execution_name_from_completion_log`) is
    platform-specific. `finalize_run` re-queries the authoritative status, so
    this route just needs to identify which run finished.
    """
    body = await request.json()
    event = _decode_pubsub_push_body(body)
    execution_name = _execution_name_from_completion_log(event)
    if not execution_name:
        log.warning("agent-run-finished event missing execution name: %s", event)
        return

    await _finalize_execution(db, execution_name)


def _job_name_from_batch_notification(body: dict) -> str | None:
    """Cloud Batch adapter: the job's name, from a state-change notification.

    Batch sends it in the message's attributes (``JobName``, ``NewJobState``,
    ...), the data being a sentence for humans. The name uses the project
    number where the run stored the project id, which the suffix match on the
    job id in ``_find_run_for_execution`` absorbs.
    """
    match body:
        case {"message": {"attributes": {"JobName": str(job_name)}}}:
            return job_name
        case _:
            return None


@router.post("/batch-job-state-changed", status_code=204)
async def batch_job_state_changed(
    request: Request, db: Annotated[AsyncSession, Depends(get_db)]
) -> None:
    """Ingress for a Cloud Batch run's job changing state.

    Fed by the ``JOB_STATE_CHANGED`` notifications of every runner's job, for
    every state (queued, running, ...): ``finalize_run`` re-queries the job and
    only finalizes a terminal one, moving a started one to running.
    """
    job_name = _job_name_from_batch_notification(await request.json())
    if not job_name:
        log.warning("batch-job-state-changed notification missing JobName")
        return

    await _finalize_execution(db, job_name)


async def _finalize_execution(db: AsyncSession, execution_name: str) -> None:
    run = await _find_run_for_execution(db, execution_name)
    if run is None:
        log.warning("No run found for execution %s", execution_name)
        return

    notification_candidate = not run.finalized_at and run.requested_by
    await finalize_run(db, run)
    if notification_candidate and run.finalized_at is not None:
        await notifications.notify_requester(run)


@router.post("/apply-run-actions", status_code=204)
async def apply_run_actions(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    hackbot_client: Annotated[HackbotClient, Depends(get_hackbot_client)],
) -> None:
    """Consumer of `run.completed`: record the run's actions, auto-apply if opted in.

    Named for what it does, not the event it consumes. The subscription feeding
    this route is filtered to succeeded runs (see deploy-events.sh).
    """
    body = await request.json()
    event = _decode_pubsub_push_body(body)
    run_id = event.get("run_id")
    if not run_id:
        log.warning("apply-run-actions event missing run_id: %s", event)
        return

    run = await db.get(Run, uuid.UUID(run_id))
    if run is None:
        log.warning("No run found for run_id %s", run_id)
        return

    await on_run_completed(db, run, hackbot_client)
