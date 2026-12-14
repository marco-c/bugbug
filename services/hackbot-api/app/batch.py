"""Runs on a ``cloud_batch`` runner: one Cloud Batch job per run.

Terraform writes the static part of each runner's job to the registry (see
``app.registry.batch_job_spec``): the VM (its instance template and service
account), the ``broker`` and ``agent`` runnables with their shared environment
and secrets, the run time and the state-change notifications. The API adds
what changes per run: the images deployed now, the run's environment on the
``agent`` runnable, and labels. A run's ``execution_name`` is its job's name.

Batch passes each variable to ``docker run`` as one argument, and Linux
refuses an argument over 128 KiB, which a job doesn't report as an error
(it can stay queued for good). So a run is refused before its job is built if
any variable is bigger than ``MAX_ENV_BYTES``; large inputs go through GCS.
"""

import asyncio
import copy
import json
import re
from functools import lru_cache
from typing import Any

from google.api_core.exceptions import NotFound
from google.cloud import batch_v1

from app.config import settings
from app.jobs import ExecutionStatus

# Well under Linux's 128 KiB per argument, counting the NAME= in front.
MAX_ENV_BYTES = 100 * 1024

_DURATION = re.compile(r"^(\d+)s$")

_STATUS = {
    batch_v1.JobStatus.State.STATE_UNSPECIFIED: ExecutionStatus.pending,
    batch_v1.JobStatus.State.QUEUED: ExecutionStatus.pending,
    batch_v1.JobStatus.State.SCHEDULED: ExecutionStatus.pending,
    batch_v1.JobStatus.State.RUNNING: ExecutionStatus.running,
    batch_v1.JobStatus.State.SUCCEEDED: ExecutionStatus.succeeded,
    batch_v1.JobStatus.State.FAILED: ExecutionStatus.failed,
    # The agent may still be stopping and uploading; CANCELLED ends the run.
    batch_v1.JobStatus.State.CANCELLATION_IN_PROGRESS: ExecutionStatus.running,
    batch_v1.JobStatus.State.CANCELLED: ExecutionStatus.cancelled,
    batch_v1.JobStatus.State.DELETION_IN_PROGRESS: ExecutionStatus.gone,
}


class EnvTooLargeError(ValueError):
    def __init__(self, names: list[str]) -> None:
        super().__init__(
            f"too large for a Cloud Batch run (over {MAX_ENV_BYTES} bytes each): "
            + ", ".join(names)
        )
        self.names = names


def check_env(env: dict[str, str]) -> None:
    """Refuse variables Batch couldn't pass to the container."""
    too_large = sorted(
        name
        for name, value in env.items()
        if len(f"{name}={value}".encode()) > MAX_ENV_BYTES
    )
    if too_large:
        raise EnvTooLargeError(too_large)


def job_id(run_id: str) -> str:
    """The Batch job id of a run: unique, and within Batch's 63 characters."""
    return f"run-{run_id}"


def run_seconds(spec: dict[str, Any]) -> int:
    """How long the job's task may run, from the spec's ``maxRunDuration``."""
    duration = spec["taskGroups"][0]["taskSpec"]["maxRunDuration"]
    match = _DURATION.match(duration)
    if match is None:
        raise ValueError(f"unexpected maxRunDuration {duration!r}")
    return int(match.group(1))


def build_job(
    spec: dict[str, Any],
    images: dict[str, str],
    env: dict[str, str],
    labels: dict[str, str],
) -> dict[str, Any]:
    """Fill a runner's job spec in for one run.

    Each container runnable is named after its container (``agent``,
    ``broker``) and gets that container's image; the ``agent`` one gets ``env``
    on top of the shared environment, which never reaches the broker. A script
    runnable runs on the VM itself (to open /dev/kvm, say) and is left as is.
    """
    check_env(env)
    job = copy.deepcopy(spec)
    for runnable in job["taskGroups"][0]["taskSpec"]["runnables"]:
        if "container" not in runnable:
            continue
        name = runnable.get("displayName")
        if name not in images:
            raise ValueError(f"no image deployed for the {name!r} runnable")
        runnable["container"]["imageUri"] = images[name]
        if name == "agent":
            environment = runnable.setdefault("environment", {})
            environment["variables"] = {**environment.get("variables", {}), **env}
    job["labels"] = {**job.get("labels", {}), **labels}
    return job


@lru_cache(maxsize=1)
def _client() -> batch_v1.BatchServiceClient:
    return batch_v1.BatchServiceClient()


def _submit_sync(job_id: str, job: dict[str, Any]) -> str:
    if not settings.gcp_project or not settings.gcp_region:
        raise RuntimeError("gcp_project and gcp_region must be configured")
    created = _client().create_job(
        parent=f"projects/{settings.gcp_project}/locations/{settings.gcp_region}",
        job=batch_v1.Job.from_json(json.dumps(job)),
        job_id=job_id,
    )
    return created.name


async def submit(job_id: str, job: dict[str, Any]) -> str:
    """Create the job; return its name, the run's ``execution_name``."""
    return await asyncio.to_thread(_submit_sync, job_id, job)


def is_batch_job(execution_name: str) -> bool:
    """Whether a run's execution is a Batch job rather than a Cloud Run execution.

    Both are ``projects/P/locations/L/jobs/J``, but a Cloud Run execution goes
    on with ``/executions/E``.
    """
    return "/jobs/" in execution_name and "/executions/" not in execution_name


def _status_sync(job_name: str) -> ExecutionStatus:
    try:
        job = _client().get_job(name=job_name)
    except NotFound:
        return ExecutionStatus.gone
    return _STATUS.get(job.status.state, ExecutionStatus.unknown)


async def get_status(job_name: str) -> ExecutionStatus:
    return await asyncio.to_thread(_status_sync, job_name)
