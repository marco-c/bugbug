"""Read the deployment registry: what is deployed, and how.

One bucket per environment (``settings.registry_bucket``):

- ``deployments/agents/<agent>.json``, written by the deploy pipeline: the
  images the agent runs now, and its ``shape`` (its runners, with each
  runner's runtime, as its ``hackbot.toml`` declares them). Terraform builds
  the agent's infrastructure from the same record.
- ``batch/<instance>.json``, written by Terraform for each ``cloud_batch``
  runner: the static part of its job (VM, service account, runnables with
  their shared environment and secrets, notifications). The API adds the
  images and the run's own environment.
- ``applied.json``, written by Terraform while it still reads agents.json:
  only read for a record written before records carried a shape.

Only runs on a non-default runner read it: the default one is always the
agent's own Cloud Run Job.
"""

import asyncio
import json
from typing import Any

from google.api_core.exceptions import NotFound

from app.config import settings
from app.gcs import _client


def instance_name(agent: str, runner: str) -> str:
    """What a runner's resources are named after, as Terraform names them."""
    return agent if runner == "default" else f"{agent}--{runner}"


def _read_json_sync(name: str) -> Any | None:
    blob = _client().bucket(settings.registry_bucket).blob(name)
    try:
        return json.loads(blob.download_as_bytes())
    except NotFound:
        return None


async def _read_json(name: str) -> Any | None:
    return await asyncio.to_thread(_read_json_sync, name)


async def _record(agent: str) -> dict[str, Any] | None:
    """The agent's deployment record, or None if it was never deployed here."""
    return await _read_json(f"deployments/agents/{agent}.json")


async def _runners(agent: str) -> list[dict[str, Any]] | None:
    """The agent's runners, or None if it isn't deployed here."""
    record = await _record(agent)
    if record is None:
        return None
    if "shape" in record:
        return record["shape"]["runner"]
    # A record from before records carried a shape: what Terraform applied.
    applied = await _read_json("applied.json")
    entry = (applied or {}).get("agents", {}).get(agent)
    return entry["runner"] if entry else None


async def deployed_runner(agent: str, runner: str) -> dict[str, Any] | None:
    """The runner as deployed (name, runtime, ...), or None if there's no such runner."""
    runners = await _runners(agent)
    if not runners:
        return None
    return next((r for r in runners if r["name"] == runner), None)


async def deployed_images(agent: str) -> dict[str, str] | None:
    """The images a Batch run of the agent takes, by container, or None if never deployed.

    Those of its deployment record, the same ones Terraform puts on the
    agent's Cloud Run Jobs.
    """
    record = await _record(agent)
    return record["images"] if record is not None else None


async def batch_job_spec(agent: str, runner: str) -> dict[str, Any] | None:
    """The static part of a Cloud Batch runner's job, as Terraform wrote it."""
    return await _read_json(f"batch/{instance_name(agent, runner)}.json")
