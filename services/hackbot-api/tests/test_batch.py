"""Tests for Cloud Batch runs: building the job, sizes, and reading its status."""

import json
from types import SimpleNamespace

import pytest
from app import batch, jobs
from app.jobs import ExecutionStatus
from google.api_core.exceptions import NotFound
from google.cloud import batch_v1


def _spec(*runnables: str) -> dict:
    return {
        "taskGroups": [
            {
                "taskSpec": {
                    "runnables": [
                        {"displayName": name, "container": {}} for name in runnables
                    ],
                    "maxRunDuration": "7200s",
                }
            }
        ]
    }


def test_a_job_without_a_broker_needs_only_the_agent_image() -> None:
    job = batch.build_job(_spec("agent"), {"agent": "a@sha256:1"}, {"X": "1"}, {})
    [agent] = job["taskGroups"][0]["taskSpec"]["runnables"]
    assert agent["container"]["imageUri"] == "a@sha256:1"
    assert agent["environment"]["variables"] == {"X": "1"}


def test_a_runnable_without_a_deployed_image_is_refused() -> None:
    with pytest.raises(ValueError, match="'broker'"):
        batch.build_job(_spec("broker", "agent"), {"agent": "a@sha256:1"}, {}, {})


def test_a_script_runnable_needs_no_image() -> None:
    # It runs on the VM, before the containers: what opens /dev/kvm to them.
    spec = _spec("agent")
    script = {"displayName": "kvm", "script": {"text": "chmod 0666 /dev/kvm"}}
    spec["taskGroups"][0]["taskSpec"]["runnables"].insert(0, script)
    job = batch.build_job(spec, {"agent": "a@sha256:1"}, {"X": "1"}, {})
    first, agent = job["taskGroups"][0]["taskSpec"]["runnables"]
    assert first == script
    assert agent["container"]["imageUri"] == "a@sha256:1"


def test_the_run_time_comes_from_the_spec() -> None:
    assert batch.run_seconds(_spec("agent")) == 7200


def test_a_variable_at_the_limit_passes_and_one_over_is_refused() -> None:
    name = "BIG"
    at_limit = "x" * (batch.MAX_ENV_BYTES - len(name) - 1)
    batch.check_env({name: at_limit})
    with pytest.raises(batch.EnvTooLargeError) as caught:
        batch.check_env({name: at_limit + "x", "SMALL": "1"})
    assert caught.value.names == ["BIG"]


def test_build_job_checks_sizes_too() -> None:
    with pytest.raises(batch.EnvTooLargeError):
        batch.build_job(
            _spec("agent"),
            {"agent": "a"},
            {"BIG": "x" * batch.MAX_ENV_BYTES},
            {},
        )


def test_the_job_id_fits_batch_names() -> None:
    job_id = batch.job_id("01936f0e-1d2c-7a3b-8c4d-5e6f7a8b9c0d")
    assert len(job_id) <= 63
    assert job_id == job_id.lower()


def test_batch_jobs_and_cloud_run_executions_are_told_apart() -> None:
    assert batch.is_batch_job("projects/p/locations/l/jobs/run-abc")
    assert not batch.is_batch_job("projects/p/locations/l/jobs/j/executions/e")


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (batch_v1.JobStatus.State.QUEUED, ExecutionStatus.pending),
        (batch_v1.JobStatus.State.SCHEDULED, ExecutionStatus.pending),
        (batch_v1.JobStatus.State.RUNNING, ExecutionStatus.running),
        (batch_v1.JobStatus.State.SUCCEEDED, ExecutionStatus.succeeded),
        (batch_v1.JobStatus.State.FAILED, ExecutionStatus.failed),
        # Still stopping, and maybe uploading: not over yet.
        (batch_v1.JobStatus.State.CANCELLATION_IN_PROGRESS, ExecutionStatus.running),
        (batch_v1.JobStatus.State.CANCELLED, ExecutionStatus.cancelled),
        (batch_v1.JobStatus.State.DELETION_IN_PROGRESS, ExecutionStatus.gone),
    ],
)
async def test_job_states_map_to_execution_statuses(monkeypatch, state, expected):
    client = SimpleNamespace(
        get_job=lambda name: SimpleNamespace(status=SimpleNamespace(state=state))
    )
    monkeypatch.setattr(batch, "_client", lambda: client)

    # Through jobs, as finalize_run asks: a Batch job's name goes to Batch.
    assert await jobs.get_execution_status("projects/p/locations/l/jobs/run-a") == (
        expected
    )


async def test_a_deleted_job_is_gone(monkeypatch):
    def get_job(name):
        raise NotFound("gone")

    monkeypatch.setattr(batch, "_client", lambda: SimpleNamespace(get_job=get_job))
    assert await batch.get_status("projects/p/locations/l/jobs/run-a") == (
        ExecutionStatus.gone
    )


def test_a_built_job_is_a_valid_batch_job() -> None:
    # What the API sends must parse as a Batch Job, camelCase keys and all.
    spec = {
        "taskGroups": [
            {
                "taskCount": 1,
                "taskSpec": {
                    "runnables": [
                        {
                            "displayName": "broker",
                            "background": True,
                            "container": {"options": "--network=host"},
                        },
                        {
                            "displayName": "agent",
                            "container": {"options": "--network=host"},
                        },
                    ],
                    "computeResource": {"cpuMilli": 8000, "memoryMib": 28000},
                    "maxRunDuration": "7200s",
                    "maxRetryCount": 0,
                },
            }
        ],
        "allocationPolicy": {
            "instances": [{"instanceTemplate": "hackbot-agent-bug-fix--android"}],
            "serviceAccount": {"email": "batch@p.iam.gserviceaccount.com"},
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "notifications": [
            {
                "pubsubTopic": "projects/p/topics/t",
                "message": {"type": "JOB_STATE_CHANGED"},
            }
        ],
    }
    job = batch.build_job(
        spec, {"agent": "a", "broker": "b"}, {"RUN_ID": "r"}, {"run_id": "r"}
    )
    parsed = batch_v1.Job.from_json(json.dumps(job))
    agent = parsed.task_groups[0].task_spec.runnables[1]
    assert agent.container.image_uri == "a"
    assert agent.environment.variables["RUN_ID"] == "r"
    assert parsed.task_groups[0].task_spec.runnables[0].background
    assert parsed.labels["run_id"] == "r"
