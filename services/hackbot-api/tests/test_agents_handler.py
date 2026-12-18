"""Tests for starting a chained run from an `agents.start_run` action."""

import uuid

from app.action_handlers import agents_handler
from app.action_handlers.base import ApplyContext
from app.agents import AGENT_REGISTRY, model_to_env
from hackbot_client import TriggeredRun


async def _no_download(key, max_bytes=None):
    raise AssertionError("not expected")


class _FakeHackbotClient:
    def __init__(self, calls, child, failed=None):
        self.calls = calls
        self.child = child
        # Keys held by a run that failed to start, mapped to that run.
        self.failed = failed or {}

    async def trigger_run(self, agent_name, inputs, *, dedupe_key=None):
        self.calls.append((agent_name, inputs, dedupe_key))
        if dedupe_key in self.failed:
            return TriggeredRun(
                run_id=self.failed[dedupe_key],
                agent=agent_name,
                status="failed",
                is_new=False,
            )
        return TriggeredRun(
            run_id=self.child, agent=agent_name, status="pending", is_new=True
        )


async def test_the_chained_run_is_keyed_by_its_parent():
    calls = []
    child = uuid.uuid4()
    ctx = ApplyContext(
        run_id="p-1",
        agent="first-agent",
        download_artifact=_no_download,
        hackbot_client=_FakeHackbotClient(calls, child),
    )

    result = await agents_handler.StartRunHandler().apply({"agent": "next-agent"}, ctx)

    assert calls == [("next-agent", {"parent_run_id": "p-1"}, "parent-p-1")]
    assert result.status == "applied"
    assert result.result["run_id"] == str(child)
    assert result.result["url"].endswith(f"/runs/{child}")


async def test_a_recorded_bug_is_passed_to_the_chained_run():
    calls = []
    ctx = ApplyContext(
        run_id="p-1",
        agent="first-agent",
        download_artifact=_no_download,
        hackbot_client=_FakeHackbotClient(calls, uuid.uuid4()),
    )

    await agents_handler.StartRunHandler().apply(
        {"agent": "bug-fix", "bug_id": 1234567}, ctx
    )

    assert calls == [
        ("bug-fix", {"parent_run_id": "p-1", "bug_id": 1234567}, "parent-p-1")
    ]


def test_bug_fix_starts_from_the_bug_alone():
    # bug-fix declares no `parent_run_id`, so what the handler sends has to
    # validate as its inputs and reach the job as nothing but the bug.
    spec = AGENT_REGISTRY["bug-fix"]
    inputs = spec.input_schema.model_validate(
        {"parent_run_id": str(uuid.uuid4()), "bug_id": 1234567}
    )

    assert model_to_env(inputs) == {"BUG_ID": "1234567"}


async def test_a_child_that_failed_to_start_is_retried_under_a_new_key():
    calls = []
    first, second, child = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    failed = {"parent-p-1": first, f"parent-p-1:retry-{first}": second}
    ctx = ApplyContext(
        run_id="p-1",
        agent="first-agent",
        download_artifact=_no_download,
        hackbot_client=_FakeHackbotClient(calls, child, failed),
    )

    result = await agents_handler.StartRunHandler().apply({"agent": "next-agent"}, ctx)

    assert [key for _, _, key in calls] == [
        "parent-p-1",
        f"parent-p-1:retry-{first}",
        f"parent-p-1:retry-{second}",
    ]
    assert result.status == "applied"
    assert result.result["run_id"] == str(child)


async def test_a_child_that_failed_to_start_three_times_fails_the_action():
    first, second, third = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    failed = {
        "parent-p-1": first,
        f"parent-p-1:retry-{first}": second,
        f"parent-p-1:retry-{second}": third,
    }
    ctx = ApplyContext(
        run_id="p-1",
        agent="first-agent",
        download_artifact=_no_download,
        hackbot_client=_FakeHackbotClient([], uuid.uuid4(), failed),
    )

    result = await agents_handler.StartRunHandler().apply({"agent": "next-agent"}, ctx)

    assert result.status == "failed"
    assert "failed to start (attempted 3 times)" in result.error
