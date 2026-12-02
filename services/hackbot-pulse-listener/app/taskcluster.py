import functools
import json
import logging
import re

import httpx
import jsone
import taskcluster

from app import lando
from app.config import settings

logger = logging.getLogger(__name__)

_queue: taskcluster.Queue | None = None


def _get_queue() -> taskcluster.Queue:
    global _queue
    if _queue is None:
        _queue = taskcluster.Queue({"rootUrl": settings.taskcluster_root_url})
    return _queue


def get_task(task_id: str) -> dict:
    """Fetch a full task definition. Definitions are public, so no credentials."""
    return _get_queue().task(task_id)


@functools.lru_cache(maxsize=4096)
def test_manifests(task_id: str) -> frozenset[str]:
    """The manifests the taskgraph assigned to a task, from MOZHARNESS_TEST_PATHS.

    Only set on a task tagged ``tests_grouped``; the others are chunked at runtime.
    A definition never changes, so it is cached.
    """
    env = get_task(task_id).get("payload", {}).get("env", {})
    paths = json.loads(env.get("MOZHARNESS_TEST_PATHS") or "{}")
    return frozenset(m for manifests in paths.values() for m in manifests)


def failing_manifests(task_id: str, tests: set[str]) -> set[str]:
    """The manifests ``tests`` failed in, read from the task's errorsummary."""
    queue = _get_queue()
    groups = set()
    for artifact in queue.listLatestArtifacts(task_id)["artifacts"]:
        if not artifact["name"].endswith("_errorsummary.log"):
            continue
        url = queue.buildUrl("getLatestArtifact", task_id, artifact["name"])
        resp = httpx.get(url, follow_redirects=True, timeout=30)
        resp.raise_for_status()
        for line in resp.text.splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if (
                entry.get("action") == "test_result"
                and entry.get("test") in tests
                and entry.get("group")
            ):
                groups.add(entry["group"])
    return groups


@functools.lru_cache(maxsize=4096)
def is_backstop(project: str, revision: str) -> bool:
    """Whether the push was a backstop, which runs every task.

    Read from the ``backstop`` parameter of the push's decision task. A push whose
    decision task cannot be found is reported as no backstop.
    """
    root = settings.taskcluster_root_url.rstrip("/")
    resp = httpx.get(
        f"{root}/api/index/v1/task/gecko.v2.{project}.revision.{revision}"
        ".taskgraph.decision",
        timeout=30,
    )
    if resp.status_code == 404:
        return False
    resp.raise_for_status()
    url = _get_queue().buildUrl(
        "getLatestArtifact", resp.json()["taskId"], "public/parameters.yml"
    )
    params = httpx.get(url, follow_redirects=True, timeout=30)
    params.raise_for_status()
    return re.search(r"^backstop: true$", params.text, re.MULTILINE) is not None


def get_hg_revision(task: dict) -> str | None:
    """Return the Mercurial revision of a task's push, or None.

    The revision is not in the pulse message, hence the task definition fetch.
    Some tasks of an hg push check out the GitHub mirror, so their GECKO_HEAD_REV
    is a git SHA and is mapped back to hg. The build-repair agent needs a git SHA,
    so callers must convert the result (see app.lando.hg_to_git).
    """
    env = task.get("payload", {}).get("env", {})
    rev = env.get("GECKO_HEAD_REV")
    if rev and env.get("GECKO_HEAD_REPOSITORY", "").startswith("https://github.com/"):
        return lando.git_to_hg(rev)
    return rev


def is_action_scheduled(task: dict) -> bool:
    """True if an action task -- a backfill or retrigger -- created this task.

    Taskgraph sets ``extra.parent`` to the task that scheduled this one: the
    push's decision task, which is also the task group id, for everything the
    push itself scheduled, and the action-callback task for anything added
    afterwards. A backfill therefore points at an action task while its group
    still points at the original push's decision task. A missing ``extra.parent``
    fails open (reported as not action-scheduled) so an unexpected task shape
    never drops a real failure.
    """
    parent = (task.get("extra") or {}).get("parent")
    if not parent:
        return False
    return parent != task.get("taskGroupId")


def backfill(task_group_id: str, task_id: str) -> str | None:
    """Trigger the push's backfill action on a task; returns the action task id.

    The action is read from the decision task's ``public/actions.json``, as Treeherder
    does, so the hook and its payload always match what the push's taskgraph expects.
    It is a standard backfill: the task runs on each of the ``backfill_depth`` pushes
    before this one, including those that already ran it. Returns None in dry-run
    mode or without credentials.
    """
    url = _get_queue().buildUrl(
        "getLatestArtifact", task_group_id, "public/actions.json"
    )
    resp = httpx.get(url, follow_redirects=True, timeout=30)
    resp.raise_for_status()
    action = next(a for a in resp.json()["actions"] if a["name"] == "backfill")
    payload = jsone.render(
        action["hookPayload"],
        {
            "taskGroupId": task_group_id,
            "taskId": task_id,
            "input": {"depth": settings.backfill_depth},
        },
    )

    if settings.dry_run or not (
        settings.taskcluster_client_id and settings.taskcluster_access_token
    ):
        logger.info(
            "[%s] would trigger %s/%s for task %s",
            "dry-run" if settings.dry_run else "no Taskcluster credentials",
            action["hookGroupId"],
            action["hookId"],
            task_id,
        )
        return None

    hooks = taskcluster.Hooks(
        {
            "rootUrl": settings.taskcluster_root_url,
            "credentials": {
                "clientId": settings.taskcluster_client_id,
                "accessToken": settings.taskcluster_access_token,
            },
        }
    )
    result = hooks.triggerHook(action["hookGroupId"], action["hookId"], payload)
    return result["status"]["taskId"]
