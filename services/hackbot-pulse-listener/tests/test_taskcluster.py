from unittest.mock import MagicMock

import pytest
from app import taskcluster

DECISION = "JAfynVmyQUSOJ1xXIdCuFg"


def _task(parent=DECISION, group=DECISION):
    extra = {"parent": parent} if parent is not None else {}
    return {"taskGroupId": group, "extra": extra}


def test_decision_scheduled_task_is_not_action_scheduled():
    # Everything the push itself schedules is parented to the decision task,
    # which is also the task group.
    assert taskcluster.is_action_scheduled(_task()) is False


def test_backfilled_task_is_action_scheduled():
    # Real shape from bug 6395: the failing build points at the backfill
    # action-callback task while its group is still the original decision task.
    task = _task(parent="Fg-IZvVBTwGr22Fx81om4A")
    assert taskcluster.is_action_scheduled(task) is True


def test_missing_parent_is_not_action_scheduled():
    assert taskcluster.is_action_scheduled(_task(parent=None)) is False
    assert taskcluster.is_action_scheduled({"taskGroupId": DECISION}) is False
    assert taskcluster.is_action_scheduled({}) is False


def test_get_hg_revision_reads_gecko_head_rev():
    task = {"payload": {"env": {"GECKO_HEAD_REV": "abc123"}}}
    assert taskcluster.get_hg_revision(task) == "abc123"
    assert taskcluster.get_hg_revision({"payload": {"env": {}}}) is None
    assert taskcluster.get_hg_revision({}) is None


def test_get_hg_revision_maps_github_checkout_to_hg(monkeypatch):
    monkeypatch.setattr(taskcluster.lando, "git_to_hg", {"cf70795": "39b0141"}.get)
    task = {
        "payload": {
            "env": {
                "GECKO_HEAD_REV": "cf70795",
                "GECKO_HEAD_REPOSITORY": "https://github.com/mozilla-firefox/firefox",
            }
        }
    }
    assert taskcluster.get_hg_revision(task) == "39b0141"


_ACTIONS = {
    "actions": [
        {"name": "retrigger", "kind": "hook"},
        {
            "name": "backfill",
            "kind": "hook",
            "hookGroupId": "project-gecko",
            "hookId": "in-tree-action-3-backfill/abc",
            "hookPayload": {
                "decision": {"action": {"name": "backfill"}},
                "user": {
                    "input": {"$eval": "input"},
                    "taskId": {"$eval": "taskId"},
                    "taskGroupId": {"$eval": "taskGroupId"},
                },
            },
        },
    ]
}


class _Response:
    def raise_for_status(self):
        pass

    def json(self):
        return _ACTIONS


def _backfill_env(monkeypatch, client_id="client", dry_run=False):
    urls = []

    def fake_get(url, **kwargs):
        urls.append(url)
        return _Response()

    hooks = MagicMock()
    hooks.return_value.triggerHook.return_value = {"status": {"taskId": "ACTION"}}
    monkeypatch.setattr(taskcluster.httpx, "get", fake_get)
    monkeypatch.setattr(taskcluster.taskcluster, "Hooks", hooks)
    monkeypatch.setattr(taskcluster.settings, "taskcluster_client_id", client_id)
    monkeypatch.setattr(taskcluster.settings, "taskcluster_access_token", "token")
    monkeypatch.setattr(taskcluster.settings, "dry_run", dry_run)
    monkeypatch.setattr(taskcluster.settings, "backfill_depth", 19)
    return urls, hooks


def test_backfill_triggers_the_push_action_hook(monkeypatch):
    urls, hooks = _backfill_env(monkeypatch)

    assert taskcluster.backfill(DECISION, "TASK") == "ACTION"

    assert urls[0].endswith(f"/task/{DECISION}/artifacts/public%2Factions.json")
    hooks.return_value.triggerHook.assert_called_once_with(
        "project-gecko",
        "in-tree-action-3-backfill/abc",
        {
            "decision": {"action": {"name": "backfill"}},
            "user": {
                "input": {"depth": 19},
                "taskId": "TASK",
                "taskGroupId": DECISION,
            },
        },
    )


def test_backfill_is_only_logged_without_credentials(monkeypatch):
    _, hooks = _backfill_env(monkeypatch, client_id="")
    assert taskcluster.backfill(DECISION, "TASK") is None
    hooks.assert_not_called()


def test_backfill_is_only_logged_in_dry_run(monkeypatch):
    _, hooks = _backfill_env(monkeypatch, dry_run=True)
    assert taskcluster.backfill(DECISION, "TASK") is None
    hooks.assert_not_called()


def test_test_manifests_are_read_from_the_definition(monkeypatch):
    taskcluster.test_manifests.cache_clear()
    env = {"MOZHARNESS_TEST_PATHS": '{"mochitest-plain": ["a.toml", "b.toml"]}'}
    monkeypatch.setattr(
        taskcluster, "get_task", lambda task_id: {"payload": {"env": env}}
    )
    assert taskcluster.test_manifests("T") == {"a.toml", "b.toml"}


def test_a_task_without_test_paths_has_no_manifests(monkeypatch):
    taskcluster.test_manifests.cache_clear()
    monkeypatch.setattr(taskcluster, "get_task", lambda task_id: {"payload": {}})
    assert taskcluster.test_manifests("T") == frozenset()


class _Text:
    text = "\n".join(
        [
            '{"action": "test_groups", "groups": ["a.toml", "b.toml"]}',
            '{"action": "test_result", "group": "a.toml", "test": "a/test_1.js"}',
            '{"action": "test_result", "group": "b.toml", "test": "b/test_2.js"}',
            "not json",
        ]
    )

    def raise_for_status(self):
        pass


def test_failing_manifests_come_from_the_errorsummary(monkeypatch):
    queue = MagicMock()
    queue.listLatestArtifacts.return_value = {
        "artifacts": [
            {"name": "public/logs/live_backing.log"},
            {"name": "public/test_info/mochitest_errorsummary.log"},
        ]
    }
    queue.buildUrl.side_effect = lambda method, task_id, name: name
    urls = []

    def fake_get(url, **kwargs):
        urls.append(url)
        return _Text()

    monkeypatch.setattr(taskcluster, "_get_queue", lambda: queue)
    monkeypatch.setattr(taskcluster.httpx, "get", fake_get)

    assert taskcluster.failing_manifests("T", {"a/test_1.js"}) == {"a.toml"}
    assert urls == ["public/test_info/mochitest_errorsummary.log"]


class _Resp:
    def __init__(self, status=200, json=None, text=""):
        self.status_code, self._json, self.text = status, json, text

    def raise_for_status(self):
        assert self.status_code < 400

    def json(self):
        return self._json


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False)])
def test_backstop_is_read_from_the_decision_parameters(monkeypatch, value, expected):
    taskcluster.is_backstop.cache_clear()
    urls = []

    def fake_get(url, **kwargs):
        urls.append(url)
        if "/index/" in url:
            return _Resp(json={"taskId": "DEC"})
        return _Resp(text=f"base_rev: abc\nbackstop: {value}\npushlog_id: '1'\n")

    monkeypatch.setattr(taskcluster.httpx, "get", fake_get)
    assert taskcluster.is_backstop("autoland", "rev") is expected
    assert urls[0].endswith(
        "/api/index/v1/task/gecko.v2.autoland.revision.rev.taskgraph.decision"
    )
    assert "DEC" in urls[1] and "parameters.yml" in urls[1]


def test_a_push_without_a_decision_task_is_no_backstop(monkeypatch):
    taskcluster.is_backstop.cache_clear()
    monkeypatch.setattr(taskcluster.httpx, "get", lambda url, **kw: _Resp(status=404))
    assert taskcluster.is_backstop("autoland", "rev") is False
