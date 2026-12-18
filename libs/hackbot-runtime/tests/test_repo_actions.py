"""Tests for recording a backout."""

from hackbot_runtime.actions import repo
from hackbot_runtime.actions.recorder import ActionsRecorder


def test_record_backout_records_the_commits():
    rec = ActionsRecorder()

    action = repo.record_backout(
        rec,
        repo_name="firefox-autoland",
        commits=["b" * 40, "a" * 40],
        reasoning="regression",
    )

    action.pop("action_id")
    assert rec.actions == [action]
    assert action == {
        "type": "repo.backout",
        "params": {"repo_name": "firefox-autoland", "commits": ["b" * 40, "a" * 40]},
        "reasoning": "regression",
    }


def test_record_backout_records_the_failure():
    action = repo.record_backout(
        ActionsRecorder(),
        repo_name="firefox-autoland",
        commits=["c" * 40],
        failed_task_type="xpcshell",
        failed_test_path="dom/test/test_a.js",
    )

    assert action["params"] == {
        "repo_name": "firefox-autoland",
        "commits": ["c" * 40],
        "failed_task_type": "xpcshell",
        "failed_test_path": "dom/test/test_a.js",
    }
