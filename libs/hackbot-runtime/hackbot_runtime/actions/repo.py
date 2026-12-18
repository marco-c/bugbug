"""Repo-domain recordable actions.

Agent code records a backout of landed commits via :func:`record_backout`; the
apply side reverts them on the landing repo (see ``action_handlers/repo_handler.py``).
"""

from __future__ import annotations

from hackbot_runtime.actions.recorder import ActionsRecorder

BACKOUT_ACTION_TYPE = "repo.backout"


def record_backout(
    recorder: ActionsRecorder,
    *,
    repo_name: str,
    commits: list[str],
    failed_task_type: str | None = None,
    failed_test_path: str | None = None,
    reasoning: str | None = None,
) -> dict:
    """Record a backout of ``commits`` (full git shas, newest first) from ``repo_name``.

    ``repo_name`` is the repo's name in Lando and Phabricator, e.g. ``firefox-autoland``.
    ``failed_task_type`` and ``failed_test_path`` name the failure the commits caused;
    Lando builds the backout's reason from them, never from ``reasoning``.
    """
    params = {"repo_name": repo_name, "commits": commits}
    if failed_task_type:
        params["failed_task_type"] = failed_task_type
    if failed_test_path:
        params["failed_test_path"] = failed_test_path
    return recorder.record(BACKOUT_ACTION_TYPE, params, reasoning=reasoning)
