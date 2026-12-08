"""Repo-domain recordable actions.

Agent code records a backout of a landed commit via :func:`record_backout`; the
apply side reverts it on the landing repo (see ``action_handlers/repo_handler.py``).
"""

from __future__ import annotations

from hackbot_runtime.actions.recorder import ActionsRecorder

BACKOUT_ACTION_TYPE = "repo.backout"


def record_backout(
    recorder: ActionsRecorder,
    *,
    repo_name: str,
    commit: str,
    reasoning: str | None = None,
) -> dict:
    """Record a backout of ``commit`` (a full git sha) from ``repo_name``.

    ``repo_name`` is the repo's name in Lando and Phabricator, e.g. ``firefox-autoland``.
    """
    return recorder.record(
        BACKOUT_ACTION_TYPE,
        {"repo_name": repo_name, "commit": commit},
        reasoning=reasoning,
    )
