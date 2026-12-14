"""Slack messages for the runs that need a person: held, failed, and disagreeing.

A confident run lands on the bug and says nothing here; the bug is the record. A
held run's writes wait in the hackbot UI, and a failed run writes nothing, so in
both cases this channel is the only signal. A run that disagrees with a person's
rating only comments, and nobody watches for that comment. hackbot-api applies
``slack.post_message`` even for a held run (``always_apply_actions``).

A run that crashes outright, or times out, never reaches this code, and
hackbot-api applies nothing from a failed run, so those go unreported here.
"""

from hackbot_runtime.actions.recorder import ActionsRecorder
from hackbot_runtime.actions.slack import HACKBOT_UI_URL, record_message

CHANNEL = "#perf-triage"
BUG_URL = "https://bugzilla.mozilla.org/show_bug.cgi?id={bug_id}"
RUN_URL = HACKBOT_UI_URL.rstrip("/") + "/runs/{run_id}"

_BUGZILLA = ("bugzilla.add_comment", "bugzilla.update_bug")


def _headline(bug_id: int, summary: str | None) -> str:
    line = f"*<{BUG_URL.format(bug_id=bug_id)}|Bug {bug_id}>*"
    return f"{line} {summary.strip()}" if summary and summary.strip() else line


def held_message(
    bug_id: int,
    summary: str | None,
    *,
    run_id: str,
    impact: str,
    flipping: list[str],
    existing: str | None = None,
) -> str:
    why = f" Unsettled inputs: {', '.join(flipping)}." if flipping else ""
    rated = f"Rated {impact}"
    if existing:
        rated += f" (existing rating {existing})"
    return "\n".join(
        [
            _headline(bug_id, summary),
            f":hourglass: *Held for review.* {rated}, not posted.{why}",
            f"<{RUN_URL.format(run_id=run_id)}|Review and apply in hackbot>",
        ]
    )


def disagreement_message(
    bug_id: int, summary: str | None, *, run_id: str, impact: str, existing: str
) -> str:
    return "\n".join(
        [
            _headline(bug_id, summary),
            f":speech_balloon: *Disagrees with the existing rating:* {existing}, "
            f"this triage {impact}. Commented; the rating is unchanged.",
            f"<{RUN_URL.format(run_id=run_id)}|Run details>",
        ]
    )


def record_disagreement(
    recorder: ActionsRecorder,
    bug_id: int,
    summary: str | None,
    *,
    run_id: str,
    impact: str,
    existing: str,
) -> dict:
    return record_message(
        recorder,
        CHANNEL,
        disagreement_message(
            bug_id, summary, run_id=run_id, impact=impact, existing=existing
        ),
    )


def failed_message(
    bug_id: int, summary: str | None, *, run_id: str, reason: str
) -> str:
    return "\n".join(
        [
            _headline(bug_id, summary),
            f":x: *Triage failed:* {reason}",
            f"<{RUN_URL.format(run_id=run_id)}|Run details>",
        ]
    )


def record_held(
    recorder: ActionsRecorder,
    bug_id: int,
    summary: str | None,
    *,
    run_id: str,
    impact: str,
    flipping: list[str],
    existing: str | None = None,
) -> dict | None:
    """Report a held run, if it recorded anything for the bug to wait on."""
    if not any(a["type"] in _BUGZILLA for a in recorder.actions):
        return None
    return record_message(
        recorder,
        CHANNEL,
        held_message(
            bug_id,
            summary,
            run_id=run_id,
            impact=impact,
            flipping=flipping,
            existing=existing,
        ),
    )


def record_failed(
    recorder: ActionsRecorder,
    bug_id: int,
    summary: str | None,
    *,
    run_id: str,
    reason: str,
) -> dict:
    return record_message(
        recorder,
        CHANNEL,
        failed_message(bug_id, summary, run_id=run_id, reason=reason),
    )
