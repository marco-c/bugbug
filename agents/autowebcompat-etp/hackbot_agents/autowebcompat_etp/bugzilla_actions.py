"""Record the Bugzilla actions the local runner posts by default as hackbot actions.

The local runner drafts a comment, field changes and the combined screenshots,
and posts them once the reviewer approves. A run on hackbot records the same
defaults (see `bug_actions`), so hackbot-api can apply them once someone
approves the run there:

- `bugzilla.update_bug`: the diagnosis tags and triage, and a close or needinfo
  the outcome suggests. hackbot-api applies it with the comment in one change.
- `bugzilla.add_comment`: the drafted comment.
- `bugzilla.add_attachment`: the screenshots, combined into one image.

The local runner puts the comment on the attachment, so the image shows in the
same post. Here it is a comment of its own, because only those get the Markdown
rendering and the run link that hackbot-api adds to its comments.
"""

import logging
import tempfile
from pathlib import Path
from typing import Any

import requests
from hackbot_runtime import ActionsRecorder
from hackbot_runtime.actions import bugzilla

from .bug_actions import (
    BUG_FIELDS,
    combine_screenshots,
    default_update,
    draft_comment,
    screenshot_attachment,
    screenshot_labels,
)
from .preflight import BUGZILLA_BUG_URL

logger = logging.getLogger("autowebcompat-etp")


def fetch_bug(bug_id: int) -> dict[str, Any] | None:
    """The bug's BUG_FIELDS, or None if the bug is private or unreadable."""
    try:
        response = requests.get(
            BUGZILLA_BUG_URL.format(bug_id),
            params={"include_fields": BUG_FIELDS},
            timeout=30,
        )
        response.raise_for_status()
        bugs = response.json().get("bugs") or []
    except requests.RequestException, ValueError, AttributeError:
        logger.exception("could not read bug %s for its field changes", bug_id)
        return None
    return bugs[0] if bugs and isinstance(bugs[0], dict) else None


async def record_bug_actions(
    recorder: ActionsRecorder,
    bug_id: int,
    result: dict[str, Any],
    screenshots: dict[str, Path],
    bug: dict[str, Any] | None,
) -> None:
    """Record the default Bugzilla actions for `result` on `bug_id`.

    `result` is the run's result as JSON, `screenshots` the local screenshot
    files by stage, in the order they are combined, and `bug` the bug's
    BUG_FIELDS. Without `bug`, the field changes are left out, since they are
    merged into its current whiteboard and user story.
    """
    if bug is not None and (changes := default_update(result, bug)):
        await bugzilla.update_bug(
            recorder,
            bug_id=bug_id,
            changes=changes,
            reasoning=(
                "The local runner's default field changes for this outcome: "
                "diagnosis tags, severity and priority if unset, and any close "
                "or needinfo the outcome suggests."
            ),
        )

    await bugzilla.add_comment(
        recorder,
        bug_id=bug_id,
        text=draft_comment(result),
        reasoning="The investigation's findings, as the local runner drafts them.",
    )

    if screenshots:
        stages = list(screenshots)
        labels = screenshot_labels(result)
        file_name, summary = screenshot_attachment(stages, labels)
        png = combine_screenshots(
            list(screenshots.values()), [labels.get(stage, stage) for stage in stages]
        )
        with tempfile.TemporaryDirectory(prefix="etp-screenshots-") as tmp:
            path = Path(tmp) / file_name
            path.write_bytes(png)
            await bugzilla.add_attachment(
                recorder,
                bug_id=bug_id,
                file_path=str(path),
                summary=summary,
                content_type="image/png",
                reasoning="The screenshots of each configuration the agent tested.",
            )
