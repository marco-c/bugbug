"""The Bugzilla actions an ETP investigation result causes.

Shared by the local runner, which drafts them for the reviewer to edit, and the
agent, which records the drafts as hackbot actions. Both start from the same
defaults: the drafted comment, the combined screenshots, the diagnosis tags and
triage, and a close or needinfo the outcome suggests.

Works on the result as JSON (a dict), and needs only the standard library and
Pillow: the local runner is a script that imports this module outside the
agent's environment.
"""

import io
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ETP_NAMES = {"off": "ETP off", "standard": "Standard ETP", "strict": "Strict ETP"}
FILTER_LIST_NAMES = {"easylist": "EasyList", "easyprivacy": "EasyPrivacy"}

# The bug fields the drafted field changes and needinfo are worked out from.
BUG_FIELDS = "whiteboard,cf_user_story,severity,priority,creator"


class Resolution(StrEnum):
    """Bugzilla resolutions a bug can be closed with (DUPLICATE needs a dup_id)."""

    FIXED = "FIXED"
    INVALID = "INVALID"
    WONTFIX = "WONTFIX"
    INACTIVE = "INACTIVE"
    WORKSFORME = "WORKSFORME"
    INCOMPLETE = "INCOMPLETE"


def describe_config(etp: str, filter_lists: list[str] | None = None) -> str:
    """E.g. "Strict ETP + EasyList", like the agent's own description."""
    names = [FILTER_LIST_NAMES.get(name, name) for name in filter_lists or []]
    return " + ".join([ETP_NAMES.get(etp, etp), *names])


def configs(result: dict[str, Any] | None) -> tuple[str, str]:
    """The baseline and target configurations of a result, described."""
    etp = (result or {}).get("etp") or "strict"
    target = describe_config(etp, (result or {}).get("filter_lists"))
    return describe_config("standard" if etp == "strict" else "off"), target


# --- comment -----------------------------------------------------------------


def tri_state(value: bool | None) -> str:
    return {True: "broken", False: "works", None: "not tested"}[value]


def draft_comment(result: dict[str, Any]) -> str:
    out = ["**Automated ETP investigation** (autowebcompat-etp agent)", ""]
    out += [result.get("summary", "").strip(), ""]
    baseline, target = configs(result)
    out.append(f"- {baseline}: {tri_state(result.get('broken_in_baseline'))}")
    out.append(f"- {target}: {tri_state(result.get('broken_in_target'))}")
    if result.get("failure_reason"):
        out.append(f"- Outcome: `{result['failure_reason']}`")
    else:
        verified = "verified" if result.get("exception_verified") else "not verified"
        out.append(f"- Outcome: fix {verified} with skip-URL prefs")
    if prefs := result.get("culprit_prefs"):
        out.append("- Culprit prefs: " + ", ".join(f"`{p}`" for p in prefs))

    if blocked := result.get("blocked_resources"):
        out += ["", "**Blocked resources**", ""]
        out += [f"- {resource}" for resource in blocked]

    if records := result.get("exception_records"):
        out += ["", "**Proposed `url-classifier-exceptions` entries**", ""]
        out += ["```json", json.dumps(records, indent=2), "```", ""]
        for proposal in result.get("proposed_exceptions", []):
            out.append(f"- `{proposal['urlPattern']}`: {proposal['rationale']}")

    if shim := result.get("proposed_shim"):
        out += [
            "",
            f"**Proposed SmartBlock shim:** {shim['name']} (`{shim['kind']}`)",
            "",
        ]
        out.append("- Replaces: " + ", ".join(f"`{m}`" for m in shim["matches"]))
        if shim.get("unblocksOnOptIn"):
            out.append(
                "- Unblocks on opt-in: "
                + ", ".join(f"`{m}`" for m in shim["unblocksOnOptIn"])
            )
        if shim.get("existing_shim_id"):
            out.append(f"- Extends existing shim `{shim['existing_shim_id']}`")
        out.append(f"- Behavior: {shim['behavior']}")
        out.append(f"- Rationale: {shim['rationale']}")

    for key, title in (
        ("existing_exceptions", "Existing exception entries that overlap"),
        ("existing_shims", "Existing shims that overlap"),
    ):
        if existing := result.get(key):
            out += ["", f"**{title}**", ""]
            out += ["```json", json.dumps(existing, indent=2), "```"]

    if steps := result.get("steps"):
        out += ["", "**Steps**", "", steps.strip()]
    return "\n".join(out).strip() + "\n"


# --- close and needinfo ------------------------------------------------------


@dataclass(frozen=True)
class OutcomeActions:
    """The Bugzilla actions the form suggests for an outcome."""

    # Resolution to suggest when closing the bug; None for outcomes that still
    # need work (a fix to land, more investigation).
    resolution: Resolution | None = None
    # Whether "close the bug" starts ticked.
    close: bool = False
    # Whether "needinfo the reporter" starts ticked. When the exception tags
    # are added, the step that deploys the exceptions needinfos the reporter,
    # so the UI unticks it then.
    needinfo: bool = False


# By the agent's failure_reason; other outcomes get the defaults.
OUTCOME_ACTIONS = {
    "not_etp": OutcomeActions(Resolution.INVALID),
    "not_reproducible": OutcomeActions(
        Resolution.WORKSFORME, close=True, needinfo=True
    ),
    "fixed_by_list_update": OutcomeActions(
        Resolution.WORKSFORME, close=True, needinfo=True
    ),
    "broken_in_baseline": OutcomeActions(Resolution.INVALID, close=True),
    # Left open while the reviewer decides whether to add the exceptions.
    "anti_adblock": OutcomeActions(Resolution.WONTFIX),
    "blocked": OutcomeActions(Resolution.INCOMPLETE),
    "blocked_captcha": OutcomeActions(Resolution.INCOMPLETE),
    "blocked_geo": OutcomeActions(Resolution.INCOMPLETE),
    "login": OutcomeActions(Resolution.INCOMPLETE),
    "down": OutcomeActions(Resolution.INCOMPLETE),
}


def draft_outcome_actions(result: dict[str, Any] | None) -> OutcomeActions:
    reason = (result or {}).get("failure_reason") or ""
    return OUTCOME_ACTIONS.get(reason, OutcomeActions())


# --- field changes -----------------------------------------------------------


EXCEPTION_CATEGORY_TAG_RE = re.compile(r"\[exception-(baseline|convenience)\]")
DIAGNOSIS_LINE_PREFIXES = ("trackers-blocked:", "classifier-features:")
# The fields that carry the tags the Remote Settings bot adds exceptions from.
EXCEPTION_TAG_FIELDS = ("whiteboard", "cf_user_story")


def draft_changes(result: dict[str, Any], bug: dict[str, Any]) -> dict[str, Any]:
    """Field edits that add the agent's diagnosis tags and triage.

    Bugzilla replaces the whiteboard and user story whole, so the tags are
    merged into the bug's current values: earlier category tags and diagnosis
    lines are replaced. Severity and priority are only set if the bug has none.
    """
    tags = result.get("whiteboard_tags") or []
    lines = result.get("user_story_lines") or []
    triage = {
        field: value
        for field in ("severity", "priority")
        if (value := result.get(field))
    }
    if not (tags or lines or triage):
        return {}
    changes = {
        field: value for field, value in triage.items() if bug.get(field) == "--"
    }
    whiteboard = bug.get("whiteboard", "")
    if any(EXCEPTION_CATEGORY_TAG_RE.fullmatch(tag) for tag in tags):
        whiteboard = EXCEPTION_CATEGORY_TAG_RE.sub("", whiteboard)
    whiteboard += "".join(tag for tag in tags if tag not in whiteboard)
    if whiteboard != bug.get("whiteboard", ""):
        changes["whiteboard"] = whiteboard

    story = bug.get("cf_user_story", "")
    kept = [
        line
        for line in story.splitlines()
        if not line.strip().startswith(DIAGNOSIS_LINE_PREFIXES)
    ]
    new_story = "\n".join(kept + lines)
    if new_story != story:
        changes["cf_user_story"] = new_story
    return changes


def exception_tags_optional(result: dict[str, Any] | None) -> bool:
    """Whether the reviewer has to opt in to the exception tags.

    Exceptions that only get around an anti-adblock wall aren't added by default.
    Mirrors `exceptionTagsOptional` in the local runner's web UI.
    """
    return bool(
        result
        and result.get("failure_reason") == "anti_adblock"
        and result.get("exception_records")
    )


def exception_tags_added(result: dict[str, Any] | None) -> bool:
    """Whether the default field changes add the exception tags."""
    return bool(
        result
        and result.get("exception_records")
        and not exception_tags_optional(result)
    )


def default_needinfo(result: dict[str, Any] | None) -> bool:
    """Whether the reporter is needinfo'd by default.

    Not when the exception tags are added, since deploying the exceptions
    needinfos the reporter. Mirrors `defaultNeedinfo` in the web UI.
    """
    return draft_outcome_actions(result).needinfo and not exception_tags_added(result)


def default_update(result: dict[str, Any], bug: dict[str, Any]) -> dict[str, Any]:
    """The field changes the local runner posts unless the reviewer edits them.

    The drafted diagnosis tags and triage (without the exception tags when they
    are opt-in), the close the outcome suggests, and a needinfo for the bug's
    reporter when the outcome asks for one. `bug` carries the BUG_FIELDS.
    """
    changes = draft_changes(result, bug)
    if exception_tags_optional(result):
        changes = {k: v for k, v in changes.items() if k not in EXCEPTION_TAG_FIELDS}
    outcome = draft_outcome_actions(result)
    if outcome.close and outcome.resolution:
        changes |= {"status": "RESOLVED", "resolution": str(outcome.resolution)}
    if default_needinfo(result) and (reporter := bug.get("creator")):
        changes["flags"] = [{"name": "needinfo", "status": "?", "requestee": reporter}]
    return changes


# --- screenshots -------------------------------------------------------------


def tracker_count_label(label: str, count: int | None) -> str:
    if count is None:
        return label
    return f"{label}, {count} blocked tracker{'' if count == 1 else 's'}"


def screenshot_labels(result: dict[str, Any] | None) -> dict[str, str]:
    """The screenshot labels, each with the blocked trackers the agent counted."""
    counts = (result or {}).get("blocked_trackers") or {}
    baseline, target = configs(result)
    stage_labels = {
        "baseline": baseline,
        "target": f"{target} (broken)",
        "fixed": f"{target} with the proposed fix",
    }
    return {
        stage: tracker_count_label(label, counts.get(stage))
        for stage, label in stage_labels.items()
    }


def combine_screenshots(paths: list[Path], labels: list[str]) -> bytes:
    """The screenshots side by side, each under its label, as one PNG."""
    images = [Image.open(p).convert("RGB") for p in paths]
    height = max(image.height for image in images)
    images = [
        image.resize((round(image.width * height / image.height), height))
        for image in images
    ]
    font = ImageFont.load_default(size=max(16, height // 30))
    header = font.size * 2
    gap = header // 2
    combined = Image.new(
        "RGB",
        (
            sum(image.width for image in images) + gap * (len(images) - 1),
            header + height,
        ),
        "white",
    )
    draw = ImageDraw.Draw(combined)
    x = 0
    for image, label in zip(images, labels, strict=True):
        draw.text((x + image.width // 2, header // 2), label, "black", font, "mm")
        combined.paste(image, (x, header))
        x += image.width + gap
    out = io.BytesIO()
    combined.save(out, "PNG", optimize=True)
    return out.getvalue()


def screenshot_attachment(stages: list[str], labels: dict[str, str]) -> tuple[str, str]:
    """The file name and summary of the combined screenshots of `stages`."""
    names = [labels.get(stage, stage) for stage in stages]
    return "-".join(stages) + ".png", "Screenshots: " + " / ".join(names)
