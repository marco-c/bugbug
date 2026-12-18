"""Decisions made in Python before any model turn: write mode and profile URLs.

Both are facts about the bug, not judgements, so they are read here rather than
left to the model -- the same reason frontend-triage stops on an attached patch in
``preflight.py`` rather than in a ruleset. Finding profile URLs in code also means
a bug without one pays nothing extra: the skill's profile step is only switched on
when this module found something to analyse.
"""

import json
import re
import sys
from typing import Literal

from claude_agent_sdk import McpServerConfig
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

# `id` is required: `get_bugs` diffs requested against returned ids.
BUG_FIELDS = (
    "id,summary,creator,product,component,cf_performance_impact,keywords,url,whiteboard"
)

WriteMode = Literal["full", "comment_only"]

# Values that mean nobody has rated the bug. Anything else is a person's rating,
# which this agent may comment on but never overwrites. `pending-needinfo` is
# triage waiting on diagnostics; BugBot sends the bug once the needinfo clears.
_UNRATED = {"?", "---", "", None, "pending-needinfo"}

# A shared short link, or a profiler.firefox.com URL that names a profile. The
# bare site (https://profiler.firefox.com/) is where you capture one, not one.
_PROFILE_URL = re.compile(
    r"https://(?:share\.firefox\.dev/[A-Za-z0-9]+"
    r"|profiler\.firefox\.com/(?:public|from-url)/[^\s)\]>\"']+)"
)


def write_mode(bug: dict) -> WriteMode:
    """``full`` when the bug is unrated, ``comment_only`` when a person rated it."""
    return "full" if bug.get("cf_performance_impact") in _UNRATED else "comment_only"


# An exported profile attached to the bug. Matched on the name the profiler
# gives its exports, not the gzip type: about:memory reports are .json.gz too.
_PROFILE_ATTACHMENT = re.compile(r"profile.*\.json(\.gz)?$", re.IGNORECASE)

# profiler-cli fetches the attachment itself, without credentials, so a private
# attachment is skipped rather than handed over as a URL that would 401.
ATTACHMENT_URL = "https://bugzilla.mozilla.org/attachment.cgi?id={}"


def profile_urls(
    bug: dict, comments: list[str], attachments: list[dict] = ()
) -> list[str]:
    """Profile links from the URL field, the comments, then attached profiles."""
    found: list[str] = []
    for text in [bug.get("url") or "", *comments]:
        for url in _PROFILE_URL.findall(text):
            url = url.rstrip(".,;:")
            if url not in found:
                found.append(url)
    for att in attachments:
        if (
            not att.get("is_obsolete")
            and not att.get("is_private")
            and _PROFILE_ATTACHMENT.search(att.get("file_name") or "")
        ):
            url = ATTACHMENT_URL.format(att["id"])
            if url not in found:
                found.append(url)
    return found


async def _call(server: McpServerConfig, tool: str, args: dict) -> dict:
    url = server.get("url") if isinstance(server, dict) else None
    if not url:
        return {}
    async with (
        streamablehttp_client(url) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        res = await session.call_tool(tool, args)
        if res.isError:
            raise RuntimeError("".join(getattr(c, "text", "") for c in res.content))
        return json.loads(res.content[0].text)


async def fetch_bug(server: McpServerConfig, bug_id: int) -> dict:
    """The bug's :data:`BUG_FIELDS` through the broker; ``{}`` on any failure."""
    try:
        bugs = (
            await _call(
                server, "get_bugs", {"ids": [bug_id], "include_fields": BUG_FIELDS}
            )
        ).get("bugs") or []
        return bugs[0] if bugs else {}
    except Exception as e:  # - fail open, see module docstring
        print(
            f"[perf_triage] bug lookup failed ({type(e).__name__}: {e})",
            file=sys.stderr,
        )
        return {}


async def fetch_comments(server: McpServerConfig, bug_id: int) -> list[str]:
    """Comment texts through the broker; ``[]`` on any failure."""
    try:
        data = await _call(server, "get_bug_comments", {"bug_id": bug_id})
        comments = data.get("comments") or []
        return [c.get("text", "") for c in comments if isinstance(c, dict)]
    except Exception as e:
        print(
            f"[perf_triage] comment lookup failed ({type(e).__name__}: {e})",
            file=sys.stderr,
        )
        return []


async def fetch_attachments(server: McpServerConfig, bug_id: int) -> list[dict]:
    """Attachment metadata through the broker; ``[]`` on any failure."""
    try:
        data = await _call(server, "get_bug_attachments", {"bug_id": bug_id})
        return [a for a in data.get("attachments") or [] if isinstance(a, dict)]
    except Exception as e:
        print(
            f"[perf_triage] attachment lookup failed ({type(e).__name__}: {e})",
            file=sys.stderr,
        )
        return []


async def fetch_history(server: McpServerConfig, bug_id: int) -> list[dict] | None:
    """The bug's change history through the broker; ``None`` on any failure.

    ``None``, not ``[]``: an empty history would read as "nobody ever moved it"
    and let a run move a bug a person placed.
    """
    try:
        data = await _call(server, "get_bug_history", {"bug_id": bug_id})
        history = data.get("history")
        return (
            [h for h in history if isinstance(h, dict)]
            if isinstance(history, list)
            else None
        )
    except Exception as e:
        print(
            f"[perf_triage] history lookup failed ({type(e).__name__}: {e})",
            file=sys.stderr,
        )
        return None


def _is_perf(component: str) -> bool:
    """A perf triage component.

    A move into one sends the bug to the perf team; it does not place it with an
    engineering team.
    """
    return component == "Performance" or component.startswith("Performance:")


def component_moves(bug: dict, history: list[dict]) -> list[tuple[str, str, str]]:
    """Every component change as ``(who, from, to)``, components as `Product :: Component`.

    Bugzilla logs product and component as separate changes, so the state before
    each entry is rebuilt by walking back from the bug's current fields.
    """
    product, component = bug.get("product", ""), bug.get("component", "")
    moves = []
    for entry in reversed(history):
        after = f"{product} :: {component}"
        for change in entry.get("changes") or []:
            if change.get("field_name") == "product":
                product = change.get("removed", product)
            elif change.get("field_name") == "component":
                component = change.get("removed", component)
        before = f"{product} :: {component}"
        if before != after:
            moves.append((entry.get("who", ""), before, after))
    moves.reverse()
    return moves


def component_move(bug: dict, history: list[dict] | None, decision) -> str | None:
    """The component to move the bug to, or None to leave it with a suggestion.

    Moves only on the skill's verified move decision, within the bug's product
    (a product change makes Bugzilla re-validate version and milestone), and never
    when a person has already placed the bug:

    - never back into a component the bug was moved out of;
    - never when its latest move was by anyone but the reporter into a non-perf
      component. Earlier stops count for nothing once the bug was routed on:
      Untriaged -> Firefox :: General -> Performance is routing, not placement.
    """
    if history is None or decision is None:
        return None
    if decision.action != "move" or not decision.verified:
        return None
    product, sep, component = decision.name.partition(" :: ")
    product, component = product.strip(), component.strip()
    if not sep or not component or product != bug.get("product"):
        return None
    if component == bug.get("component"):
        return None
    target = f"{product} :: {component}"
    moves = component_moves(bug, history)
    if any(before == target for _, before, _ in moves):
        return None
    if moves:
        who, _, after = moves[-1]
        if who != bug.get("creator") and not _is_perf(after.partition(" :: ")[2]):
            return None
    return component
