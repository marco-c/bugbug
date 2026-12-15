"""Hand the bugs that are simple enough to fix unattended to the bug-fix agent.

Pulls a bug and its comments through the Bugzilla broker, then lets Claude read
it, look up the code it is about on Searchfox, and decide whether the fix is
simple enough. When it is, the run records two actions: a comment that posts the
analysis on the bug, then an `agents.start_run` that starts `bug-fix` on it once
this run has succeeded. The comment is how the analysis reaches the fix: bug-fix
starts from the bug alone, and reads it there. Any other bug is left untouched.
"""

import json
import sys
from pathlib import Path

from agent_tools import searchfox
from agent_tools.claude_sdk import build_sdk_server
from agent_tools.searchfox import SearchfoxContext
from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    McpServerConfig,
    ResultMessage,
)
from hackbot_runtime import ActionsRecorder, AgentError, HackbotAgentResult
from hackbot_runtime.actions import agents as agent_actions
from hackbot_runtime.actions import bugzilla as bugzilla_actions
from hackbot_runtime.claude import Reporter
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from pydantic import BaseModel, ValidationError
from searchfox import AsyncSearchfoxClient

from .config import BUGZILLA_TOOLS, FIX_AGENT

HERE = Path(__file__).resolve().parent

# `whiteboard` and `keywords` have to be named: the proxy drops them from the
# default field set. The attachment fields are dotted so Bugzilla leaves `data`
# out: a bare `attachments` returns every attachment's base64 body.
BUG_FIELDS = (
    "id,summary,status,resolution,type,product,component,severity,"
    "keywords,whiteboard,assigned_to,creator,flags,groups,"
    "attachments.id,attachments.content_type,attachments.is_obsolete,"
    "attachments.is_patch"
)

# The Bugzilla account every hackbot agent acts as.
HACKBOT_LOGIN = "hackbot@mozilla.tld"

# As in gecko-triage's preflight.
SECURITY_KEYWORD_PREFIXES = ("sec-", "csectype-", "security")

# A Phabricator revision is attached as a link of this type, with `is_patch`
# unset: the diff itself lives on Phabricator.
PHABRICATOR_CONTENT_TYPE = "text/x-phabricator-request"

# Read-only: the bug's surroundings and the code it is about.
ALLOWED_TOOLS = [
    *(f"mcp__bugzilla__{name}" for name in BUGZILLA_TOOLS),
    *(f"mcp__searchfox__{tool.name}" for tool in searchfox.TOOLS),
]


class Verdict(BaseModel):
    capable: bool
    reasoning: str


class PerfFixScoutResult(HackbotAgentResult):
    bug_id: int
    capable: bool | None = None
    reasoning: str | None = None
    # Whether the comment and the hand-off were recorded. hackbot-api applies them
    # unattended only when this is True (`auto_apply_requires_consent`).
    auto_apply: bool = False
    # Why the bug was not judged at all, when it was skipped.
    skip_reason: str | None = None


async def fetch_bug(bugzilla_mcp_server: McpServerConfig, bug: int) -> dict:
    """The bug's fields and comments, read through the Bugzilla broker."""
    async with (
        streamablehttp_client(bugzilla_mcp_server["url"]) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        res = await session.call_tool(
            "get_bugs",
            {"ids": [bug], "include_fields": BUG_FIELDS, "include_comments": True},
        )
    text = "".join(getattr(c, "text", "") for c in res.content)
    if res.isError:
        raise AgentError(f"bug {bug}: Bugzilla lookup failed: {text}")
    return parse_bug(json.loads(text), bug)


def parse_bug(payload: dict, bug: int) -> dict:
    """The bug in a `get_bugs` reply, which has to include its comments."""
    bugs = payload.get("bugs") or []
    if not bugs:
        raise AgentError(f"bug {bug}: not found or not accessible")
    # `get_bugs` still succeeds when only the comments failed to load, and the
    # description is one of them: without it there is nothing to judge.
    if "comments_error" in payload:
        raise AgentError(
            f"bug {bug}: comments could not be loaded: {payload['comments_error']}"
        )
    return bugs[0]


def skip_reason(bug: dict) -> str | None:
    """Why the bug needs no verdict, or None to judge it.

    These are facts about the bug, so they are checked here and not left to the
    model: a yes verdict ends in a public patch with nobody in between.
    """
    if bug.get("resolution"):
        return f"the bug is already resolved ({bug['resolution']})"
    if bug.get("groups") or any(
        keyword.startswith(SECURITY_KEYWORD_PREFIXES)
        for keyword in bug.get("keywords") or ()
    ):
        return "the bug is a security or restricted bug"
    # A needinfo for hackbot starts a bug-fix run of its own, and a comment from
    # hackbot means a run has already been there. Fixing the bug here as well
    # would put a second patch on it.
    if any(
        flag.get("name") == "needinfo" and flag.get("requestee") == HACKBOT_LOGIN
        for flag in bug.get("flags") or ()
    ):
        return "hackbot was already requested on the bug with a needinfo"
    if any(c.get("creator") == HACKBOT_LOGIN for c in bug.get("comments") or ()):
        return "hackbot has already commented on the bug"
    if any(
        not attachment.get("is_obsolete")
        and (
            attachment.get("is_patch")
            or attachment.get("content_type") == PHABRICATOR_CONTENT_TYPE
        )
        for attachment in bug.get("attachments") or ()
    ):
        return "the bug already has a patch attached"
    return None


def render_comment(reasoning: str) -> str:
    return (HERE / "templates" / "comment.md").read_text().format(reasoning=reasoning)


def render_bug(bug: dict) -> str:
    """The bug and its comments as the prompt the model judges."""
    lines = [
        f"Bug {bug['id']}: {bug.get('summary')}",
        f"Product/Component: {bug.get('product')} :: {bug.get('component')}",
        f"Type: {bug.get('type')}",
        f"Severity: {bug.get('severity')}",
        f"Keywords: {', '.join(bug.get('keywords') or []) or '(none)'}",
        f"Whiteboard: {bug.get('whiteboard') or '(empty)'}",
        f"Assignee: {bug.get('assigned_to')}",
        f"Reporter: {bug.get('creator')}",
        "",
    ]
    for c in bug.get("comments") or ():
        lines += [
            f"--- Comment {c.get('count')} by {c.get('creator')} "
            f"at {c.get('creation_time')} ---",
            c.get("text") or "",
            "",
        ]
    return "\n".join(lines)


async def judge(
    bug: dict,
    *,
    bugzilla_mcp_server: McpServerConfig,
    model: str | None = None,
    max_turns: int | None = None,
    effort: str | None = None,
    verbose: bool = False,
    log: Path | None = None,
) -> tuple[Verdict, ResultMessage]:
    """Claude's verdict on whether the bug is simple enough to fix unattended."""
    # Searchfox is public (no credentials), so it runs in-process rather than
    # through the broker.
    searchfox_server = build_sdk_server(
        "searchfox", SearchfoxContext(client=AsyncSearchfoxClient()), searchfox.TOOLS
    )
    options = ClaudeAgentOptions(
        system_prompt=(HERE / "prompts" / "system.md").read_text(),
        mcp_servers={"bugzilla": bugzilla_mcp_server, "searchfox": searchfox_server},
        # No built-in tools: there is no checkout to read and nothing to run.
        tools=[],
        allowed_tools=ALLOWED_TOOLS,
        permission_mode="bypassPermissions",
        output_format={"type": "json_schema", "schema": Verdict.model_json_schema()},
        model=model,
        max_turns=max_turns,
        **({"effort": effort} if effort else {}),
        setting_sources=[],
    )

    subject = f"bug {bug['id']}"
    result_msg: ResultMessage | None = None
    with Reporter(verbose=verbose, log_path=log) as reporter:
        reporter.header(subject)
        async with ClaudeSDKClient(options=options) as client:
            await client.query(render_bug(bug))
            async for msg in client.receive_response():
                reporter.message(msg)
                if isinstance(msg, ResultMessage):
                    result_msg = msg

    if result_msg is None:
        raise AgentError(f"{subject}: agent produced no result message")
    if result_msg.is_error:
        raise AgentError(
            f"{subject} check failed: {result_msg.result or result_msg.subtype}"
        )
    try:
        verdict = Verdict.model_validate(result_msg.structured_output)
    except ValidationError as exc:
        raise AgentError(f"{subject}: agent returned no usable verdict") from exc
    return verdict, result_msg


async def run_perf_fix_scout(
    *,
    bugzilla_mcp_server: McpServerConfig,
    bug: int,
    actions_recorder: ActionsRecorder,
    fetch_bug=fetch_bug,
    judge=judge,
    **judge_options,
) -> PerfFixScoutResult:
    """Hand the bug to the bug-fix agent if it is simple enough to fix unattended."""
    bug_fields = await fetch_bug(bugzilla_mcp_server, bug)
    reason = skip_reason(bug_fields)
    if reason:
        print(f"[perf_fix_scout] skipping bug {bug}: {reason}", file=sys.stderr)
        return PerfFixScoutResult(
            bug_id=bug, num_turns=0, total_cost_usd=0.0, skip_reason=reason
        )

    verdict, result_msg = await judge(
        bug_fields, bugzilla_mcp_server=bugzilla_mcp_server, **judge_options
    )

    if verdict.capable:
        # Recorded, not applied, and applied in this order: the analysis is on
        # the bug before the fix starts reading it.
        await bugzilla_actions.add_comment(
            actions_recorder,
            bug_id=bug,
            text=render_comment(verdict.reasoning),
            reasoning=verdict.reasoning,
        )
        # From code, not as a model tool: the model never picks the agent or
        # the bug that is handed on.
        agent_actions.allow_agents(actions_recorder, [FIX_AGENT])
        await agent_actions.start_run(
            actions_recorder,
            agent=FIX_AGENT,
            bug_id=bug,
            reasoning=verdict.reasoning,
        )

    return PerfFixScoutResult(
        bug_id=bug,
        capable=verdict.capable,
        reasoning=verdict.reasoning,
        auto_apply=verdict.capable,
        num_turns=result_msg.num_turns,
        total_cost_usd=result_msg.total_cost_usd,
    )
