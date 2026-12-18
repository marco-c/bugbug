"""One run: preflight, triage, stability check, then record the writes.

The model makes exactly one judgement here -- the triage skill's. Everything that
decides what reaches the bug is code: the write mode (preflight), whether the
rating is stable enough to apply unattended (the calculator re-scored over the
inputs the bug left open), and the comment text. hackbot-api applies the recorded
actions only when ``auto_apply`` is true; otherwise they wait for a person.
"""

from collections.abc import Awaitable, Callable

from claude_agent_sdk import McpServerConfig
from hackbot_agents.perf_triage.triage import TriageResult
from hackbot_agents.perf_triage.triage.stability import (
    check_stability,
    reproducing_would_change_rating,
)
from hackbot_runtime import HackbotAgentResult
from hackbot_runtime.actions import ActionsRecorder, bugzilla

from . import notify, preflight
from .comment import render_comment
from .hooks import (
    REPRO_TAG,
    REVIEW_FLAGS,
    add_comment_hook,
    feedback_tags_hook,
    update_bug_hook,
    with_repro_tag,
)
from .preflight import WriteMode

TriageFn = Callable[[list[str]], Awaitable[TriageResult]]


def repro_ready(result: TriageResult) -> bool:
    """Whether a reproduction attempt is worth it.

    A high rating, a profile or a memory report to work from, or a rating that
    a reproduction attempt would change.
    """
    return (
        result.impact == "high"
        or bool(result.profile and result.profile.analysed)
        or result.memory_report is not None
        or reproducing_would_change_rating(result.selections)
    )


class PerfTriageFindings(HackbotAgentResult):
    triage: TriageResult | None = None
    stability: dict | None = None
    write_mode: WriteMode = "full"
    skipped_reason: str | None = None
    # This run's verdict on whether its recorded actions may reach the bug with
    # nobody in between. hackbot-api reads it as findings.auto_apply.
    auto_apply: bool = False


async def run_perf_triage(
    *,
    bug_id: int,
    bugzilla_mcp_server: McpServerConfig,
    recorder: ActionsRecorder,
    triage: TriageFn,
    fetch_bug=preflight.fetch_bug,
    fetch_comments=preflight.fetch_comments,
    fetch_attachments=preflight.fetch_attachments,
    fetch_history=preflight.fetch_history,
    num_turns: Callable[[], int] = lambda: 0,
    total_cost_usd: Callable[[], float | None] = lambda: None,
    run_id: str | None = None,
) -> PerfTriageFindings:
    """Triage the bug; with ``run_id``, report a held or failed run to Slack."""
    bug = await fetch_bug(bugzilla_mcp_server, bug_id)
    summary = bug.get("summary")

    def failed(reason: str) -> None:
        if run_id:
            notify.record_failed(
                recorder, bug_id, summary, run_id=run_id, reason=reason
            )

    # Fail closed: preflight returns {} on a broker failure, and an empty bug
    # would read as unrated -- letting a confident run overwrite a person's rating.
    if bug.get("id") != bug_id or "cf_performance_impact" not in bug:
        failed("bug lookup failed")
        return PerfTriageFindings(num_turns=0, skipped_reason="bug lookup failed")
    comments = await fetch_comments(bugzilla_mcp_server, bug_id)
    mode = preflight.write_mode(bug)
    existing = bug.get("cf_performance_impact")
    recorder.add_hook("bugzilla.add_comment", add_comment_hook(recorder, bug_id))
    recorder.add_hook("bugzilla.add_comment", feedback_tags_hook)
    whiteboard = bug.get("whiteboard") or ""

    attachments = await fetch_attachments(bugzilla_mcp_server, bug_id)
    result = await triage(preflight.profile_urls(bug, comments, attachments))

    move_to = None
    if result.ok and result.component is not None:
        history = await fetch_history(bugzilla_mcp_server, bug_id)
        move_to = preflight.component_move(bug, history, result.component)
    recorder.add_hook(
        "bugzilla.update_bug",
        update_bug_hook(recorder, bug_id, mode, move_to, whiteboard),
    )

    def findings(**kw) -> PerfTriageFindings:
        return PerfTriageFindings(
            num_turns=num_turns(),
            total_cost_usd=total_cost_usd(),
            triage=result,
            write_mode=mode,
            **kw,
        )

    if not result.ok:
        failed(result.failure_reason or "no reason given")
        return findings(skipped_reason=f"triage failed: {result.failure_reason}")

    stability = check_stability(result.selections, result.unestablished)
    stability_dict = {
        "confident": stability.confident,
        "bands": sorted(stability.bands),
        "flipping": list(stability.flipping),
        "unknown": list(stability.unknown),
    }

    tag: dict = {}
    if repro_ready(result) and REPRO_TAG not in whiteboard:
        tag = {"whiteboard": with_repro_tag(whiteboard)}
    tag_reason = "Enough evidence to try reproducing it"

    # Agreeing leaves nothing to say, unless the run moves the bug: a move needs
    # its comment to say why. The tag still helps whoever picks the bug up for
    # reproduction.
    if mode == "comment_only" and result.impact == existing and not move_to:
        if tag:
            await bugzilla.update_bug(
                recorder, bug_id=bug_id, changes=tag, reasoning=tag_reason
            )
        return findings(
            stability=stability_dict,
            skipped_reason="agrees with existing rating",
            auto_apply=bool(tag) and stability.confident,
        )

    current = f"{bug.get('product', '')} :: {bug.get('component', '')}"
    text = render_comment(
        result,
        stability,
        mode,
        current_component=current,
        existing_impact=existing,
        moved=move_to is not None,
    )
    await bugzilla.add_comment(
        recorder,
        bug_id=bug_id,
        text=text,
        reasoning=f"Performance triage: {result.impact} ({result.score})",
    )
    if mode == "full":
        changes: dict = {"cf_performance_impact": result.impact}
        if result.keywords:
            changes["keywords"] = {"add": list(result.keywords)}
        if result.impact == "high":
            changes["flags"] = REVIEW_FLAGS
        if move_to:
            changes["component"] = move_to
        changes.update(tag)
        await bugzilla.update_bug(
            recorder,
            bug_id=bug_id,
            changes=changes,
            reasoning="Set from the triage calculator's rating and keywords",
        )
    elif move_to:
        await bugzilla.update_bug(
            recorder,
            bug_id=bug_id,
            changes={"component": move_to, **tag},
            reasoning=f"Moved to the component the triage verified: {move_to}",
        )
    elif tag:
        await bugzilla.update_bug(
            recorder, bug_id=bug_id, changes=tag, reasoning=tag_reason
        )
    disagrees = mode == "comment_only" and result.impact != existing
    if run_id and not stability.confident:
        notify.record_held(
            recorder,
            bug_id,
            summary,
            run_id=run_id,
            impact=result.impact,
            flipping=list(stability.flipping),
            existing=existing if disagrees else None,
        )
    elif run_id and disagrees:
        notify.record_disagreement(
            recorder,
            bug_id,
            summary,
            run_id=run_id,
            impact=result.impact,
            existing=existing,
        )
    return findings(stability=stability_dict, auto_apply=stability.confident)
