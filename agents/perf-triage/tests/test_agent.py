import tempfile
from pathlib import Path

from hackbot_agents.perf_triage.agent import run_perf_triage
from hackbot_agents.perf_triage.hooks import FEEDBACK_TAGS
from hackbot_agents.perf_triage.triage import ComponentDecision, TriageResult
from hackbot_agents.perf_triage.triage.result import MemoryReportFinding, ProfileFinding
from hackbot_runtime.actions import ActionsRecorder

BUG = 1839859
SEL = {
    "platforms": [
        "platform-windows",
        "platform-macos",
        "platform-linux",
        "platform-android",
    ],
    "browser": ["browser-minor"],
    "site": ["site-major"],
    "configuration": ["scenario-general"],
    "pageload": ["pageload-none"],
    "pages": ["pages-rare"],
    "resource": ["resource-none"],
    "reproducible": ["reproducible-reproduced"],
    "additional": [],
}


def triage(**kw) -> TriageResult:
    base = dict(
        impact="low",
        score=7.2,
        keywords=["perf:responsiveness", "reproducible"],
        severity="S3",
        comment="rated **low**",
        selections=SEL,
        unestablished=[],
    )
    base.update(kw)
    return TriageResult(**base)


async def run(
    result: TriageResult,
    *,
    impact="?",
    comments=(),
    url="",
    attachments=(),
    run_id=None,
    history=(),
    whiteboard="",
):
    recorder = ActionsRecorder(artifacts_dir=Path(tempfile.mkdtemp()))
    seen: dict = {}

    async def fake_fetch_bug(_server, _bug):
        return {
            "id": BUG,
            "summary": "Slow scrolling",
            "creator": "reporter@example.com",
            "product": "Core",
            "component": "DOM: Core & HTML",
            "cf_performance_impact": impact,
            "keywords": [],
            "url": url,
            "whiteboard": whiteboard,
        }

    async def fake_fetch_comments(_server, _bug):
        return list(comments)

    async def fake_fetch_attachments(_server, _bug):
        return list(attachments)

    async def fake_fetch_history(_server, _bug):
        return None if history is None else list(history)

    async def fake_triage(profile_urls):
        seen["profile_urls"] = profile_urls
        return result

    findings = await run_perf_triage(
        bug_id=BUG,
        bugzilla_mcp_server={"type": "http", "url": "http://broker.invalid/mcp"},
        recorder=recorder,
        triage=fake_triage,
        fetch_bug=fake_fetch_bug,
        fetch_comments=fake_fetch_comments,
        fetch_attachments=fake_fetch_attachments,
        fetch_history=fake_fetch_history,
        run_id=run_id,
    )
    return findings, recorder, seen


def types(recorder):
    return [a["type"] for a in recorder.actions]


async def test_failed_triage_records_nothing():
    f, r, _ = await run(
        triage(impact="none", score=0, comment="", failure_reason="no bug")
    )
    assert r.actions == []
    assert not f.auto_apply


async def test_full_mode_confident_records_both_and_auto_applies():
    f, r, _ = await run(triage())
    assert types(r) == ["bugzilla.add_comment", "bugzilla.update_bug"]
    assert r.actions[1]["params"]["changes"] == {
        "cf_performance_impact": "low",
        "keywords": {"add": ["perf:responsiveness", "reproducible"]},
    }
    assert f.auto_apply
    assert f.write_mode == "full"


async def test_comment_ends_with_reaction_footer_then_tags():
    _, r, _ = await run(triage())
    text = r.actions[0]["params"]["text"]
    assert "\n\n---\n\nIf you'd like to provide feedback" in text
    assert text.endswith(FEEDBACK_TAGS)
    assert text.count("👍 or 👎") == 1


async def test_no_keywords_omits_the_keywords_change():
    _, r, _ = await run(triage(keywords=[]))
    assert r.actions[1]["params"]["changes"] == {"cf_performance_impact": "low"}


async def test_unstable_records_but_holds():
    f, r, _ = await run(triage(unestablished=["pages-affected"]))
    assert len(r.actions) == 2
    assert not f.auto_apply
    assert f.stability["flipping"] == ["pages-affected"]


async def test_comment_only_agreement_records_nothing():
    f, r, _ = await run(triage(), impact="low")
    assert r.actions == []
    assert f.skipped_reason == "agrees with existing rating"
    assert not f.auto_apply


async def test_comment_only_disagreement_records_comment_only():
    f, r, _ = await run(triage(), impact="medium")
    assert types(r) == ["bugzilla.add_comment"]
    assert "Existing rating: **medium**" in r.actions[0]["params"]["text"]
    assert f.auto_apply


async def test_comment_only_unstable_disagreement_holds():
    f, r, _ = await run(triage(unestablished=["pages-affected"]), impact="medium")
    assert types(r) == ["bugzilla.add_comment"]
    assert not f.auto_apply


async def test_profile_urls_reach_triage():
    _, _, seen = await run(triage(), comments=["see https://share.firefox.dev/44agmdV"])
    assert seen["profile_urls"] == ["https://share.firefox.dev/44agmdV"]


async def test_no_profile_urls_when_none_linked():
    _, _, seen = await run(triage())
    assert seen["profile_urls"] == []


async def test_failed_bug_lookup_records_nothing_and_skips_triage():
    # A broker failure returns {}; that must not read as "unrated" and let a
    # confident run overwrite a rating a person already set.
    recorder = ActionsRecorder(artifacts_dir=Path(tempfile.mkdtemp()))
    called = []

    async def empty(_s, _b):
        return {}

    async def no_comments(_s, _b):
        return []

    async def fake_triage(urls):
        called.append(urls)
        return triage()

    f = await run_perf_triage(
        bug_id=BUG,
        bugzilla_mcp_server={},
        recorder=recorder,
        triage=fake_triage,
        fetch_bug=empty,
        fetch_comments=no_comments,
    )
    assert recorder.actions == []
    assert not f.auto_apply
    assert f.skipped_reason == "bug lookup failed"
    assert called == []


async def test_high_needinfos_the_reviewer():
    _, r, _ = await run(triage(impact="high", score=60, keywords=[]))
    assert r.actions[1]["params"]["changes"]["flags"] == [
        {
            "name": "needinfo",
            "status": "?",
            "requestee": "bas@basschouten.com",
            "new": True,
        }
    ]


async def test_below_high_sets_no_flag():
    _, r, _ = await run(triage(impact="medium", score=30))
    assert "flags" not in r.actions[1]["params"]["changes"]


async def test_pending_needinfo_is_rated_not_just_commented():
    """BugBot sends a parked bug once its diagnostics needinfo clears."""
    f, r, _ = await run(triage(keywords=[]), impact="pending-needinfo")
    assert f.write_mode == "full"
    assert r.actions[1]["params"]["changes"] == {"cf_performance_impact": "low"}
    assert "Existing rating" not in r.actions[0]["params"]["text"]


RUN = "run-123"


def slack(recorder):
    msgs = [a for a in recorder.actions if a["type"] == "slack.post_message"]
    assert len(msgs) <= 1
    return msgs[0]["params"] if msgs else None


async def test_held_run_posts_to_perf_triage():
    f, r, _ = await run(triage(unestablished=["pages-affected"]), run_id=RUN)
    assert not f.auto_apply
    msg = slack(r)
    assert msg["channel"] == "#perf-triage"
    assert "Slow scrolling" in msg["text"]
    assert "Held for review" in msg["text"]
    assert "Rated low" in msg["text"]
    assert "pages-affected" in msg["text"]
    assert f"/runs/{RUN}" in msg["text"]
    assert types(r)[-1] == "slack.post_message"


async def test_held_disagreement_posts_to_perf_triage():
    _, r, _ = await run(
        triage(unestablished=["pages-affected"]), impact="medium", run_id=RUN
    )
    assert "Held for review" in slack(r)["text"]


async def test_confident_run_posts_nothing():
    _, r, _ = await run(triage(), run_id=RUN)
    assert slack(r) is None


async def test_unstable_agreement_posts_nothing():
    # Nothing was recorded for the bug, so nothing waits on a person.
    _, r, _ = await run(
        triage(unestablished=["pages-affected"]), impact="low", run_id=RUN
    )
    assert r.actions == []


async def test_failed_triage_posts_the_reason():
    _, r, _ = await run(
        triage(impact="none", score=0, comment="", failure_reason="no calculator"),
        run_id=RUN,
    )
    assert types(r) == ["slack.post_message"]
    msg = slack(r)["text"]
    assert "Triage failed:* no calculator" in msg
    assert f"/runs/{RUN}" in msg


async def test_failed_bug_lookup_posts():
    recorder = ActionsRecorder(artifacts_dir=Path(tempfile.mkdtemp()))

    async def empty(_s, _b):
        return {}

    f = await run_perf_triage(
        bug_id=BUG,
        bugzilla_mcp_server={},
        recorder=recorder,
        triage=None,
        fetch_bug=empty,
        run_id=RUN,
    )
    assert f.skipped_reason == "bug lookup failed"
    assert types(recorder) == ["slack.post_message"]
    assert "bug lookup failed" in slack(recorder)["text"]


LAYOUT = ComponentDecision(
    action="move", name="Core :: Layout", basis="profile", verified=True
)


def update(recorder):
    return next(a for a in recorder.actions if a["type"] == "bugzilla.update_bug")


async def test_confident_run_moves_with_the_rating():
    f, r, _ = await run(triage(component=LAYOUT))
    assert f.auto_apply
    assert update(r)["params"]["changes"]["component"] == "Layout"
    comment = r.actions[0]["params"]["text"]
    assert "Moved to Core :: Layout (filed in Core :: DOM: Core & HTML)" in comment
    assert "Suggested component" not in comment


async def test_held_run_carries_the_move_for_review():
    f, r, _ = await run(triage(component=LAYOUT, unestablished=["pages-affected"]))
    assert not f.auto_apply
    assert update(r)["params"]["changes"]["component"] == "Layout"


async def test_disagreement_on_a_rated_bug_moves_only_the_component():
    _, r, _ = await run(triage(component=LAYOUT), impact="medium")
    assert update(r)["params"]["changes"] == {"component": "Layout"}


async def test_blocked_move_keeps_the_suggestion():
    left_layout = [
        {
            "who": "person@example.com",
            "changes": [
                {
                    "field_name": "component",
                    "removed": "Layout",
                    "added": "DOM: Core & HTML",
                }
            ],
        }
    ]
    _, r, _ = await run(triage(component=LAYOUT), history=left_layout)
    assert "component" not in update(r)["params"]["changes"]
    assert "Suggested component: Core :: Layout" in r.actions[0]["params"]["text"]


async def test_history_lookup_failure_does_not_move():
    _, r, _ = await run(triage(component=LAYOUT), history=None)
    assert "component" not in update(r)["params"]["changes"]


async def test_agreement_with_a_move_comments_and_moves():
    f, r, _ = await run(triage(component=LAYOUT), impact="low")
    assert types(r) == ["bugzilla.add_comment", "bugzilla.update_bug"]
    assert update(r)["params"]["changes"] == {"component": "Layout"}
    text = r.actions[0]["params"]["text"]
    assert "Moved to Core :: Layout" in text
    assert "Existing rating: **low** · this triage: **low**" in text
    assert f.skipped_reason is None


async def test_agreement_with_a_blocked_move_stays_silent():
    left_layout = [
        {
            "who": "person@example.com",
            "changes": [
                {
                    "field_name": "component",
                    "removed": "Layout",
                    "added": "DOM: Core & HTML",
                }
            ],
        }
    ]
    _, r, _ = await run(triage(component=LAYOUT), impact="low", history=left_layout)
    assert r.actions == []


async def test_disagreement_posts_to_perf_triage():
    _, r, _ = await run(triage(), impact="medium", run_id=RUN)
    msg = slack(r)["text"]
    assert "Disagrees with the existing rating:* medium, this triage low" in msg
    assert f"/runs/{RUN}" in msg


async def test_held_disagreement_names_the_existing_rating_once():
    _, r, _ = await run(
        triage(unestablished=["pages-affected"]), impact="medium", run_id=RUN
    )
    msg = slack(r)["text"]
    assert "Rated low (existing rating medium), not posted" in msg
    assert "Disagrees" not in msg


async def test_agreement_that_moves_posts_nothing():
    _, r, _ = await run(triage(component=LAYOUT), impact="low", run_id=RUN)
    assert slack(r) is None


# --- the [perf-reproduce] whiteboard tag ------------------------------------- #

PROFILE = ProfileFinding(url="https://share.firefox.dev/abc", analysed=True)
MEMORY = MemoryReportFinding(attachment=9702605)


def _updates(r):
    return [
        a["params"]["changes"] for a in r.actions if a["type"] == "bugzilla.update_bug"
    ]


async def test_an_analysed_profile_tags_the_bug():
    _, r, _ = await run(triage(profile=PROFILE), whiteboard="[qf]")
    assert _updates(r)[0]["whiteboard"] == "[qf] [perf-reproduce]"


async def test_a_memory_report_tags_the_bug():
    _, r, _ = await run(triage(memory_report=MEMORY))
    assert _updates(r)[0]["whiteboard"] == "[perf-reproduce]"


async def test_a_high_rating_tags_the_bug():
    _, r, _ = await run(triage(impact="high", score=60, keywords=[]))
    assert _updates(r)[0]["whiteboard"] == "[perf-reproduce]"


async def test_a_profile_that_was_not_analysed_does_not_tag():
    unread = ProfileFinding(url="https://share.firefox.dev/x", analysed=False)
    _, r, _ = await run(triage(profile=unread))
    assert "whiteboard" not in _updates(r)[0]


async def test_an_already_tagged_bug_is_not_tagged_again():
    _, r, _ = await run(triage(profile=PROFILE), whiteboard="[perf-reproduce]")
    assert "whiteboard" not in _updates(r)[0]


async def test_a_rated_bug_gets_the_tag_with_the_comment():
    f, r, _ = await run(triage(impact="medium", profile=PROFILE), impact="low")
    assert [a["type"] for a in r.actions] == [
        "bugzilla.add_comment",
        "bugzilla.update_bug",
    ]
    assert _updates(r) == [{"whiteboard": "[perf-reproduce]"}]


async def test_agreeing_with_a_rating_still_tags():
    f, r, _ = await run(triage(profile=PROFILE), impact="low")
    assert f.skipped_reason == "agrees with existing rating"
    assert [a["type"] for a in r.actions] == ["bugzilla.update_bug"]
    assert f.auto_apply


async def test_agreeing_and_unsure_holds_the_tag():
    f, r, _ = await run(
        triage(profile=PROFILE, unestablished=["pages-affected"]), impact="low"
    )
    assert _updates(r) == [{"whiteboard": "[perf-reproduce]"}]
    assert not f.auto_apply


async def test_a_rating_a_reproduction_would_change_is_tagged():
    """Bug 2083441's real selections: low now, medium if reproduced."""
    sel = {
        "platforms": ["platform-android"],
        "browser": ["browser-major"],
        "site": ["site-minor"],
        "configuration": ["scenario-rare"],
        "pageload": ["pageload-none"],
        "pages": ["pages-unclear"],
        "resource": ["resource-none"],
        "reproducible": ["reproducible-not-attempted"],
        "additional": [],
    }
    _, r, _ = await run(triage(keywords=[], selections=sel))
    assert _updates(r)[0]["whiteboard"] == "[perf-reproduce]"


async def test_agreement_that_moves_carries_the_tag_with_the_move():
    _, r, _ = await run(triage(component=LAYOUT, profile=PROFILE), impact="low")
    assert _updates(r) == [{"component": "Layout", "whiteboard": "[perf-reproduce]"}]
