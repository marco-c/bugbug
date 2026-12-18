import tempfile
from pathlib import Path

import pytest
from agent_tools.registry import ToolError
from hackbot_agents.perf_triage.hooks import (
    REVIEW_FLAGS,
    add_comment_hook,
    update_bug_hook,
)
from hackbot_runtime.actions import ActionsRecorder

BUG = 1839859


def recorder(mode="full", move_to=None, whiteboard="") -> ActionsRecorder:
    r = ActionsRecorder(artifacts_dir=Path(tempfile.mkdtemp()))
    r.add_hook("bugzilla.add_comment", add_comment_hook(r, BUG))
    r.add_hook(
        "bugzilla.update_bug", update_bug_hook(r, BUG, mode, move_to, whiteboard)
    )
    return r


def update(r, changes, bug_id=BUG):
    return r.record("bugzilla.update_bug", {"bug_id": bug_id, "changes": changes})


def comment(r, text="rated low", bug_id=BUG, is_private=False):
    return r.record(
        "bugzilla.add_comment",
        {"bug_id": bug_id, "text": text, "is_private": is_private},
    )


def refused(fn):
    with pytest.raises(ToolError):
        fn()


def test_full_write_allowed():
    r = recorder()
    comment(r)
    update(
        r,
        {"cf_performance_impact": "low", "keywords": {"add": ["perf:responsiveness"]}},
    )
    assert [a["type"] for a in r.actions] == [
        "bugzilla.add_comment",
        "bugzilla.update_bug",
    ]


def test_reviewer_needinfo_allowed_on_high():
    r = recorder()
    update(r, {"cf_performance_impact": "high", "flags": REVIEW_FLAGS})
    assert len(r.actions) == 1


def test_top50_allowed():
    r = recorder()
    update(r, {"keywords": {"add": ["top50"]}})
    assert len(r.actions) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"keywords": {"remove": ["perf"]}},
        {"keywords": {"set": ["perf:pageload"]}},
        {"keywords": {"add": ["perf:pageload"], "remove": ["perf"]}},
        {"keywords": {"add": ["regression"]}},
        {"keywords": ["perf:pageload"]},
        {"severity": "S2"},
        {"component": "Layout"},
        {"cf_performance_impact": "?"},
        {"cf_performance_impact": "critical"},
        {"cf_performance_impact": "medium", "flags": REVIEW_FLAGS},
        {
            "cf_performance_impact": "high",
            "flags": [{"name": "needinfo", "status": "?", "requestee": "x@y.z"}],
        },
        {},
    ],
)
def test_out_of_bounds_changes_refused(changes):
    r = recorder()
    refused(lambda: update(r, changes))
    assert r.actions == []


def test_other_bug_refused():
    r = recorder()
    refused(lambda: update(r, {"cf_performance_impact": "low"}, bug_id=1))
    refused(lambda: comment(r, bug_id=1))
    assert r.actions == []


def test_update_refused_in_comment_only():
    r = recorder("comment_only")
    refused(lambda: update(r, {"cf_performance_impact": "low"}))
    comment(r)
    assert [a["type"] for a in r.actions] == ["bugzilla.add_comment"]


def test_one_of_each():
    r = recorder()
    comment(r)
    update(r, {"cf_performance_impact": "low"})
    refused(lambda: comment(r))
    refused(lambda: update(r, {"cf_performance_impact": "high"}))
    assert len(r.actions) == 2


def test_private_or_empty_comment_refused():
    r = recorder()
    refused(lambda: comment(r, is_private=True))
    refused(lambda: comment(r, text="  "))
    assert r.actions == []


def test_a_needinfo_without_new_is_refused():
    """It would replace an existing needinfo instead of adding one."""
    r = recorder()
    with pytest.raises(ToolError):
        update(
            r,
            {
                "cf_performance_impact": "high",
                "flags": [{k: v for k, v in REVIEW_FLAGS[0].items() if k != "new"}],
            },
        )


def test_component_refused_without_a_decided_move():
    refused(lambda: update(recorder(), {"component": "Layout"}))


def test_component_only_to_the_decided_move():
    refused(lambda: update(recorder(move_to="Layout"), {"component": "Graphics"}))
    update(
        recorder(move_to="Layout"),
        {"cf_performance_impact": "low", "component": "Layout"},
    )


def test_comment_only_allows_the_move_and_nothing_else():
    update(recorder("comment_only", "Layout"), {"component": "Layout"})
    refused(
        lambda: update(
            recorder("comment_only", "Layout"),
            {"component": "Layout", "cf_performance_impact": "low"},
        )
    )


# --- the [perf-reproduce] whiteboard tag ------------------------------------- #


def test_the_tag_is_appended_to_the_whiteboard():
    update(recorder(whiteboard="[qf:p1]"), {"whiteboard": "[qf:p1] [perf-reproduce]"})


def test_a_rated_bug_may_gain_only_the_tag():
    r = recorder("comment_only")
    update(r, {"whiteboard": "[perf-reproduce]"})
    refused(
        lambda: update(
            recorder("comment_only"),
            {"whiteboard": "[perf-reproduce]", "cf_performance_impact": "low"},
        )
    )


@pytest.mark.parametrize(
    "value",
    ["[perf-reproduce]", "[something-else]", "[qf:p1]", ""],
)
def test_the_whiteboard_cannot_be_replaced_or_cleared(value):
    refused(lambda: update(recorder(whiteboard="[qf:p1]"), {"whiteboard": value}))


def test_an_already_tagged_whiteboard_is_not_rewritten():
    refused(
        lambda: update(
            recorder(whiteboard="[perf-reproduce]"), {"whiteboard": "[perf-reproduce]"}
        )
    )
