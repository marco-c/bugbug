from types import SimpleNamespace

import pytest
from hackbot_agents.test_repair import __main__ as main_module
from hackbot_agents.test_repair.__main__ import _checkout_pin, _record_backout
from hackbot_agents.test_repair.agent import TestRepairResult
from hackbot_agents.test_repair.resolve import (
    CommitRange,
    FailingGroup,
    Investigation,
)
from hackbot_runtime.actions.recorder import ActionsRecorder


@pytest.fixture(autouse=True)
def _single_commit_push(monkeypatch):
    monkeypatch.setattr(main_module, "push_commits", lambda project, commit: [commit])


def _investigation(**kwargs):
    defaults = dict(
        project="autoland",
        hg_revision="hgrev",
        harness="mochitest",
        platform="linux1804-64-qr/opt",
        failing_groups=[],
        commit_range=CommitRange(head="headsha", span=3),
    )
    return Investigation(**{**defaults, **kwargs})


def test_checkout_pin_returns_ref_and_depth():
    ref, depth = _checkout_pin(_investigation())
    assert ref == "headsha"
    # Depth spans the 3 commits in the range plus the base's parent.
    assert depth == 4


def test_result_model_serializes_findings():
    result = TestRepairResult(
        num_turns=5,
        total_cost_usd=0.42,
        classification="regression",
        recommendation="backout",
        culprit_commit="deadbeef",
        confidence=0.8,
        summary="broke test",
        analysis="the diff removed a null check",
    )
    findings = result.model_dump()
    assert findings["classification"] == "regression"
    assert findings["recommendation"] == "backout"
    assert findings["culprit_commit"] == "deadbeef"


def test_intermittent_result_defaults():
    result = TestRepairResult(
        num_turns=2,
        classification="intermittent",
        recommendation="do_not_backout",
    )
    assert result.culprit_commit is None


def _verdict(**kwargs):
    defaults = dict(
        num_turns=1,
        classification="regression",
        recommendation="backout",
        culprit_commit="c" * 40,
        summary="broke test",
    )
    return TestRepairResult(**{**defaults, **kwargs})


def test_a_backout_verdict_proposes_a_backout_on_autoland():
    ctx = SimpleNamespace(actions=ActionsRecorder())
    _record_backout(ctx, _verdict(), _investigation())

    assert ctx.actions.actions == [
        {
            "type": "repo.backout",
            "params": {
                "repo_name": "firefox-autoland",
                "commits": ["c" * 40],
                "failed_task_type": "mochitest",
            },
            "reasoning": "broke test",
        }
    ]


def test_a_backout_covers_the_whole_push_of_the_culprit(monkeypatch):
    push = ["d" * 40, "c" * 40, "b" * 40]
    monkeypatch.setattr(
        main_module,
        "push_commits",
        lambda project, commit: (
            push if (project, commit) == ("autoland", "c" * 40) else []
        ),
    )
    ctx = SimpleNamespace(actions=ActionsRecorder())
    _record_backout(ctx, _verdict(), _investigation())

    assert ctx.actions.actions[0]["params"]["commits"] == push


@pytest.mark.parametrize(
    ("tests", "failed_test_path"),
    [
        (["dom/test/browser_a.js", "dom/test/browser_b.js"], "dom/test/browser_a.js"),
        ([], "dom/test/browser.toml"),
        (
            ["layout/reftests/a.svg == layout/reftests/pass.svg"],
            "layout/reftests/a.svg",
        ),
    ],
)
def test_a_backout_names_the_failing_test(tests, failed_test_path):
    ctx = SimpleNamespace(actions=ActionsRecorder())
    groups = [FailingGroup(group="dom/test/browser.toml", tests=tests)]
    _record_backout(ctx, _verdict(), _investigation(failing_groups=groups))

    assert ctx.actions.actions[0]["params"]["failed_test_path"] == failed_test_path


@pytest.mark.parametrize(
    "test",
    [
        "/css/foo.html?include=bar",
        "/dom/x.any.html#1",
        "./dom/test/browser_a.js",
        "dom/../etc/passwd",
        "dom/test/",
    ],
)
def test_a_test_path_lando_would_reject_is_left_out(test):
    ctx = SimpleNamespace(actions=ActionsRecorder())
    groups = [FailingGroup(group="dom/test/browser.toml", tests=[test])]
    _record_backout(ctx, _verdict(), _investigation(failing_groups=groups))

    params = ctx.actions.actions[0]["params"]
    assert params["failed_task_type"] == "mochitest"
    assert "failed_test_path" not in params


def test_a_task_type_lando_would_reject_leaves_out_both_fields():
    ctx = SimpleNamespace(actions=ActionsRecorder())
    groups = [FailingGroup(group="g", tests=["dom/test/browser_a.js"])]
    _record_backout(
        ctx,
        _verdict(),
        _investigation(harness="mochitest\nBug 1", failing_groups=groups),
    )

    params = ctx.actions.actions[0]["params"]
    assert "failed_task_type" not in params
    assert "failed_test_path" not in params


@pytest.mark.parametrize(
    ("result", "project"),
    [
        (_verdict(recommendation="do_not_backout"), "autoland"),
        (_verdict(recommendation="rerun"), "autoland"),
        (_verdict(), "mozilla-central"),
    ],
)
def test_no_backout_is_proposed_otherwise(result, project):
    ctx = SimpleNamespace(actions=ActionsRecorder())
    _record_backout(ctx, result, _investigation(project=project))

    assert ctx.actions.actions == []
