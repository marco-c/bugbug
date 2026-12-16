import asyncio
from unittest import mock

import pytest
from autowebcompat_tools.inputs import BugDataInput, BugIdInput
from autowebcompat_tools.task import RunTracker, TaskConfig
from hackbot_agents.autowebcompat_etp import agent, bug_actions, bugzilla_actions
from hackbot_agents.autowebcompat_etp.result import EtpInvestigationResult
from hackbot_runtime import ActionsRecorder
from PIL import Image


def make_result():
    return EtpInvestigationResult(
        summary="",
        failure_reason=None,
        broken_in_baseline=False,
        broken_in_target=True,
        broken_without_lists=None,
        culprit_prefs=[],
        blocked_resources=[],
        proposed_exceptions=[
            {
                "category": "baseline",
                "urlPattern": "*://cdn.example/*",
                "topLevelUrlPattern": "*://site.example/*",
                "classifierFeatures": ["tracking-protection"],
                "rationale": "",
            }
        ],
        exception_verified=True,
        severity="S3",
        priority="P3",
        steps="",
    )


BUG = {
    "whiteboard": "[old]",
    "cf_user_story": "",
    "severity": "--",
    "priority": "P1",
    "creator": "reporter@example.com",
}
RECORD = {"urlPattern": "*://cdn.example/*", "bugIds": ["1"], "category": "baseline"}


def result(**fields):
    return {
        "summary": "The site is unstyled in Strict ETP.",
        "failure_reason": None,
        "broken_in_baseline": False,
        "broken_in_target": True,
        "exception_verified": True,
        "etp": "strict",
        "filter_lists": [],
        "severity": "S2",
        "priority": "P2",
        "whiteboard_tags": ["[privacy-team:diagnosed]", "[exception-baseline]"],
        "user_story_lines": ["trackers-blocked:cdn.example"],
        "exception_records": [RECORD],
        "blocked_trackers": {"baseline": 1, "target": 3},
    } | fields


# --- default field changes ---------------------------------------------------


def test_default_update_adds_tags_and_unset_triage():
    assert bug_actions.default_update(result(), BUG) == {
        "severity": "S2",
        "whiteboard": "[old][privacy-team:diagnosed][exception-baseline]",
        "cf_user_story": "trackers-blocked:cdn.example",
    }


def test_default_update_closes_and_needinfos_when_not_reproducible():
    changes = bug_actions.default_update(
        result(failure_reason="not_reproducible", exception_records=[]), BUG
    )
    assert changes["status"] == "RESOLVED"
    assert changes["resolution"] == "WORKSFORME"
    assert changes["flags"] == [
        {"name": "needinfo", "status": "?", "requestee": "reporter@example.com"}
    ]


def test_default_update_skips_needinfo_when_exception_tags_are_added():
    changes = bug_actions.default_update(result(failure_reason="not_reproducible"), BUG)
    assert "flags" not in changes
    assert changes["resolution"] == "WORKSFORME"


def test_default_update_leaves_out_opt_in_exception_tags():
    changes = bug_actions.default_update(result(failure_reason="anti_adblock"), BUG)
    assert changes == {"severity": "S2"}


def test_default_update_does_not_close_open_outcomes():
    changes = bug_actions.default_update(result(failure_reason="not_etp"), BUG)
    assert "status" not in changes


# --- recorded actions --------------------------------------------------------


def screenshot(path, color):
    Image.new("RGB", (40, 30), color).save(path)
    return path


def test_record_bug_actions(tmp_path):
    recorder = ActionsRecorder(artifacts_dir=tmp_path / "artifacts")
    screenshots = {
        "baseline": screenshot(tmp_path / "baseline.png", "white"),
        "target": screenshot(tmp_path / "target.png", "red"),
    }
    asyncio.run(
        bugzilla_actions.record_bug_actions(recorder, 1, result(), screenshots, BUG)
    )

    update, comment, attachment = recorder.list_actions()
    assert update["type"] == "bugzilla.update_bug"
    assert update["params"] == {
        "bug_id": 1,
        "changes": bug_actions.default_update(result(), BUG),
    }
    assert comment["type"] == "bugzilla.add_comment"
    assert comment["params"]["text"].startswith(bug_actions.draft_comment(result()))
    assert attachment["type"] == "bugzilla.add_attachment"
    assert attachment["params"] | {"size_bytes": 0} == {
        "bug_id": 1,
        "file_name": "baseline-target.png",
        "summary": (
            "Screenshots: Standard ETP, 1 blocked tracker / "
            "Strict ETP (broken), 3 blocked trackers"
        ),
        "content_type": "image/png",
        "is_patch": False,
        "size_bytes": 0,
    }
    (uploaded,) = attachment["attachments"]
    image = Image.open(tmp_path / "artifacts" / uploaded["uploaded_key"])
    assert image.width > 80


def test_record_bug_actions_without_the_bug_or_screenshots(tmp_path):
    recorder = ActionsRecorder(artifacts_dir=tmp_path)
    asyncio.run(bugzilla_actions.record_bug_actions(recorder, 1, result(), {}, None))
    assert [a["type"] for a in recorder.list_actions()] == ["bugzilla.add_comment"]


def test_fetch_bug_returns_none_when_unreadable(monkeypatch):
    monkeypatch.setattr(
        bugzilla_actions.requests,
        "get",
        mock.Mock(side_effect=bugzilla_actions.requests.ConnectionError),
    )
    assert bugzilla_actions.fetch_bug(1) is None


# --- the run -----------------------------------------------------------------


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "Environment", mock.MagicMock())
    monkeypatch.setattr(agent, "install_firefox", lambda channel: tmp_path)
    monkeypatch.setattr(agent, "firefox_build", lambda path: ("164.0a1", "1"))
    monkeypatch.setattr(agent, "build_firefox_devtools_server", mock.Mock())
    monkeypatch.setattr(agent, "build_exceptions_server", mock.Mock())
    monkeypatch.setattr(agent, "build_tracker_lists_server", mock.Mock())
    monkeypatch.setattr(agent, "build_shims_server", mock.Mock())
    monkeypatch.setattr(agent, "find_existing_exceptions", lambda records: [])
    monkeypatch.setattr(agent, "fetch_bug", lambda bug_id: dict(BUG))
    monkeypatch.setattr(
        agent.EtpInvestigation, "run", mock.AsyncMock(return_value=make_result())
    )

    def run(input_data, recorder):
        return asyncio.run(
            agent.run_autowebcompat_etp(
                TaskConfig(headless=True),
                RunTracker(),
                input_data,
                {},
                mock.Mock(),
                etp="strict",
                run_preflight=False,
                recorder=recorder,
            )
        )

    return run


def test_run_records_bug_actions(tmp_path, fake_run):
    recorder = ActionsRecorder(artifacts_dir=tmp_path)
    fake_run(BugIdInput(bug_id=1), recorder)
    assert [a["type"] for a in recorder.list_actions()] == [
        "bugzilla.update_bug",
        "bugzilla.add_comment",
    ]


def test_run_on_pasted_report_text_records_nothing(tmp_path, fake_run):
    recorder = ActionsRecorder(artifacts_dir=tmp_path)
    fake_run(BugDataInput(bug_data="https://site.example/ is broken"), recorder)
    assert recorder.list_actions() == []
