import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from hackbot_agents.perf_fix_scout.__main__ import AgentInputs
from hackbot_agents.perf_fix_scout.agent import (
    Verdict,
    parse_bug,
    render_bug,
    run_perf_fix_scout,
)
from hackbot_runtime import ActionsRecorder, AgentError

AGENT_DIR = Path(__file__).resolve().parents[1]
SERVER = {"type": "http", "url": "http://broker/mcp"}


def _bug(**over):
    return {"id": 1, "summary": "Typo in the raptor docs", "resolution": "", **over}


async def _run(bug, capable):
    """Run the agent on `bug` with a model that answers `capable`.

    Returns the result, the recorded actions, and how often the model was asked.
    """
    judged = []

    async def fetch_bug(server, bug_id):
        return bug

    async def judge(bug_fields, **kwargs):
        judged.append(bug_fields)
        return (
            Verdict(capable=capable, reasoning="Change foo.py."),
            SimpleNamespace(num_turns=3, total_cost_usd=0.1),
        )

    recorder = ActionsRecorder()
    result = await run_perf_fix_scout(
        bugzilla_mcp_server=SERVER,
        bug=bug["id"],
        actions_recorder=recorder,
        fetch_bug=fetch_bug,
        judge=judge,
    )
    return result, recorder.actions, len(judged)


async def test_capable_bug_is_handed_to_bug_fix_with_the_analysis_on_the_bug():
    result, actions, judged = await _run(_bug(), capable=True)

    assert judged == 1
    assert result.capable is True
    assert result.auto_apply is True
    # The comment first: it has to be on the bug before bug-fix starts reading.
    comment, start = actions
    assert comment["type"] == "bugzilla.add_comment"
    assert comment["params"]["bug_id"] == 1
    assert "Change foo.py." in comment["params"]["text"]
    assert (start["type"], start["params"]) == (
        "agents.start_run",
        {"agent": "bug-fix", "bug_id": 1},
    )


async def test_not_capable_bug_is_left_alone():
    result, actions, judged = await _run(_bug(), capable=False)

    assert judged == 1
    assert result.capable is False
    assert result.reasoning == "Change foo.py."
    assert result.auto_apply is False
    assert actions == []


@pytest.mark.parametrize(
    ("bug", "reason"),
    [
        (_bug(resolution="FIXED"), "resolved"),
        # A pending needinfo for hackbot: a bug-fix run is already on its way.
        (
            _bug(
                flags=[
                    {"name": "needinfo", "requestee": "someone@mozilla.com"},
                    {"name": "needinfo", "requestee": "hackbot@mozilla.tld"},
                ]
            ),
            "needinfo",
        ),
        # A hackbot run has already been on the bug.
        (
            _bug(comments=[{"creator": "hackbot@mozilla.tld", "text": "Patch."}]),
            "commented",
        ),
        # A yes verdict ends in a public patch, so security bugs never get one.
        (_bug(keywords=["sec-high"]), "security"),
        (_bug(groups=["core-security"]), "security"),
        # Someone has already written the fix. Bugzilla sends the flags as ints,
        # and leaves `is_patch` unset on a Phabricator revision.
        (
            _bug(
                attachments=[
                    {
                        "content_type": "text/x-phabricator-request",
                        "is_obsolete": 0,
                        "is_patch": 0,
                    }
                ]
            ),
            "patch attached",
        ),
        (
            _bug(
                attachments=[
                    {"content_type": "text/plain", "is_obsolete": 0, "is_patch": 1}
                ]
            ),
            "patch attached",
        ),
    ],
)
async def test_bug_is_skipped_without_asking_the_model(bug, reason):
    result, actions, judged = await _run(bug, capable=True)

    assert judged == 0
    assert reason in result.skip_reason
    assert result.auto_apply is False
    assert actions == []


@pytest.mark.parametrize(
    "bug",
    [
        _bug(flags=[{"name": "needinfo", "requestee": "someone@mozilla.com"}]),
        # An abandoned revision and a screenshot are not a fix in progress.
        _bug(
            attachments=[
                {
                    "content_type": "text/x-phabricator-request",
                    "is_obsolete": 1,
                    "is_patch": 0,
                },
                {"content_type": "image/png", "is_obsolete": 0, "is_patch": 0},
            ]
        ),
        _bug(keywords=["perf-alert", "regression"]),
    ],
)
async def test_bug_that_only_looks_like_a_skip_is_judged(bug):
    result, actions, judged = await _run(bug, capable=True)

    assert judged == 1
    assert result.skip_reason is None
    assert len(actions) == 2


def test_bug_without_its_comments_is_not_judged():
    # `get_bugs` reports a failed comment lookup without failing the request.
    payload = {"bugs": [_bug()], "comments_error": {"message": "timeout"}}

    with pytest.raises(AgentError, match="comments could not be loaded"):
        parse_bug(payload, 1)

    assert parse_bug({"bugs": [_bug()]}, 1) == _bug()
    with pytest.raises(AgentError, match="not found"):
        parse_bug({"bugs": []}, 1)


def test_render_bug_includes_the_comments():
    text = render_bug(
        _bug(comments=[{"count": 0, "creator": "a@b.c", "text": "It says 'teh'."}])
    )

    assert "Bug 1: Typo in the raptor docs" in text
    assert "It says 'teh'." in text


def test_broker_serves_only_the_tools_the_agent_reads_with():
    from agent_tools import bugzilla
    from hackbot_agents.perf_fix_scout import broker
    from hackbot_agents.perf_fix_scout.agent import ALLOWED_TOOLS
    from hackbot_agents.perf_fix_scout.config import BUGZILLA_TOOLS

    app = broker.build_app(
        broker.BrokerInputs(
            bugzilla_api_url="https://bugzilla.example.com/rest",
            bugzilla_api_key="a" * 40,
        )
    )
    assert [route.path for route in app.routes] == ["/mcp"]
    # Each name is a real tool: a misspelt one would silently not be served.
    assert set(BUGZILLA_TOOLS) <= {tool.name for tool in bugzilla.TOOLS}
    # `download_attachment` writes files next to the API key; nothing needs it.
    assert "download_attachment" not in BUGZILLA_TOOLS
    assert {f"mcp__bugzilla__{name}" for name in BUGZILLA_TOOLS} <= set(ALLOWED_TOOLS)


def test_every_agent_input_is_passed_through_by_compose():
    # Docker drops any variable compose.yml does not list.
    compose = (AGENT_DIR / "compose.yml").read_text()
    for name in AgentInputs.model_fields:
        assert re.search(rf"^\s*- {name.upper()}\b", compose, re.MULTILINE), name


def test_every_module_the_dockerfile_runs_exists():
    dockerfile = (AGENT_DIR / "Dockerfile").read_text()
    modules = re.findall(r'CMD \["python", "-m", "([\w.]+)"\]', dockerfile)
    assert len(modules) == 2
    for module in modules:
        assert importlib.util.find_spec(module) is not None, module
