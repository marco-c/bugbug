"""Firefox QA test-plan generator and executor."""

import logging
from datetime import UTC, datetime
from pathlib import Path

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    McpServerConfig,
    ResultMessage,
)
from hackbot_runtime import ActionsRecorder, AgentError, HackbotAgentResult
from hackbot_runtime.actions import ACTIONS_SERVER_NAME, ActionHook
from hackbot_runtime.actions.claude_sdk import actions_server_for, actions_to_tool_names
from hackbot_runtime.actions.testrail import ACTION_TYPE as TESTRAIL_SUBMIT_TEST_PLAN
from hackbot_runtime.claude import Reporter

from .config import DEVTOOLS_TOOLS, ENABLED_ACTION_TYPES
from .devtools_mcp import build_devtools_server

HERE = Path(__file__).resolve().parent

logger = logging.getLogger("test-plan-generator")


class TestPlanGeneratorResult(HackbotAgentResult):
    result: str | None = None


_CHANNEL_NAMES = {"nightly": "Nightly", "beta": "Beta", "esr": "ESR"}


def build_label(build: dict[str, str | None]) -> str:
    channel = _CHANNEL_NAMES.get(str(build["channel"]))
    # Release builds are just "Firefox <version>".
    name = f"Firefox {channel}" if channel else "Firefox"
    return f"{name} {build['version']}"


def build_lines(build: dict[str, str | None]) -> str:
    lines = [f"Tested on {build_label(build)}"]
    if build.get("build_id"):
        lines.append(f"Build ID: {build['build_id']}")
    if build.get("revision"):
        revision = build["revision"]
        if build.get("repository"):
            revision = f"{build['repository']}/rev/{revision}"
        lines.append(f"Revision: {revision}")
    return "\n".join(lines)


def add_build(build: dict[str, str | None]) -> ActionHook:
    """Hook adding the tested build to the TestRail action and its run."""

    def hook(action: dict) -> None:
        params = action["params"]
        summary = params.get("summary")
        params["build"] = build
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        params["run_name"] = f"[Hackbot] Run Results - {build_label(build)} - {stamp}"
        params["run_description"] = build_lines(build) + (
            f"\n\n{summary}" if summary else ""
        )

    return hook


def load_system_prompt() -> str:
    return (HERE / "prompts" / "system.md").read_text()


def build_user_prompt(
    feature_name: str, feature_description: str, test_scope: str
) -> str:
    return (
        "Generate and run a Firefox QA test plan from these inputs.\n\n"
        f"Feature name:\n{feature_name}\n\n"
        f"Feature description:\n{feature_description}\n\n"
        f"Test scope:\n{test_scope}\n\n"
        "Use the provided feature name as the TestRail action feature. "
        "Keep all generated test cases within the provided test scope.\n\n"
        "Follow the required workflow exactly: before execution, generate no more than 30 "
        "test cases to cover all distinct behaviors, meaningful variations, and "
        "negative scenarios. Run the cases in order, stop each case after its first "
        "failed step, and record exactly one TestRail test plan action."
    )


async def run_test_plan_generator(
    *,
    feature_name: str,
    feature_description: str,
    test_scope: str,
    model: str | None = None,
    max_turns: int | None = None,
    effort: str | None = None,
    firefox_path: str | None = None,
    build: dict[str, str | None] | None = None,
    verbose: bool = False,
    log: Path | None = None,
    actions_recorder: ActionsRecorder | None = None,
) -> TestPlanGeneratorResult:
    """Generate and run a Firefox QA test plan for one feature."""
    subject = feature_name
    logger.info("generating Firefox QA test plan for %s", subject)

    devtools_server = build_devtools_server(
        firefox_path=Path(firefox_path) if firefox_path else None,
        headless=True,
        enable_script=True,
    )

    actions_recorder, actions_server = actions_server_for(
        actions_recorder, types=ENABLED_ACTION_TYPES
    )
    enabled_action_tools = actions_to_tool_names(ENABLED_ACTION_TYPES)
    if build:
        actions_recorder.add_hook(TESTRAIL_SUBMIT_TEST_PLAN, add_build(build))

    mcp_servers: dict[str, McpServerConfig] = {
        "firefox-devtools": devtools_server,
        ACTIONS_SERVER_NAME: actions_server,
    }

    options = ClaudeAgentOptions(
        system_prompt=load_system_prompt(),
        mcp_servers=mcp_servers,
        permission_mode="bypassPermissions",
        allowed_tools=[
            *DEVTOOLS_TOOLS,
            *enabled_action_tools,
        ],
        model=model,
        max_turns=max_turns,
        **({"effort": effort} if effort else {}),
        setting_sources=[],
        max_buffer_size=10 * 1024 * 1024,
    )

    result_msg: ResultMessage | None = None
    with Reporter(verbose=verbose, log_path=log) as reporter:
        reporter.header(subject)
        async with ClaudeSDKClient(options=options) as client:
            await client.query(
                build_user_prompt(feature_name, feature_description, test_scope)
            )
            async for msg in client.receive_response():
                reporter.message(msg)
                if isinstance(msg, ResultMessage):
                    result_msg = msg

    if result_msg is None:
        raise AgentError(f"{subject}: agent produced no result message")
    if result_msg.is_error:
        raise AgentError(
            f"{subject} test-plan generation failed: "
            f"{result_msg.result or result_msg.subtype}"
        )
    if not any(
        action["type"] == TESTRAIL_SUBMIT_TEST_PLAN
        for action in actions_recorder.actions
    ):
        raise AgentError(
            f"{subject}: agent finished without recording a TestRail test plan action"
        )

    return TestPlanGeneratorResult(
        result=result_msg.result,
        num_turns=result_msg.num_turns,
        total_cost_usd=result_msg.total_cost_usd,
    )
