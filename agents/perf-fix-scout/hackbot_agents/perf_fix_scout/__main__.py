from hackbot_runtime import HackbotContext, run_async
from pydantic_settings import BaseSettings, SettingsConfigDict

from .agent import PerfFixScoutResult, run_perf_fix_scout

DEFAULT_MODEL = "claude-opus-5-5"
# Enough to read the bug and look up the code it names; a bug that needs more
# digging than this is not a simple one.
DEFAULT_MAX_TURNS = 30


class AgentInputs(BaseSettings):
    bug_id: int
    broker_url: str
    model: str = DEFAULT_MODEL
    max_turns: int = DEFAULT_MAX_TURNS
    effort: str | None = None

    model_config = SettingsConfigDict(extra="ignore")

    @property
    def bugzilla_mcp_url(self) -> str:
        return f"{self.broker_url.rstrip('/')}/mcp"


async def main(ctx: HackbotContext) -> PerfFixScoutResult:
    inputs = AgentInputs()
    return await run_perf_fix_scout(
        bugzilla_mcp_server={"type": "http", "url": inputs.bugzilla_mcp_url},
        bug=inputs.bug_id,
        actions_recorder=ctx.actions,
        model=inputs.model,
        max_turns=inputs.max_turns,
        effort=inputs.effort,
        log=ctx.log_path,
        verbose=True,
    )


if __name__ == "__main__":
    run_async(main)
