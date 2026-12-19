from hackbot_runtime import HackbotContext, run_async
from pydantic_settings import BaseSettings, SettingsConfigDict

from .agent import TestPlanGeneratorResult, run_test_plan_generator
from .firefox_install import Channel, install_firefox


class AgentInputs(BaseSettings):
    feature_name: str
    feature_description: str
    test_scope: str
    channel: Channel = "nightly"
    model: str | None = None
    max_turns: int | None = None
    effort: str | None = None

    model_config = SettingsConfigDict(extra="ignore")


async def main(ctx: HackbotContext) -> TestPlanGeneratorResult:
    inputs = AgentInputs()

    firefox = install_firefox(inputs.channel)

    result = await run_test_plan_generator(
        feature_name=inputs.feature_name,
        feature_description=inputs.feature_description,
        test_scope=inputs.test_scope,
        model=inputs.model,
        max_turns=inputs.max_turns,
        effort=inputs.effort,
        firefox_path=str(firefox.binary),
        build=firefox.build,
        log=ctx.log_path,
        verbose=True,
        actions_recorder=ctx.actions,
    )
    return result


if __name__ == "__main__":
    run_async(main)
