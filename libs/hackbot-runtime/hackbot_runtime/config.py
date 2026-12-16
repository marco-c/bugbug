"""Declarative agent configuration loaded from ``hackbot.toml``.

Captures the capability declarations that are intrinsic to an agent (which
source repo it operates on, whether it needs a Firefox build, which model
providers it calls) so the runtime can prepare them on the agent's behalf.
Per-run inputs and secrets are NOT here — they arrive via environment variables.
"""

import tomllib
from functools import cached_property
from importlib import metadata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class SourceConfig(BaseModel):
    """The source repository an agent operates on (see ``ensure_source_repo``)."""

    repo_url: str
    # Where the checkout lands. The env var SOURCE_REPO overrides this at runtime
    # (the orchestrator points it at the task-local workspace).
    checkout_path: Path = Path("/workspace/source")
    # Optional commit/branch/tag to check out instead of remote HEAD. The env var
    # SOURCE_REF overrides this at runtime (per-run inputs like a failure commit).
    ref: str | None = None


class FirefoxConfig(BaseModel):
    """Firefox build the agent needs (paths derived from the source checkout)."""

    enabled: bool = True
    # Object directory name under the source root; matches the agent-tools
    # FirefoxContext default.
    objdir: str = "objdir-ff-asan"


class TracingConfig(BaseModel):
    """``[tracing]``: where the agent's traces go."""

    # Weave project, ``project`` or ``entity/project``; ``WEAVE_PROJECT`` overrides it.
    weave_project: str | None = None


class RunnerConfig(BaseModel):
    """A ``[[deploy.runner]]`` entry: only whether it runs a broker."""

    broker: dict | None = None


class DeployConfig(BaseModel):
    """``[deploy]``: the runtime reads only which runners have a broker."""

    runner: list[RunnerConfig]


class LLMProviderConfig(BaseModel):
    """A model provider the agent uses, declared as a ``[[llm_provider]]`` entry.

    The runtime logs in to each declared provider before the agent runs.
    Per-provider settings go here later.
    """

    name: Literal["anthropic", "openai"]


class HackbotConfig(BaseModel):
    """Parsed ``hackbot.toml``. Every table but ``[deploy]`` is optional.

    An agent that does not operate on a repo omits ``[source]``; one that does
    not need Firefox omits ``[firefox]``; one that calls only Anthropic omits
    ``[[llm_provider]]``. A missing file yields an empty config.
    """

    source: SourceConfig | None = None
    firefox: FirefoxConfig | None = None
    tracing: TracingConfig = TracingConfig()
    deploy: DeployConfig
    # Declaring any provider replaces the Anthropic default.
    llm_provider: list[LLMProviderConfig] = [LLMProviderConfig(name="anthropic")]
    # Set by the runtime from the entry point, not read from the toml.
    agent_name: str | None = None

    @classmethod
    def empty(cls) -> HackbotConfig:
        """The config of an agent without a ``hackbot.toml``."""
        return cls(deploy=DeployConfig(runner=[]))

    @property
    def has_broker(self) -> bool:
        return any(runner.broker is not None for runner in self.deploy.runner)

    @cached_property
    def agent_version(self) -> str | None:
        """The version in the agent's pyproject.toml, or None when it isn't installed."""
        if self.agent_name is None:
            return None
        try:
            return metadata.version(f"hackbot-agent-{self.agent_name}")
        except metadata.PackageNotFoundError:
            return None


def load_config(path: Path) -> HackbotConfig:
    """Load and validate ``hackbot.toml`` at ``path``.

    Strict: the file must exist. The "agent declares no capabilities" fallback is
    handled by discovery (``_resolve_config`` returns an empty
    :class:`HackbotConfig` when no toml is found), which never passes a missing
    path here.
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file {path} does not exist")

    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return HackbotConfig.model_validate(data)
