"""The ``[build]`` table: internal repositories an agent image fetches at build time.

Some agents bake in content from a private GitHub repository, at a pinned commit:

    [[build.github]]
    repository = "mozilla/internal-aidev-plugins"
    rev = "<commit>"

This module defines the table and reads it. ``hackbot-deploy check-build``,
run by pre-commit, checks every agent's.
"""

import tomllib
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# org/name, each with at least one character that isn't a dot: the name becomes
# a directory when the repository is fetched, and "." or ".." would escape it.
_PART = r"[A-Za-z0-9_.-]*[A-Za-z0-9_-][A-Za-z0-9_.-]*"
Repository = Annotated[str, Field(pattern=rf"^{_PART}/{_PART}$")]


class BuildTokensError(Exception):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GitHubDependency(_Strict):
    repository: Repository
    # A full commit: a branch or tag would make the image depend on when it was
    # built.
    rev: str = Field(pattern=r"^[0-9a-f]{40}$")


class BuildConfig(_Strict):
    # One for now: an image gets one token, and the connection issues read
    # tokens per linked repository. A second needs checking that one token
    # covers both.
    github: list[GitHubDependency] = Field(default_factory=list, max_length=1)


def load(path: Path) -> BuildConfig:
    """The ``[build]`` table of one ``hackbot.toml``; empty without one."""
    with path.open("rb") as fh:
        try:
            data = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise BuildTokensError(f"{path}: not valid TOML: {exc}") from exc
    try:
        return BuildConfig.model_validate(data.get("build", {}))
    except ValidationError as exc:
        raise BuildTokensError(f"{path}: invalid [build] table\n{exc}") from exc
