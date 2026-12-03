"""The ``[build]`` table: internal repositories an agent image fetches at build time.

Some agents bake in content from a private GitHub repository (perf-triage: the
`perf` plugin from mozilla/internal-aidev-plugins). The Dockerfile fetches it
at the commit the table pins, with one BuildKit secret, ``github_token``:

    [[build.github]]
    repository = "mozilla/internal-aidev-plugins"
    rev = "<commit>"

Locally that secret is the developer's own GITHUB_TOKEN (the agent's
compose.yml). In Cloud Build, the Tokens step (``build-tokens``) gets a
short-lived read token from the build's GitHub connection for each planned
agent with a ``[build]`` table, asked for with the build's own credentials, so
no GitHub credential of ours is ever in the build; the Build step passes it on.
Each repository must be linked to the connection under its name
(webservices-infra, ``local.build_github_repositories``).

The tokens last an hour and are all asked for before the Build step, which is
enough while builds release a handful of agents.
"""

import os
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import google.auth
from google.auth.transport.requests import AuthorizedSession
from pydantic import BaseModel, ConfigDict, Field, ValidationError

CLOUD_BUILD_API = "https://cloudbuild.googleapis.com/v2"

# org/name, each with at least one character that isn't a dot: the name becomes
# a directory (fetch_repos.py), and "." or ".." would escape it.
_PART = r"[A-Za-z0-9_.-]*[A-Za-z0-9_-][A-Za-z0-9_.-]*"
Repository = Annotated[str, Field(pattern=rf"^{_PART}/{_PART}$")]

# Takes a repository (org/name), returns a token that can read it.
TokenSource = Callable[[str], str]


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


def cloud_build_token(project: str, location: str, connection: str) -> TokenSource:
    """Read tokens from the build's GitHub connection, for linked repositories.

    Without the build's credentials nothing gets built or deployed anyway, so
    they are loaded up front and a failure stops the step.
    """
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    session = AuthorizedSession(credentials)

    def token(repository: str) -> str:
        name = repository.split("/", 1)[1]
        linked = (
            f"projects/{project}/locations/{location}"
            f"/connections/{connection}/repositories/{name}"
        )
        resp = session.post(
            f"{CLOUD_BUILD_API}/{linked}:accessReadToken", json={}, timeout=30
        )
        if not resp.ok:
            raise BuildTokensError(
                f"no read token for {linked} (HTTP {resp.status_code}); is it linked?"
            )
        return resp.json()["token"]

    return token


def write_tokens(
    configs: dict[str, BuildConfig], output: Path, token: TokenSource
) -> list[str]:
    """Write ``<output>/<agent>`` for each agent (agents/<name>) with a ``[build]`` table.

    Returns the agents that got no token: they fail to build, and the release
    reports them, without stopping the rest.
    """
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    failed = []
    for agent, config in configs.items():
        if not config.github:
            continue
        repository = config.github[0].repository
        # Any failure costs only this agent. None of them can carry a token:
        # they all happen before there is one.
        try:
            value = token(repository)
        except Exception as exc:
            print(f"{agent}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed.append(agent)
            continue
        path = output / Path(agent).name
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(value)
        print(f"{agent}: a read token for {repository}", file=sys.stderr)
    return failed
