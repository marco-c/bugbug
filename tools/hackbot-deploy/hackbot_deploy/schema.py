"""The ``[deploy]`` table of an agent's ``hackbot.toml``.

It describes the infrastructure an agent runs on: the secrets the agent reads,
and one or more *runners*, the places a run can execute. Each runner has its
own runtime, sizing, timeout, workspace disk and broker. A request picks a
runner by name (``inputs.runner``); without one it gets ``default``, which
every agent has.

Everything here is part of the agent's *shape*. Terraform applies it, and
changing any field changes the agent's ``config_hash``. A release records the
shape with the images built for it (deploy.py); while Terraform still reads
agents.json instead, a change goes through an infra PR first. The image is
deliberately absent: one build serves every runner.

There is no plain environment here. A constant belongs in the image (an ``ENV``
in its Dockerfile), and anything that differs per environment comes from the
variables Terraform gives every agent. Secrets are here because only
infrastructure can grant access to them.

Nothing is inherited or merged between runners: each one says everything about
itself, so Terraform can read a runner without looking anywhere else.
"""

import hashlib
import json
import re
from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
)

DEFAULT_RUNNER = "default"

_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_SECRET_NAME = re.compile(r"^[a-z][a-z0-9-]*$")
_SIZE = re.compile(r"^(\d+)(Mi|Gi)$")

# --- What a shape may hold ----------------------------------------------------
# Keep in step with agents.tf in mozilla/webservices-infra
# (hackbot/tf/modules/resources/agents.tf, local.agent_limits and the secret
# and reserved-variable lists next to it). Terraform checks the same limits on
# every record and fails the whole environment's plan on a bad one; checking
# them here makes a bad shape fail its own release instead.

MAX_RUNNERS = 4
MAX_TIMEOUT_SECONDS = 172800  # 48h
# Cloud Run's whole-CPU sizes; a broker takes the same.
CLOUD_RUN_CPUS = ("1", "2", "4", "6", "8")
MAX_MEMORY_MI = 32 * 1024
MAX_WORKSPACE_MI = 200 * 1024
BATCH_MACHINE_TYPES = ("n2-standard-4", "n2-standard-8", "n2-standard-16")

# The secrets a shape may hand each container. Agents and brokers run as the
# same account, which can read all of these; this split is what keeps the
# brokers' Bugzilla and Phabricator keys out of the model-driven agent
# container.
AGENT_CONTAINER_SECRETS = frozenset({"wandb-api-key"})
BROKER_CONTAINER_SECRETS = frozenset(
    {"bugzilla-unprivileged-api-key", "phabricator-unprivileged-api-key"}
)

# Variables Terraform sets on every agent or broker (locals.tf agent_env,
# agent_secret_env, broker_env and broker_secret_env, plus BROKER_URL, which
# the runner modules set), which a shape can't replace.
AGENT_RESERVED_ENV = frozenset(
    {
        "SOURCE_REPO",
        "WANDB_FEDERATION_AUDIENCE",
        "WEAVE_PROJECT",
        "ANTHROPIC_ORGANIZATION_ID",
        "ANTHROPIC_SERVICE_ACCOUNT_ID",
        "ANTHROPIC_FEDERATION_RULE_ID",
        "OPENAI_FEDERATION_RULE_ID",
        "OPENAI_IDENTITY_PROVIDER_ID",
        "OPENAI_SERVICE_ACCOUNT_ID",
        "OPENAI_WIF_AUDIENCE",
        "OTARI_ORGANIZATION_ID",
        "OTARI_FEDERATION_RULE_ID",
        "SENTRY_ENVIRONMENT",
        "SOURCE_SNAPSHOT_BUCKET",
        "CCACHE",
        "SCCACHE_GCS_BUCKET",
        "SCCACHE_GCS_RW_MODE",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS",
        "BROKER_URL",
    }
)
BROKER_RESERVED_ENV = frozenset(
    {
        "BUGZILLA_API_URL",
        "PHABRICATOR_URL",
        "SENTRY_ENVIRONMENT",
        "BUGZILLA_API_KEY",
        "PHABRICATOR_API_KEY",
    }
)

# ------------------------------------------------------------------------------


def _number_to_str(value: Any) -> Any:
    # `cpu = 6` reads naturally in TOML; Cloud Run wants the string "6".
    return (
        str(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else value
    )


def _check_cpu(cpu: str) -> str:
    if cpu not in CLOUD_RUN_CPUS:
        raise ValueError(f"cpu must be one of {', '.join(CLOUD_RUN_CPUS)}")
    return cpu


def _size_at_most(limit_mi: int) -> Callable[[str], str]:
    def check(size: str) -> str:
        match = _SIZE.fullmatch(size)
        mi = (
            int(match[1]) * (1024 if match[2] == "Gi" else 1) if match else limit_mi + 1
        )
        if mi > limit_mi:
            raise ValueError(f"must be <n>Mi or <n>Gi, at most {limit_mi}Mi")
        return size

    return check


# Whole CPUs only, as a string: `cpu = 6` reads naturally in TOML, and Cloud
# Run wants "6".
Cpu = Annotated[str, BeforeValidator(_number_to_str), AfterValidator(_check_cpu)]
Memory = Annotated[str, AfterValidator(_size_at_most(MAX_MEMORY_MI))]
WorkspaceSize = Annotated[str, AfterValidator(_size_at_most(MAX_WORKSPACE_MI))]
# Agent and runner names: lowercase words joined by single hyphens. Never "--",
# which joins the two in resource names (see resource_stem), so no agent and
# runner pair can name the same resource as another.
NAME_PATTERN = r"^[a-z](-?[a-z0-9])*$"
RunnerName = Annotated[str, Field(pattern=NAME_PATTERN, max_length=20)]
MachineType = Literal[BATCH_MACHINE_TYPES]  # type: ignore[valid-type]
Timeout = Annotated[int, Field(gt=0, le=MAX_TIMEOUT_SECONDS)]


# Keys an agents.json entry carries besides the shape itself.
_BOOKKEEPING = ("config_hash", "compatible")


def config_hash(name: str, entry: dict[str, Any]) -> str:
    """Hash an agent's shape.

    sha256 over the canonical JSON of the entry with the agent's name added and
    the bookkeeping keys removed: sorted keys, no whitespace, UTF-8, first 16
    hex characters. The name is included so one agent's image can never pass
    another agent's gate. webservices-infra documents this same algorithm, and
    the two must never drift.
    """
    body = {k: v for k, v in entry.items() if k not in _BOOKKEEPING}
    body["name"] = name
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def resource_stem(agent: str, runner: str) -> str:
    """What a runner's infrastructure is named after.

    ``default`` keeps the agent's own name, so existing resources (the Job
    ``hackbot-agent-<agent>``) don't move; any other runner adds its name
    after ``--`` (``hackbot-agent-bug-fix--android``). Neither name can hold
    ``--``, so ``bug-fix`` with runner ``android`` and an agent called
    ``bug-fix-android`` never meet.
    """
    return agent if runner == DEFAULT_RUNNER else f"{agent}--{runner}"


def _secret_env_check(
    allowed: frozenset[str], reserved: frozenset[str], container: str
) -> Callable[[dict[str, str]], dict[str, str]]:
    def check(secret_env: dict[str, str]) -> dict[str, str]:
        bad = [name for name in secret_env if not _ENV_NAME.match(name)]
        if bad:
            raise ValueError(f"not valid environment variable names: {', '.join(bad)}")
        bad = sorted(name for name in secret_env if name in reserved)
        if bad:
            raise ValueError(
                f"set by Terraform on every {container}, so a shape can't set them: {', '.join(bad)}"
            )
        bad = [s for s in secret_env.values() if not _SECRET_NAME.match(s)]
        if bad:
            raise ValueError(f"not valid Secret Manager secret names: {', '.join(bad)}")
        bad = sorted({s for s in secret_env.values() if s not in allowed})
        if bad:
            raise ValueError(
                f"the {container} container may only read {', '.join(sorted(allowed))}, "
                f"not {', '.join(bad)}"
            )
        return secret_env

    return check


_check_agent_secret_env = _secret_env_check(
    AGENT_CONTAINER_SECRETS, AGENT_RESERVED_ENV, "agent"
)
_check_broker_secret_env = _secret_env_check(
    BROKER_CONTAINER_SECRETS, BROKER_RESERVED_ENV, "broker"
)


class _Strict(BaseModel):
    # An unknown key is a typo, not an extension: a misspelt `memory_gb` must fail
    # loudly rather than quietly leave the agent on a default.
    model_config = ConfigDict(extra="forbid")


class Workspace(_Strict):
    """A disk-backed scratch volume mounted at ``/workspace``."""

    size: WorkspaceSize


class _Broker(_Strict):
    """The sidecar that holds the agent's credentials.

    The agent reaches it over localhost and never sees the keys. It is
    configured entirely at deploy time and receives no per-run overrides.
    """

    # Environment variable -> Secret Manager secret name. Names, never values.
    secret_env: dict[str, str] = Field(default_factory=dict)

    _validate_secret_env = field_validator("secret_env")(_check_broker_secret_env)

    def manifest_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        if self.secret_env:
            entry["secret_env"] = dict(sorted(self.secret_env.items()))
        return entry


class CloudRunBroker(_Broker):
    """A second container in the Job's task, sized on its own."""

    cpu: Cpu = "1"
    memory: Memory = "512Mi"

    def manifest_entry(self) -> dict[str, Any]:
        return {"cpu": self.cpu, "memory": self.memory, **super().manifest_entry()}


class CloudBatchBroker(_Broker):
    """A background runnable on the job's VM.

    Runnables share the VM's resources, so there is nothing to size.
    """


class _Runner(_Strict):
    name: RunnerName
    timeout_seconds: Timeout = 7200
    workspace: Workspace | None = None

    def _tail(self, broker: _Broker | None) -> dict[str, Any]:
        entry: dict[str, Any] = {"timeout_seconds": self.timeout_seconds}
        if self.workspace is not None:
            entry["workspace"] = {"size": self.workspace.size}
        if broker is not None:
            entry["broker"] = broker.manifest_entry()
        return entry


class CloudRunJobRunner(_Runner):
    """A Cloud Run Job: one task, its containers sized one by one."""

    runtime: Literal["cloud_run_job"]
    cpu: Cpu
    memory: Memory
    broker: CloudRunBroker | None = None

    def manifest_entry(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "runtime": self.runtime,
            "cpu": self.cpu,
            "memory": self.memory,
            **self._tail(self.broker),
        }


class CloudBatchRunner(_Runner):
    """A Cloud Batch job: a VM per run, for what Cloud Run can't offer.

    That is bigger machines and KVM (``nested_virtualization``, which needs a
    machine family that supports it). The containers get the whole VM.
    """

    runtime: Literal["cloud_batch"]
    machine_type: MachineType
    # Turns on nested virtualization and passes /dev/kvm to the agent.
    nested_virtualization: StrictBool = False
    # A custom VM image. Not supported yet: webservices-infra's Terraform
    # has no custom images and refuses the key, so it is refused here too.
    host_image: str | None = None
    broker: CloudBatchBroker | None = None

    @field_validator("host_image")
    @classmethod
    def _no_host_image(cls, host_image: str | None) -> None:
        if host_image is not None:
            raise ValueError(
                "custom VM images aren't supported yet (webservices-infra's Terraform has none)"
            )
        return None

    def manifest_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": self.name,
            "runtime": self.runtime,
            "machine_type": self.machine_type,
        }
        # Left out when off, so writing the default out hashes the same.
        if self.nested_virtualization:
            entry["nested_virtualization"] = True
        return {**entry, **self._tail(self.broker)}


Runner = Annotated[CloudRunJobRunner | CloudBatchRunner, Field(discriminator="runtime")]


class DeployConfig(_Strict):
    """An agent's ``[deploy]`` table."""

    # Environment variable -> Secret Manager secret name, for the agent
    # container on every runner. Names, never values.
    secret_env: dict[str, str] = Field(default_factory=dict)
    # Singular: in TOML each [[deploy.runner]] header declares one runner.
    runner: Annotated[list[Runner], Field(min_length=1, max_length=MAX_RUNNERS)]

    _validate_secret_env = field_validator("secret_env")(_check_agent_secret_env)

    @field_validator("runner")
    @classmethod
    def _one_default_and_unique_names(cls, runners: list[Runner]) -> list[Runner]:
        names = [r.name for r in runners]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"runner names must be unique: {', '.join(repeated)}")
        if DEFAULT_RUNNER not in names:
            raise ValueError(f"one runner must be named {DEFAULT_RUNNER!r}")
        return runners

    @property
    def has_broker(self) -> bool:
        """Whether any runner has a broker, so the build makes a broker image."""
        return any(r.broker is not None for r in self.runner)

    def manifest_entry(self) -> dict[str, Any]:
        """Return this agent's ``agents.json`` entry, minus the bookkeeping keys.

        Field order is fixed, map keys are sorted and runners are sorted by
        name, so reordering a TOML file never churns the generated one. Empty
        maps and keys at their "off" value are omitted, so writing a default
        out and leaving it out describe the same shape and hash the same.
        """
        entry: dict[str, Any] = {}
        if self.secret_env:
            entry["secret_env"] = dict(sorted(self.secret_env.items()))
        entry["runner"] = [
            r.manifest_entry() for r in sorted(self.runner, key=lambda r: r.name)
        ]
        return entry
