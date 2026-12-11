"""The ``[deploy]`` table of an agent's ``hackbot.toml``.

It describes the infrastructure an agent runs on: the secrets the agent reads,
and one or more *runners*, the places a run can execute. Each runner has its
own runtime, sizing, timeout, workspace disk and broker. A request picks a
runner by name (``inputs.runner``); without one it gets ``default``, which
every agent has.

Everything here is part of the agent's *shape*. Terraform applies it, so
changing any field changes the agent's ``config_hash`` and goes through an
infra PR. The image is deliberately absent: it ships on its own, without one,
and one build serves every runner.

There is no plain environment here. A constant belongs in the image (an ``ENV``
in its Dockerfile), and anything that differs per environment comes from the
variables Terraform gives every agent. Secrets are here because only
infrastructure can grant access to them.

Nothing is inherited or merged between runners: each one says everything about
itself, so Terraform can read a runner without looking anywhere else.
"""

import re
from typing import Annotated, Any, Literal

from pydantic import (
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


def _number_to_str(value: Any) -> Any:
    # `cpu = 6` reads naturally in TOML; Cloud Run wants the string "6".
    return (
        str(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else value
    )


Cpu = Annotated[
    str, BeforeValidator(_number_to_str), Field(pattern=r"^\d+(\.\d+)?$|^\d+m$")
]
Memory = Annotated[str, Field(pattern=r"^\d+(Mi|Gi)$")]
# Agent and runner names: lowercase words joined by single hyphens. Never "--",
# which joins the two in resource names (see resource_stem), so no agent and
# runner pair can name the same resource as another.
NAME_PATTERN = r"^[a-z](-?[a-z0-9])*$"
RunnerName = Annotated[str, Field(pattern=NAME_PATTERN, max_length=20)]
# e.g. n2-standard-8, c3-highcpu-22, n2-custom-8-32768.
MachineType = Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*(-[a-z0-9]+)+$")]
# A logical name Terraform maps to a real GCE image; not an image path.
HostImage = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]*$")]
Timeout = Annotated[int, Field(gt=0)]


def resource_stem(agent: str, runner: str) -> str:
    """What a runner's infrastructure is named after.

    ``default`` keeps the agent's own name, so existing resources (the Job
    ``hackbot-agent-<agent>``) don't move; any other runner adds its name
    after ``--`` (``hackbot-agent-bug-fix--android``). Neither name can hold
    ``--``, so ``bug-fix`` with runner ``android`` and an agent called
    ``bug-fix-android`` never meet.
    """
    return agent if runner == DEFAULT_RUNNER else f"{agent}--{runner}"


def _check_secret_env(secret_env: dict[str, str]) -> dict[str, str]:
    bad = [name for name in secret_env if not _ENV_NAME.match(name)]
    if bad:
        raise ValueError(f"not valid environment variable names: {', '.join(bad)}")
    bad = [secret for secret in secret_env.values() if not _SECRET_NAME.match(secret)]
    if bad:
        raise ValueError(f"not valid Secret Manager secret names: {', '.join(bad)}")
    return secret_env


class _Strict(BaseModel):
    # An unknown key is a typo, not an extension: a misspelt `memory_gb` must fail
    # loudly rather than quietly leave the agent on a default.
    model_config = ConfigDict(extra="forbid")


class Workspace(_Strict):
    """A disk-backed scratch volume mounted at ``/workspace``."""

    size: Memory


class _Broker(_Strict):
    """The sidecar that holds the agent's credentials.

    The agent reaches it over localhost and never sees the keys. It is
    configured entirely at deploy time and receives no per-run overrides.
    """

    # Environment variable -> Secret Manager secret name. Names, never values.
    secret_env: dict[str, str] = Field(default_factory=dict)

    _validate_secret_env = field_validator("secret_env")(_check_secret_env)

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
    # Only for a custom VM image; the stock one is used without it.
    host_image: HostImage | None = None
    broker: CloudBatchBroker | None = None

    def manifest_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": self.name,
            "runtime": self.runtime,
            "machine_type": self.machine_type,
        }
        # Left out when off, so writing the default out hashes the same.
        if self.nested_virtualization:
            entry["nested_virtualization"] = True
        if self.host_image is not None:
            entry["host_image"] = self.host_image
        return {**entry, **self._tail(self.broker)}


Runner = Annotated[CloudRunJobRunner | CloudBatchRunner, Field(discriminator="runtime")]


class DeployConfig(_Strict):
    """An agent's ``[deploy]`` table."""

    # Environment variable -> Secret Manager secret name, for the agent
    # container on every runner. Names, never values.
    secret_env: dict[str, str] = Field(default_factory=dict)
    # Singular: in TOML each [[deploy.runner]] header declares one runner.
    runner: Annotated[list[Runner], Field(min_length=1)]

    _validate_secret_env = field_validator("secret_env")(_check_secret_env)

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
