"""Generate ``agents.json`` from every agent's ``[deploy]`` table.

``agents.json`` is what the Terraform in mozilla/webservices-infra reads to
create agent infrastructure. An entry mirrors the ``[deploy]`` table: the
agent-wide ``secret_env`` and the ``runner`` list (sorted by name), so the
Terraform can later read ``hackbot.toml`` itself with the same code. Each
entry carries three bookkeeping keys besides the shape itself:

- ``config_hash`` identifies the shape. Cloud Build bakes it into the agent's
  image as a label, and the deploy script only puts an image onto
  infrastructure whose applied hash matches.
- ``compatible`` lists the shapes the current infrastructure can still run.
  A rollback is allowed onto any image whose hash is in it.
- ``images``, when present, are the image digests built for this shape, by
  container. Terraform puts them on an environment in the same apply that
  moves it to this shape, so infrastructure and image change together.

An agent without a ``[deploy]`` table isn't deployed yet and is left out.
"""

import hashlib
import json
import re
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from hackbot_deploy.deploy import ENVIRONMENTS, split_image
from hackbot_deploy.schema import DEFAULT_RUNNER, NAME_PATTERN, DeployConfig

# A Cloud Run Job name is a DNS label, so at most 63 characters (tested: Cloud
# Run creates and runs a Job with a 63-character name, shortening its
# executions' names to fit). 49 is the limit for services, not Jobs.
MAX_JOB_NAME = 63

# 2: the shape is a list of runners. A version 1 manifest (one runtime per
# agent) is still read, as --previous or --pending, by upgrading its entries.
SCHEMA_VERSION = 2
HASH_ALGORITHM = "sha256-canonical-json-v1"
GENERATOR = "hackbot-deploy"

# How many shapes back a rollback can reach. Every expand appends one; a
# contract resets the list. Older shapes fall off the front.
MAX_COMPATIBLE = 20

_BOOKKEEPING = ("config_hash", "compatible", "images")


class ManifestError(Exception):
    """An agent's ``[deploy]`` table, or the previous manifest, is invalid."""


class Change(StrEnum):
    """What a regeneration does to one agent."""

    ADDED = "added"
    REMOVED = "removed"
    UNCHANGED = "unchanged"
    # Infrastructure the old image still runs on: rollback stays possible.
    EXPAND = "expand"
    # Infrastructure the old image may not run on: rollback is cut off.
    CONTRACT = "contract"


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


def load_config(path: Path) -> DeployConfig | None:
    """Return the ``[deploy]`` table of one ``hackbot.toml``, or None without one."""
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    if "deploy" not in data:
        return None
    try:
        return DeployConfig.model_validate(data["deploy"])
    except ValidationError as exc:
        raise ManifestError(f"{path}: invalid [deploy] table\n{exc}") from exc


def package_version(root: Path, deployable: str) -> str:
    """Return a deployable's version: its VERSION file, which its package reads.

    Bumping it is what releases it.
    """
    try:
        version = (root / deployable / "VERSION").read_text().strip()
    except OSError as exc:
        raise ManifestError(f"{deployable}: no VERSION file ({exc})") from exc
    if not version or any(c.isspace() for c in version):
        raise ManifestError(
            f"{deployable}: VERSION must hold one version, not {version!r}"
        )
    return version


def load_configs(agents_dir: Path) -> dict[str, DeployConfig]:
    """Return every deployable agent under ``agents_dir``, keyed by directory name."""
    configs: dict[str, DeployConfig] = {}
    for path in sorted(agents_dir.glob("*/hackbot.toml")):
        config = load_config(path)
        if config is not None:
            configs[path.parent.name] = config
    # Deploys say "all" for every agent (dev/agents/all, promote all).
    if "all" in configs:
        raise ManifestError(f"{agents_dir}/all: no agent can be called 'all'")
    check_names(configs)
    return configs


def check_names(configs: dict[str, DeployConfig]) -> None:
    """Refuse names that can't name an agent's infrastructure.

    An agent's name follows the same rule as a runner's: no ``--``, which
    joins the two in resource names, so names never collide. And every
    runner's Job name has to fit, in every environment.
    """
    for agent in sorted(configs):
        if not re.match(NAME_PATTERN, agent):
            raise ManifestError(
                f"agents/{agent}: an agent name is lowercase words joined by single hyphens"
            )
        for runner in configs[agent].runner:
            for env in ENVIRONMENTS.values():
                name = env.job_name(agent, runner.name)
                if len(name) > MAX_JOB_NAME:
                    raise ManifestError(
                        f"{agent}'s {runner.name!r} runner would need the {len(name)}-character "
                        f"name {name!r}; the limit is {MAX_JOB_NAME}, so shorten the runner's name"
                    )


def classify(previous: dict[str, Any], current: dict[str, Any]) -> Change:
    """Decide whether moving from one shape to another is an expand or a contract.

    A contract is anything an image built for the old shape might not survive:
    a runner taken away, or one that changed runtime or container set (a
    broker added or removed); a workspace taken away; or a secret it may read
    taken away or pointed at a different secret. So is a change to the images
    the agent needs, even through an added runner: a build from before the
    agent's first broker has no broker image to roll back to. Everything
    else, added runners, sizing and added secrets included, is an expand.
    """
    if _secret_removed_or_changed(previous, current):
        return Change.CONTRACT
    if required_containers(previous) != required_containers(current):
        return Change.CONTRACT
    after = {r["name"]: r for r in current["runner"]}
    for old in previous["runner"]:
        new = after.get(old["name"])
        if new is None or _runner_contracts(old, new):
            return Change.CONTRACT
    return Change.EXPAND


def _secret_removed_or_changed(old: dict[str, Any], new: dict[str, Any]) -> bool:
    before, after = old.get("secret_env", {}), new.get("secret_env", {})
    return any(after.get(name) != secret for name, secret in before.items())


def _runner_contracts(old: dict[str, Any], new: dict[str, Any]) -> bool:
    if old.get("runtime") != new.get("runtime"):
        return True
    if ("broker" in old) != ("broker" in new):
        return True
    if "workspace" in old and "workspace" not in new:
        return True
    return _secret_removed_or_changed(old.get("broker", {}), new.get("broker", {}))


def upgrade_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Turn a version 1 entry (one runtime per agent) into a version 2 one.

    Its shape becomes the ``default`` runner and its ``secret_env`` stays
    agent-wide. The bookkeeping keys are kept as they are: the hash changes
    with the format, but ``classify`` sees the same shape and calls it an
    expand, so ``compatible`` keeps the old hash and a rollback onto an image
    built before the upgrade still works.
    """
    shape = {k: v for k, v in entry.items() if k not in _BOOKKEEPING}
    upgraded: dict[str, Any] = {}
    if "secret_env" in shape:
        upgraded["secret_env"] = shape.pop("secret_env")
    upgraded["runner"] = [{"name": DEFAULT_RUNNER, **shape}]
    for key in _BOOKKEEPING:
        if key in entry:
            upgraded[key] = entry[key]
    return upgraded


def _agents_of(manifest: dict[str, Any] | None, what: str) -> dict[str, Any]:
    if manifest is None:
        return {}
    version = manifest.get("schema_version")
    agents = manifest.get("agents", {})
    if version == 1:
        return {name: upgrade_entry(entry) for name, entry in agents.items()}
    if version != SCHEMA_VERSION:
        raise ManifestError(
            f"{what} manifest has schema_version {version}; expected {SCHEMA_VERSION} (or 1)"
        )
    return agents


def required_containers(entry: dict[str, Any]) -> set[str]:
    """The images an agent needs. One build serves every runner."""
    has_broker = any("broker" in runner for runner in entry["runner"])
    return {"agent", "broker"} if has_broker else {"agent"}


def _check_images(name: str, entry: dict[str, Any], images: dict[str, str]) -> None:
    containers = required_containers(entry)
    if set(images) != containers:
        raise ManifestError(
            f"{name} runs containers {sorted(containers)}, but images were given for {sorted(images)}"
        )
    for image in images.values():
        split_image(image)


def build_manifest(
    configs: dict[str, DeployConfig],
    previous: dict[str, Any] | None = None,
    *,
    pending: dict[str, Any] | None = None,
    images: dict[str, dict[str, str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Change]]:
    """Build ``agents.json`` and say what changed for each agent.

    ``previous`` is the manifest currently in webservices-infra. It is needed
    to carry each agent's ``compatible`` list forward; without it every agent
    starts fresh, which is only right the first time.

    ``images`` are digests just built, by agent and container, and ``pending``
    is the manifest of the open bot PR, if there is one. An agent whose shape
    differs from ``previous`` takes its images from ``images``, or else keeps
    the ones ``pending`` already pinned for that same shape. An agent whose
    shape hasn't changed keeps what ``previous`` has: a new image for an
    unchanged shape is the deploy pipeline's to ship, not Terraform's.
    """
    previous_agents = _agents_of(previous, "previous")
    pending_agents = _agents_of(pending, "pending")
    images = images or {}
    unknown = images.keys() - configs.keys()
    if unknown:
        raise ManifestError(
            f"images were given for {', '.join(sorted(unknown))}, which has no [deploy] table"
        )

    agents: dict[str, Any] = {}
    changes: dict[str, Change] = {}
    for name in sorted(configs):
        entry = configs[name].manifest_entry()
        digest = config_hash(name, entry)
        before = previous_agents.get(name)

        if before is None:
            change, compatible = Change.ADDED, [digest]
        elif before["config_hash"] == digest:
            change, compatible = Change.UNCHANGED, list(before["compatible"])
        else:
            change = classify(before, entry)
            if change is Change.EXPAND:
                compatible = [h for h in before["compatible"] if h != digest] + [digest]
                compatible = compatible[-MAX_COMPATIBLE:]
            else:
                compatible = [digest]

        if change is Change.UNCHANGED:
            pinned = before.get("images")
        elif name in images:
            pinned = images[name]
        else:
            waiting = pending_agents.get(name, {})
            pinned = (
                waiting.get("images") if waiting.get("config_hash") == digest else None
            )

        agents[name] = {**entry, "config_hash": digest, "compatible": compatible}
        if pinned:
            _check_images(name, entry, pinned)
            agents[name]["images"] = dict(sorted(pinned.items()))
        changes[name] = change

    for name in previous_agents.keys() - configs.keys():
        changes[name] = Change.REMOVED

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR,
        "hash_algorithm": HASH_ALGORITHM,
        "agents": agents,
    }
    return manifest, changes


def dumps(manifest: dict[str, Any]) -> str:
    """Serialise a manifest exactly as webservices-infra's pretty-format-json hook would.

    4-space indent, key order kept, non-ASCII escaped. Anything else and the
    hook rewrites the file on every bot PR.
    """
    return json.dumps(manifest, indent=4) + "\n"
