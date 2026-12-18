"""Ship images onto hackbot's infrastructure: agents and the API and UI.

Terraform owns the infrastructure; this owns which image runs on it.
Deploying, promoting and rolling back are all the same operation: record the
images something should run in one environment, in the environment's registry
bucket (``deployments/<id>.json``). Terraform runs everything on the images
its record names, so the apply that follows (through Spacelift) is what puts
them on; nothing here touches Cloud Run, except to run the API's migrations
before its record moves.

Everything deployable is named by where it lives in the repository, which also
says what it is: ``agents/<name>`` (an agent's runners, from its ``[deploy]``
table) or ``services/<name>`` (a Cloud Run service, with its own
``cloudbuild.yaml``).

An agent's record also carries its *shape*: its ``[deploy]`` table as
agents.json has it (``runner`` and ``secret_env``, nothing else). Terraform
builds the agent's runners from it and puts the agent's images on the Cloud
Run Job of every ``cloud_run_job`` runner; a ``cloud_batch`` runner has no
lasting resource, and the API starts each Batch job from the images in the
record. So a shape change ships the way an image does, with a release. Every
agent image carries the ``config_hash`` of the shape it was built for (the
``hackbot.config_hash`` label), and a record's shape must hash to it, so the
images and shape in a record always belong together. Each history entry keeps
its shape, so a rollback restores the shape with the images.

The gate, for agents, only while Terraform still reads agents.json and
publishes the shape it applied (``applied.json``). A forward deploy needs the
image's hash to match the applied one; otherwise the image would land on
infrastructure it wasn't built for, so the deploy waits for the infra PR to be
applied. A rollback needs the image's hash to be in ``compatible``, the shapes
the current infrastructure can still run. Without ``applied.json`` there is no
gate: Terraform takes the shape from the record.

The API and UI have no gate. Their infrastructure is written by hand in
webservices-infra and changes there first, so an infra change that new code
depends on is simply applied before the code ships.

Images are always pinned by digest. A tag can be moved by anyone who can push;
a digest can't.
"""

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import ValidationError

from hackbot_deploy.schema import (
    DEFAULT_RUNNER,
    DeployConfig,
    config_hash,
    resource_stem,
)

REGION = "us-west1"
LABEL_CONFIG_HASH = "hackbot.config_hash"
LABEL_REVISION = "org.opencontainers.image.revision"
LABEL_CREATED = "org.opencontainers.image.created"
LABEL_VERSION = "org.opencontainers.image.version"
HISTORY_LIMIT = 10
# A registry image pinned by digest. The host is plain DNS labels: no "#",
# "@", ":" or "?", any of which could make a URL built from it reach another
# host. Which hosts are trusted is the caller's call (see gcp.py).
_IMAGE = re.compile(
    r"(?P<host>[a-z0-9]+(?:[.-][a-z0-9]+)*)"
    r"/(?P<path>[a-z0-9._-]+(?:/[a-z0-9._-]+)*)"
    r"@(?P<digest>sha256:[0-9a-f]{64})"
)

AGENTS = "agents"
SERVICES = "services"

# Services with schema migrations, and the Cloud Run Job (webservices-infra,
# api.tf) that runs them. A deploy of one of these runs its Job with the new
# image first, and writes the record only if that succeeded. Forward only:
# a rollback never migrates.
MIGRATIONS = {"hackbot-api": "hackbot-api-migrate"}


def split_id(deployable: str) -> tuple[str, str]:
    """Return a deployable's kind and name: ``agents/bug-fix`` -> (agents, bug-fix)."""
    kind, _, name = deployable.partition("/")
    if kind not in (AGENTS, SERVICES) or not name or "/" in name:
        raise DeployError(
            f"{deployable}: not a deployable; expected {AGENTS}/<name> or {SERVICES}/<name>"
        )
    return kind, name


@dataclass(frozen=True)
class Environment:
    """One hackbot environment.

    These names mirror the Terraform in webservices-infra (hackbot/tf): dev
    and stage share the nonprod project and carry the environment as a name
    suffix, prod has its project to itself. Change one, change both.
    """

    name: str
    project_id: str
    name_suffix: str

    @property
    def registry_bucket(self) -> str:
        return f"{self.project_id}-registry{self.name_suffix}"

    def job_name(self, agent: str, runner: str = DEFAULT_RUNNER) -> str:
        """The Cloud Run Job of one of an agent's ``cloud_run_job`` runners."""
        return f"hackbot-agent-{resource_stem(agent, runner)}{self.name_suffix}"

    def service_name(self, service: str) -> str:
        return f"{service}{self.name_suffix}"

    def migration_job_name(self, service: str) -> str:
        return f"{MIGRATIONS[service]}{self.name_suffix}"


ENVIRONMENTS = {
    "dev": Environment("dev", "moz-fx-hackbot-nonprod", "-dev"),
    "stage": Environment("stage", "moz-fx-hackbot-nonprod", "-stage"),
    "prod": Environment("prod", "moz-fx-hackbot-prod", ""),
}


class DeployError(Exception):
    """The deploy can't go ahead, and won't until something is fixed."""


class WaitingForInfra(DeployError):
    """The image's shape isn't applied in this environment yet.

    Not a failure: the deploy can be rerun once the infra PR is applied.
    """


@dataclass
class StoredObject:
    data: bytes
    generation: int


class Cloud(Protocol):
    """What the deploy needs from GCP. The real one is :class:`hackbot_deploy.gcp.GoogleCloud`."""

    def read_object(self, bucket: str, name: str) -> StoredObject | None: ...

    def write_object(
        self, bucket: str, name: str, data: bytes, if_generation_match: int
    ) -> None:
        """Write, but only if the object is still at that generation (0: absent)."""

    def image_labels(self, image: str) -> dict[str, str]: ...

    def get_service(self, project: str, region: str, name: str) -> dict[str, Any]: ...

    def set_job_images(
        self, project: str, region: str, name: str, images: dict[str, str]
    ) -> None:
        """Set container images by container name, and wait until done."""

    def run_job(self, project: str, region: str, name: str) -> None:
        """Run the Job once and wait for it; fail unless the execution succeeded."""

    def get_build(
        self, project: str, location: str, build_id: str
    ) -> dict[str, Any]: ...

    def ongoing_builds(
        self,
        project: str,
        location: str,
        trigger_id: str | None = None,
        tag: str | None = None,
    ) -> list[dict[str, Any]]:
        """The trigger's (or, with ``tag``, the tag's) builds that are queued or running."""


@dataclass
class Result:
    name: str
    environment: str
    action: str  # "deployed", "rolled back", "unchanged", "would be …"
    images: dict[str, str]
    config_hash: str | None
    record: dict[str, Any] = field(default_factory=dict)


def split_image(image: str) -> tuple[str, str, str]:
    """Return an image's registry host, repository path and digest.

    Refuses anything not pinned by digest, or not a well-formed reference.
    """
    if "@sha256:" not in image:
        raise DeployError(
            f"{image}: images must be pinned by digest (…@sha256:…), not by tag"
        )
    match = _IMAGE.fullmatch(image)
    if match is None:
        raise DeployError(f"{image}: not a valid image reference (host/path@sha256:…)")
    return match["host"], match["path"], match["digest"]


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_record(
    cloud: Cloud, env: Environment, name: str
) -> tuple[dict[str, Any] | None, int]:
    stored = cloud.read_object(env.registry_bucket, f"deployments/{name}.json")
    if stored is None:
        return None, 0
    return json.loads(stored.data), stored.generation


def _summary(record: dict[str, Any]) -> dict[str, Any]:
    return {
        k: record[k]
        for k in (
            "images",
            "shape",
            "config_hash",
            "version",
            "revision",
            "created",
            "deployed_at",
        )
        if k in record
    }


# A rollback that took images would skip the stale-build check and put any
# compatible image on an environment without going through a deploy.
_ROLLBACK_WITH_IMAGES = (
    "a rollback only goes back through the recorded deployments and takes no "
    "images; deploy a specific image with deploy"
)


def _rollback_target(
    current: dict[str, Any] | None, name: str, env: Environment
) -> dict[str, Any]:
    """The history entry a rollback goes back to."""
    if not current or not current.get("history"):
        raise DeployError(
            f"{name} in {env.name} has no earlier deployment to roll back to"
        )
    return current["history"][0]


def _refuse_stale(
    current: dict[str, Any] | None,
    created: str | None,
    name: str,
    env: Environment,
    *,
    rollback: bool,
    force: bool,
) -> None:
    # Builds aren't serialised, so an older build can finish last. Don't let
    # it replace a newer one, unless that's the point (a rollback, or --force).
    if rollback or force or not current or not created or not current.get("created"):
        return
    if created < current["created"]:
        raise DeployError(
            f"{name} in {env.name} already runs an image built at {current['created']}; "
            f"this one was built at {created}. Use --force to deploy it anyway."
        )


def _history(
    current: dict[str, Any] | None, images: dict[str, str], *, rollback: bool
) -> list[dict[str, Any]]:
    if rollback:
        # The target (always the latest entry) leaves the history; the
        # deployment being rolled back doesn't join it, so rolling back twice
        # goes back two deployments.
        return (current or {}).get("history", [])[1:]
    if not current:
        return []
    if current.get("images") == images:
        # Recording the same images again isn't a new deployment.
        return current.get("history", [])
    return [_summary(current)] + current.get("history", [])


def _ship(
    cloud: Cloud,
    env: Environment,
    name: str,
    *,
    images: dict[str, str],
    config_hash: str | None,
    runtime: str,
    labels: dict[str, str],
    current: dict[str, Any] | None,
    generation: int,
    rollback: bool,
    dry_run: bool,
    actor: str,
    migrate: Callable[[], None] | None = None,
    runners: dict[str, str] | None = None,
    shape: dict[str, Any] | None = None,
    request: str | None = None,
) -> Result:
    """Build the deployment record, run any migrations, and write the record."""
    record: dict[str, Any] = {
        "name": name,
        "environment": env.name,
        "runtime": runtime,
        **({"runners": runners} if runners else {}),
        "images": images,
        **({"shape": shape} if shape is not None else {}),
        "config_hash": config_hash,
        "version": labels.get(LABEL_VERSION),
        "revision": labels.get(LABEL_REVISION),
        "created": labels.get(LABEL_CREATED),
        "deployed_at": _now(),
        "deployed_by": actor,
        "history": _history(current, images, rollback=rollback)[:HISTORY_LIMIT],
        **({"request": request} if request else {}),
    }
    action = "rolled back" if rollback else "deployed"
    if dry_run:
        return Result(name, env.name, f"would be {action}", images, config_hash, record)

    if migrate:
        migrate()
    cloud.write_object(
        env.registry_bucket,
        f"deployments/{name}.json",
        (json.dumps(record, indent=2) + "\n").encode(),
        if_generation_match=generation,
    )
    return Result(name, env.name, action, images, config_hash, record)


# --- Agents ------------------------------------------------------------------


def _applied(cloud: Cloud, env: Environment, agent: str) -> dict[str, Any] | None:
    """The agent's entry in applied.json, or None once Terraform no longer writes it.

    While applied.json exists, an agent missing from it isn't applied yet.
    """
    stored = cloud.read_object(env.registry_bucket, "applied.json")
    if stored is None:
        return None
    agents = json.loads(stored.data)["agents"]
    if agent not in agents:
        raise WaitingForInfra(f"{agent} isn't applied in {env.name} yet")
    return agents[agent]


def check_shape(agent: str, shape: dict[str, Any]) -> None:
    """Refuse a shape that isn't exactly what a valid ``[deploy]`` table produces.

    Shapes come from the repository, or from records written from it; this
    catches a record edited by hand, or one from a newer or older tool.
    """
    try:
        config = DeployConfig.model_validate(shape)
    except ValidationError as exc:
        raise DeployError(f"{agent}: not a valid shape\n{exc}") from exc
    if config.manifest_entry() != shape:
        raise DeployError(
            f"{agent}: the shape isn't in canonical form (as agents.json has it)"
        )


def _image_hash(cloud: Cloud, images: dict[str, str]) -> tuple[str, dict[str, str]]:
    """Return the config hash every image agrees on, and the agent image's labels."""
    labels = {container: cloud.image_labels(ref) for container, ref in images.items()}
    hashes = {
        container: lbl.get(LABEL_CONFIG_HASH) for container, lbl in labels.items()
    }
    missing = [container for container, h in hashes.items() if not h]
    if missing:
        raise DeployError(
            f"no {LABEL_CONFIG_HASH} label on the {', '.join(missing)} image; was it built by the agent pipeline?"
        )
    if len(set(hashes.values())) != 1:
        raise DeployError(f"the images were built for different shapes: {hashes}")
    return next(iter(hashes.values())), labels["agent"]  # type: ignore[return-value]


def _required_containers(runners: list[dict[str, Any]]) -> set[str]:
    """The images a deploy must be given: one build serves every runner.

    A broker on any runner, a Batch one included, needs the broker image.
    """
    has_broker = any("broker" in r for r in runners)
    return {"agent", "broker"} if has_broker else {"agent"}


def _default_runtime(runners: list[dict[str, Any]]) -> str:
    return next(r["runtime"] for r in runners if r["name"] == DEFAULT_RUNNER)


def deploy_agent(
    cloud: Cloud,
    agent: str,
    env: Environment,
    images: dict[str, str] | None = None,
    *,
    shape: dict[str, Any] | None = None,
    rollback: bool = False,
    force: bool = False,
    dry_run: bool = False,
    request: str | None = None,
    actor: str = "unknown",
) -> Result:
    """Record ``images`` and ``shape`` for ``agent`` in ``env``, or roll back.

    ``images`` maps container name to image digest: ``agent``, plus ``broker``
    for agents with a broker on any runner. ``shape`` is the agent's
    ``[deploy]`` table as agents.json has it; the images must have been built
    for it. With ``rollback``, leave both out to go back to the deployment
    before the current one, images and shape.
    """
    if rollback and (images is not None or shape is not None):
        raise DeployError(_ROLLBACK_WITH_IMAGES)
    key = f"{AGENTS}/{agent}"
    current, generation = _read_record(cloud, env, key)
    applied = _applied(cloud, env, agent)

    if rollback:
        target = _rollback_target(current, key, env)
        images, shape = dict(target["images"]), target.get("shape")
    if not images or "agent" not in images:
        raise DeployError("an agent image is required")
    for ref in images.values():
        split_image(ref)

    image_hash, labels = _image_hash(cloud, images)

    if shape is not None:
        check_shape(agent, shape)
        if config_hash(agent, shape) != image_hash:
            raise DeployError(
                f"{agent}: the image was built for shape {image_hash}, "
                f"not the {config_hash(agent, shape)} it would be recorded with"
            )
    elif applied is None:
        # Terraform builds the agent from the record's shape, so a record
        # without one would leave it nothing to build.
        if rollback:
            raise DeployError(
                f"can't roll {agent} back in {env.name}: the deployment before the "
                "current one has no shape recorded, and Terraform needs one"
            )
        raise DeployError(
            f"{agent} in {env.name}: no shape given; Terraform builds the agent from its record's shape"
        )

    if applied is not None:
        if rollback:
            if image_hash not in applied["compatible"]:
                raise DeployError(
                    f"can't roll {agent} back in {env.name}: the image was built for {image_hash}, "
                    f"and the applied infrastructure only runs {applied['compatible']} (a contract cut it off)"
                )
        elif image_hash != applied["applied"]:
            raise WaitingForInfra(
                f"{agent} in {env.name}: the image was built for shape {image_hash}, but {applied['applied']} is applied. "
                "Deploy again once the infra PR for this change is applied."
            )

    runners = shape["runner"] if shape is not None else applied["runner"]  # type: ignore[index]
    required = _required_containers(runners)
    if set(images) != required:
        raise DeployError(
            f"{agent} runs containers {sorted(required)}, but images were given for {sorted(images)}"
        )
    if (
        current
        and current.get("images") == images
        and (shape is None or current.get("shape") == shape)
    ):
        return Result(key, env.name, "unchanged", images, image_hash, current)
    _refuse_stale(
        current, labels.get(LABEL_CREATED), agent, env, rollback=rollback, force=force
    )

    return _ship(
        cloud,
        env,
        key,
        images=images,
        config_hash=image_hash,
        runtime=_default_runtime(runners),
        runners={r["name"]: r["runtime"] for r in runners},
        shape=shape,
        labels=labels,
        current=current,
        generation=generation,
        rollback=rollback,
        dry_run=dry_run,
        actor=actor,
        request=request,
    )


def backfill_shapes(
    cloud: Cloud,
    env: Environment,
    shapes: dict[str, dict[str, Any]],
    *,
    dry_run: bool = False,
) -> list[str]:
    """Add a shape to every agent record in ``env`` written before records had one.

    One-off, for the move to Terraform reading shapes from records. ``shapes``
    are the agents' shapes from the repository. A record, or a history entry,
    gets one only if its ``config_hash`` is that shape's hash, so it is the
    shape its images were built for; the rest are reported and left alone.
    Returns a line per agent saying what happened.
    """
    report = []
    for agent, shape in sorted(shapes.items()):
        key = f"{AGENTS}/{agent}"
        record, generation = _read_record(cloud, env, key)
        if record is None:
            report.append(f"{key}: no record in {env.name}")
            continue
        digest = config_hash(agent, shape)
        notes, changed = [], False
        if "shape" in record:
            notes.append("has a shape")
        elif record.get("config_hash") == digest:
            record["shape"] = shape
            notes.append("shape added")
            changed = True
        else:
            notes.append(
                f"skipped: runs shape {record.get('config_hash')}, the repository has {digest}"
            )
        filled = missing = 0
        for entry in record.get("history", []):
            if "shape" in entry:
                continue
            if entry.get("config_hash") == digest:
                entry["shape"] = shape
                filled += 1
                changed = True
            else:
                missing += 1
        if filled:
            notes.append(f"{filled} history entries filled")
        if missing:
            notes.append(
                f"{missing} history entries left without (can't be rolled back to)"
            )
        if changed and not dry_run:
            cloud.write_object(
                env.registry_bucket,
                f"deployments/{key}.json",
                (json.dumps(record, indent=2) + "\n").encode(),
                if_generation_match=generation,
            )
        prefix = "would be " if dry_run and changed else ""
        report.append(f"{key}: {prefix}{'; '.join(notes)}")
    return report


# --- The API and UI ----------------------------------------------------------


def deploy_service(
    cloud: Cloud,
    service: str,
    env: Environment,
    image: str | None = None,
    *,
    rollback: bool = False,
    force: bool = False,
    dry_run: bool = False,
    request: str | None = None,
    actor: str = "unknown",
) -> Result:
    """Record ``image`` for ``service`` in ``env``, or roll back to the last deployment.

    Only the image changes; everything else about the service is Terraform's.
    The record names it by the service's one container, which has the
    service's name. A service in MIGRATIONS first runs its migrations with
    the new image; the old image serves until the apply that follows, so the
    migrations must leave the schema working for it.
    """
    if rollback and image is not None:
        raise DeployError(_ROLLBACK_WITH_IMAGES)
    key = f"{SERVICES}/{service}"
    # Only to know it exists: a record for a service Terraform doesn't manage
    # would be applied without deploying anything.
    cloud.get_service(env.project_id, REGION, env.service_name(service))
    current, generation = _read_record(cloud, env, key)

    if rollback:
        images = dict(_rollback_target(current, key, env)["images"])
    elif image:
        images = {service: image}
    else:
        raise DeployError("an image is required")
    for ref in images.values():
        split_image(ref)
    if set(images) != {service}:
        raise DeployError(
            f"{service} runs container {service}, but images were given for {sorted(images)}"
        )

    labels = cloud.image_labels(images[service])
    if current and current.get("images") == images:
        return Result(key, env.name, "unchanged", images, None, current)
    _refuse_stale(
        current, labels.get(LABEL_CREATED), service, env, rollback=rollback, force=force
    )

    def migrate() -> None:
        migration = env.migration_job_name(service)
        cloud.set_job_images(env.project_id, REGION, migration, images)
        cloud.run_job(env.project_id, REGION, migration)

    return _ship(
        cloud,
        env,
        key,
        images=images,
        config_hash=None,
        runtime="cloud_run_service",
        labels=labels,
        current=current,
        generation=generation,
        rollback=rollback,
        dry_run=dry_run,
        actor=actor,
        migrate=migrate if service in MIGRATIONS and not rollback else None,
        request=request,
    )


# --- Either --------------------------------------------------------------------


def promote(
    cloud: Cloud,
    deployable: str,
    source: Environment,
    target: Environment,
    *,
    revision: str | None = None,
    **kwargs: Any,
) -> Result:
    """Deploy to ``target`` exactly the images (and, for an agent, the shape) ``deployable`` has in ``source``.

    With ``revision``, only if ``source`` still runs what that commit
    released: a promotion asked for before ``source`` moved on is superseded,
    and the newer release asks for its own.
    """
    kind, name = split_id(deployable)
    record, _ = _read_record(cloud, source, deployable)
    if record is None:
        raise DeployError(f"{deployable} has never been deployed to {source.name}")
    images = dict(record["images"])
    if revision is not None and record.get("revision") != revision:
        return Result(deployable, target.name, "superseded", images, None)
    if kind == SERVICES:
        return deploy_service(
            cloud, name, target, next(iter(images.values())), **kwargs
        )
    return deploy_agent(
        cloud, name, target, images, shape=record.get("shape"), **kwargs
    )


def rollback(
    cloud: Cloud,
    deployable: str,
    env: Environment,
    *,
    request: str | None = None,
    **kwargs: Any,
) -> Result:
    """Roll ``deployable`` in ``env`` back to the deployment before the current one.

    With ``request``, at most once per request: a rollback whose request the
    record already names is done, and reports itself unchanged. The history
    moves before the apply that follows, so retrying a build whose apply
    failed must not roll back a second time.
    """
    kind, name = split_id(deployable)
    if request:
        current, _ = _read_record(cloud, env, deployable)
        if current and current.get("request") == request:
            return Result(
                deployable,
                env.name,
                "unchanged",
                current["images"],
                current.get("config_hash"),
                current,
            )
    roll_back = deploy_service if kind == SERVICES else deploy_agent
    return roll_back(cloud, name, env, rollback=True, request=request, **kwargs)


# --- Builds --------------------------------------------------------------------


def release_needed(
    cloud: Cloud, env: Environment, deployable: str, version: str
) -> tuple[bool, str | None]:
    """Say whether ``deployable`` at ``version`` is new to ``env``.

    Also returns the commit ``env`` runs now, the start of the release's
    commit range. A release is a version bump: the same version again is
    already there, whatever else changed.
    """
    split_id(deployable)
    record, _ = _read_record(cloud, env, deployable)
    if record is None:
        return True, None
    return record.get("version") != version, record.get("revision")


def wait_for_older_builds(
    cloud: Cloud,
    project: str,
    location: str,
    build_id: str,
    *,
    tag: str | None = None,
    timeout_seconds: float,
    poll_seconds: float = 30.0,
    on_wait: Callable[[list[str]], None] = lambda older: None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Return once no older build of this build's trigger is still going.

    Builds of one trigger deploy to one environment, so taking turns keeps
    two of them from deploying at once while every build still deploys, in
    the order they started. With ``tag``, builds with that tag take turns
    instead, whichever trigger started them: prod's promotions and rollbacks
    all write prod's records and apply prod.
    """
    deadline = clock() + timeout_seconds
    while older := older_builds(cloud, project, location, build_id, tag=tag):
        if clock() >= deadline:
            raise DeployError(
                f"older builds of this trigger are still running after {timeout_seconds:.0f}s: {', '.join(older)}"
            )
        on_wait(older)
        sleep(poll_seconds)


def older_builds(
    cloud: Cloud, project: str, location: str, build_id: str, *, tag: str | None = None
) -> list[str]:
    """Return the builds of this build's trigger (or with ``tag``) that started earlier and are still going."""
    build = cloud.get_build(project, location, build_id)
    trigger = build.get("buildTriggerId")
    if tag:
        ongoing = cloud.ongoing_builds(project, location, tag=tag)
    elif trigger:
        ongoing = cloud.ongoing_builds(project, location, trigger_id=trigger)
    else:  # started by hand, not by a trigger
        return []
    created = datetime.fromisoformat(build["createTime"])
    return sorted(
        b["id"]
        for b in ongoing
        if b["id"] != build_id and datetime.fromisoformat(b["createTime"]) < created
    )
