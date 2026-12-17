"""Ship images onto hackbot's infrastructure: agents and the API and UI.

Terraform owns the infrastructure; this owns which image runs on it.
Deploying, promoting and rolling back are all the same operation: set the
images something runs in one environment, then record that in the
environment's registry bucket (``deployments/<id>.json``).

Terraform runs everything on the images its record names, so a deploy can
also be record-only: write the record (after the API's migrations) and leave
putting the images on to the Terraform apply that follows. Prod's
promotions and rollbacks work this way; dev and stage still set the images
themselves as well.

Everything deployable is named by where it lives in the repository, which also
says what it is: ``agents/<name>`` (an agent's runners, from its ``[deploy]``
table) or ``services/<name>`` (a Cloud Run service, with its own
``cloudbuild.yaml``).

An agent deploy puts its images on the Cloud Run Job of every
``cloud_run_job`` runner. A ``cloud_batch`` runner has no lasting resource to
update: the API starts each Batch job from the images in the deployment record,
so writing the record is what deploys it.

The gate, for agents. Every agent image carries the ``config_hash`` of the
shape it was built for (the ``hackbot.config_hash`` label), and every
environment's Terraform publishes the shape it has applied (``applied.json``).
A forward deploy needs the two to match; otherwise the image would land on
infrastructure it wasn't built for, so the deploy waits for the infra PR to be
applied. A rollback needs the image's hash to be in ``compatible``, the shapes
the current infrastructure can still run.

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

from hackbot_deploy.schema import DEFAULT_RUNNER, resource_stem

REGION = "us-west1"
LABEL_CONFIG_HASH = "hackbot.config_hash"
LABEL_REVISION = "org.opencontainers.image.revision"
LABEL_CREATED = "org.opencontainers.image.created"
LABEL_VERSION = "org.opencontainers.image.version"
JOB_LABEL_CONFIG_HASH = "hackbot-config-hash"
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
# image first, and updates the service only if that succeeded. Forward only:
# a rollback never migrates.
MIGRATIONS = {"hackbot-api": "hackbot-api-migrate"}

# The GitHub environment a prod promotion of each kind waits for approval in.
PROD_APPROVAL = {AGENTS: "hackbot-prod-agents", SERVICES: "hackbot-prod-services"}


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

    def image_digest(self, image: str) -> str:
        """Pin a tagged image (host/path:tag) to the digest the tag names now."""

    def get_job(self, project: str, region: str, name: str) -> dict[str, Any]: ...

    def set_job_images(
        self, project: str, region: str, name: str, images: dict[str, str]
    ) -> None:
        """Set container images by container name, and wait until done."""

    def run_job(self, project: str, region: str, name: str) -> None:
        """Run the Job once and wait for it; fail unless the execution succeeded."""

    def get_service(self, project: str, region: str, name: str) -> dict[str, Any]: ...

    def set_service_images(
        self, project: str, region: str, name: str, images: dict[str, str]
    ) -> None:
        """Set container images by container name, and wait for the new revision."""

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
) -> dict[str, str]:
    if not current or not current.get("history"):
        raise DeployError(
            f"{name} in {env.name} has no earlier deployment to roll back to"
        )
    return dict(current["history"][0]["images"])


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
        # Putting the recorded images back on a resource that drifted from
        # them isn't a new deployment.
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
    update: Callable[[], None],
    runners: dict[str, str] | None = None,
    request: str | None = None,
) -> Result:
    """Build the deployment record, apply the update, and write the record."""
    record: dict[str, Any] = {
        "name": name,
        "environment": env.name,
        "runtime": runtime,
        **({"runners": runners} if runners else {}),
        "images": images,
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

    update()
    cloud.write_object(
        env.registry_bucket,
        f"deployments/{name}.json",
        (json.dumps(record, indent=2) + "\n").encode(),
        if_generation_match=generation,
    )
    return Result(name, env.name, action, images, config_hash, record)


# --- Agents ------------------------------------------------------------------


def _applied(cloud: Cloud, env: Environment, agent: str) -> dict[str, Any]:
    stored = cloud.read_object(env.registry_bucket, "applied.json")
    if stored is None:
        raise DeployError(
            f"{env.name}: no applied.json in gs://{env.registry_bucket}; has Terraform been applied?"
        )
    agents = json.loads(stored.data)["agents"]
    if agent not in agents:
        raise WaitingForInfra(f"{agent} isn't applied in {env.name} yet")
    return agents[agent]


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


def _job_runners(
    env: Environment, agent: str, runners: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """The Cloud Run Jobs an agent deploy updates, by name, its default runner's first."""
    jobs = sorted(
        (r for r in runners if r["runtime"] == "cloud_run_job"),
        key=lambda r: (r["name"] != DEFAULT_RUNNER, r["name"]),
    )
    if not jobs:
        raise DeployError(
            f"{agent} has no cloud_run_job runner; deploying an agent without one isn't supported yet"
        )
    return {env.job_name(agent, r["name"]): r for r in jobs}


def _check_job_containers(
    job_name: str, runner: dict[str, Any], running: set[str]
) -> None:
    """Refuse a Job whose containers aren't what its runner declares."""
    declared = {"agent", "broker"} if "broker" in runner else {"agent"}
    if running != declared:
        raise DeployError(
            f"{job_name} runs containers {sorted(running)}, but its {runner['name']!r} runner "
            f"declares {sorted(declared)}; a Terraform apply looks incomplete"
        )


def _job_images(job: dict[str, Any]) -> dict[str, str]:
    return {c["name"]: c["image"] for c in job["template"]["template"]["containers"]}


def _required_containers(applied: dict[str, Any]) -> set[str]:
    """The images a deploy must be given: one build serves every runner.

    A broker on any runner, a Batch one included, needs the broker image.
    """
    has_broker = any("broker" in r for r in applied["runner"])
    return {"agent", "broker"} if has_broker else {"agent"}


def _runs(jobs: dict[str, dict[str, str]], images: dict[str, str]) -> bool:
    """Whether every Job runs ``images``, each for the containers it has."""
    return all(
        running == {c: images.get(c) for c in running} for running in jobs.values()
    )


def _adopt_terraform_deploy(
    cloud: Cloud,
    env: Environment,
    key: str,
    applied: dict[str, Any],
    jobs: dict[str, dict[str, str]],
    current: dict[str, Any] | None,
    generation: int,
    *,
    dry_run: bool,
) -> tuple[dict[str, Any] | None, int]:
    """Record images Terraform put on, if it did, as the current deployment.

    An apply that moves an agent to a new shape also puts on the images pinned
    for it (``images`` in applied.json), without touching the record. Left
    alone, the record would name the old images, and a rollback would step
    back past them. Each Job runs only the pinned images for its containers.

    Only a record from before that shape is behind. Once a deployment of the
    shape is recorded, the pins are history: a Job can't tell them apart from
    a later deploy that changed only images no Job runs (a broker only on
    Batch), and adopting them again would put the old ones back in the record.
    """
    pinned = applied.get("images")
    if (
        not pinned
        or not _runs(jobs, pinned)
        or (current and current.get("images") == pinned)
        or (current and current.get("config_hash") == applied["applied"])
    ):
        return current, generation
    runners = applied["runner"]
    labels = cloud.image_labels(pinned["agent"])
    record = {
        "name": key,
        "environment": env.name,
        "runtime": _default_runtime(runners),
        "runners": {r["name"]: r["runtime"] for r in runners},
        "images": pinned,
        "config_hash": applied["applied"],
        "version": labels.get(LABEL_VERSION),
        "revision": labels.get(LABEL_REVISION),
        "created": labels.get(LABEL_CREATED),
        "deployed_at": _now(),
        "deployed_by": "terraform",
        "history": _history(current, pinned, rollback=False)[:HISTORY_LIMIT],
    }
    if dry_run:
        return record, generation
    cloud.write_object(
        env.registry_bucket,
        f"deployments/{key}.json",
        (json.dumps(record, indent=2) + "\n").encode(),
        if_generation_match=generation,
    )
    return _read_record(cloud, env, key)


def _default_runtime(runners: list[dict[str, Any]]) -> str:
    return next(r["runtime"] for r in runners if r["name"] == DEFAULT_RUNNER)


def deploy_agent(
    cloud: Cloud,
    agent: str,
    env: Environment,
    images: dict[str, str] | None = None,
    *,
    rollback: bool = False,
    force: bool = False,
    dry_run: bool = False,
    record_only: bool = False,
    request: str | None = None,
    actor: str = "unknown",
) -> Result:
    """Put ``images`` on ``agent`` in ``env``, or roll back to the last deployment.

    ``images`` maps container name to image digest: ``agent``, plus ``broker``
    for agents with a broker on any runner. They go on the Job of every
    ``cloud_run_job`` runner, and into the record, which is where the API
    takes a ``cloud_batch`` runner's images from. With ``rollback``, leave
    ``images`` out to go back to the deployment before the current one. With
    ``record_only``, only the record is written, and the Jobs are left to the
    Terraform apply that follows.
    """
    if rollback and images is not None:
        raise DeployError(_ROLLBACK_WITH_IMAGES)
    key = f"{AGENTS}/{agent}"
    current, generation = _read_record(cloud, env, key)
    applied = _applied(cloud, env, agent)
    runners = applied["runner"]

    jobs: dict[str, dict[str, str]] = {}
    for job_name, runner in _job_runners(env, agent, runners).items():
        job = cloud.get_job(env.project_id, REGION, job_name)
        job_hash = job.get("labels", {}).get(JOB_LABEL_CONFIG_HASH)
        if job_hash != applied["applied"]:
            raise DeployError(
                f"{job_name} is labelled {job_hash or 'with no config hash'} but applied.json says {applied['applied']}; "
                "a Terraform apply looks incomplete"
            )
        jobs[job_name] = _job_images(job)
        _check_job_containers(job_name, runner, set(jobs[job_name]))
    current, generation = _adopt_terraform_deploy(
        cloud, env, key, applied, jobs, current, generation, dry_run=dry_run
    )

    if rollback:
        images = _rollback_target(current, key, env)
    if not images or "agent" not in images:
        raise DeployError("an agent image is required")
    for ref in images.values():
        split_image(ref)

    image_hash, labels = _image_hash(cloud, images)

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

    required = _required_containers(applied)
    if set(images) != required:
        raise DeployError(
            f"{agent} runs containers {sorted(required)}, but images were given for {sorted(images)}"
        )
    # Compared with what the Jobs run, not just the record: Terraform can
    # recreate a Job on its placeholder image, and a redeploy must repair that.
    # Record-only, the apply that follows does that.
    if (
        current
        and current.get("images") == images
        and (record_only or _runs(jobs, images))
    ):
        return Result(key, env.name, "unchanged", images, image_hash, current)
    _refuse_stale(
        current, labels.get(LABEL_CREATED), agent, env, rollback=rollback, force=force
    )

    def update() -> None:
        if record_only:
            return
        for job_name, running in jobs.items():
            wanted = {c: images[c] for c in running}
            cloud.set_job_images(env.project_id, REGION, job_name, wanted)
            after = _job_images(cloud.get_job(env.project_id, REGION, job_name))
            if after != wanted:
                raise DeployError(
                    f"{job_name} reports {after} after the update, not {wanted}"
                )

    return _ship(
        cloud,
        env,
        key,
        images=images,
        config_hash=image_hash,
        runtime=_default_runtime(runners),
        runners={r["name"]: r["runtime"] for r in runners},
        labels=labels,
        current=current,
        generation=generation,
        rollback=rollback,
        dry_run=dry_run,
        actor=actor,
        update=update,
        request=request,
    )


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
    record_only: bool = False,
    request: str | None = None,
    actor: str = "unknown",
) -> Result:
    """Put ``image`` on ``service`` in ``env``, or roll back to the last deployment.

    Only the image changes; everything else about the service is Terraform's.
    A service in MIGRATIONS first runs its migrations with the new image; then
    a new revision is rolled out, and if it never becomes ready Cloud Run keeps
    serving the old one. With ``record_only``, the migrations still run, but
    the service is left to the Terraform apply that follows: the migrations
    must leave the schema working for the image still serving until then.
    """
    if rollback and image is not None:
        raise DeployError(_ROLLBACK_WITH_IMAGES)
    key = f"{SERVICES}/{service}"
    current, generation = _read_record(cloud, env, key)

    name = env.service_name(service)
    running = {
        c["name"]: c["image"]
        for c in cloud.get_service(env.project_id, REGION, name)["template"][
            "containers"
        ]
    }
    containers = list(running)
    if len(containers) != 1:
        raise DeployError(
            f"{name} runs {len(containers)} containers; the deploy script handles one"
        )

    if rollback:
        images = _rollback_target(current, key, env)
    elif image:
        images = {containers[0]: image}
    else:
        raise DeployError("an image is required")
    for ref in images.values():
        split_image(ref)
    if set(images) != set(containers):
        raise DeployError(
            f"{name} runs container {containers[0]}, but images were given for {sorted(images)}"
        )

    labels = cloud.image_labels(images[containers[0]])
    if (
        current
        and current.get("images") == images
        and (record_only or images == running)
    ):
        return Result(key, env.name, "unchanged", images, None, current)
    _refuse_stale(
        current, labels.get(LABEL_CREATED), service, env, rollback=rollback, force=force
    )

    def update() -> None:
        if service in MIGRATIONS and not rollback:
            migrate = env.migration_job_name(service)
            cloud.set_job_images(env.project_id, REGION, migrate, images)
            cloud.run_job(env.project_id, REGION, migrate)
        if record_only:
            return
        cloud.set_service_images(env.project_id, REGION, name, images)
        after = cloud.get_service(env.project_id, REGION, name)
        running = {c["name"]: c["image"] for c in after["template"]["containers"]}
        if running != images:
            raise DeployError(
                f"{name} reports {running} after the update, not {images}"
            )
        if after.get("latestReadyRevision") != after.get("latestCreatedRevision"):
            raise DeployError(
                f"the new revision of {name} ({after.get('latestCreatedRevision')}) isn't ready; "
                f"Cloud Run keeps serving {after.get('latestReadyRevision')}"
            )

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
        update=update,
        request=request,
    )


# --- Either --------------------------------------------------------------------


def promotion(
    cloud: Cloud, deployable: str, source: Environment, target: Environment
) -> dict[str, Any] | None:
    """Say what promoting ``deployable`` from ``source`` to ``target`` would put on.

    None when there is nothing to promote: ``source`` has no deployment, or
    ``target`` already runs the same images. ``environment`` is the GitHub
    environment a prod promotion of its kind waits for approval in.
    """
    kind, _ = split_id(deployable)
    record, _ = _read_record(cloud, source, deployable)
    if record is None:
        return None
    current, _ = _read_record(cloud, target, deployable)
    if current and current.get("images") == record["images"]:
        return None
    return {
        "name": deployable,
        "kind": kind,
        "environment": PROD_APPROVAL[kind],
        "images": record["images"],
        "version": record.get("version"),
        "revision": record.get("revision"),
        "created": record.get("created"),
        "deployed_by": record.get("deployed_by"),
        "replaces": _summary(current) if current else None,
    }


def promote(
    cloud: Cloud,
    deployable: str,
    source: Environment,
    target: Environment,
    *,
    expect: dict[str, str] | None = None,
    revision: str | None = None,
    **kwargs: Any,
) -> Result:
    """Deploy to ``target`` exactly the images ``deployable`` runs in ``source``.

    With ``expect``, only if ``source`` still runs those images: a promotion
    approved after ``source`` moved on is superseded, not a deploy of
    something nobody looked at. With ``revision``, likewise only if
    ``source`` still runs what that commit released: a newer release asks for
    its own promotion.
    """
    kind, name = split_id(deployable)
    record, _ = _read_record(cloud, source, deployable)
    if record is None:
        raise DeployError(f"{deployable} has never been deployed to {source.name}")
    images = dict(record["images"])
    if expect is not None and images != expect:
        return Result(deployable, target.name, "superseded", expect, None)
    if revision is not None and record.get("revision") != revision:
        return Result(deployable, target.name, "superseded", images, None)
    if kind == SERVICES:
        return deploy_service(
            cloud, name, target, next(iter(images.values())), **kwargs
        )
    return deploy_agent(cloud, name, target, images, **kwargs)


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
    record already names is done, and reports itself unchanged. Record-only,
    the history moves before the apply that follows, so retrying a build
    whose apply failed must not roll back a second time.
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


def built_images(
    cloud: Cloud,
    repository: str,
    agent: str,
    tag: str,
    config_hash: str,
    has_broker: bool,
) -> dict[str, str] | None:
    """Return the digests of the images a build pushed for ``agent`` as ``tag``.

    None when they were built for another shape: the agent's shape has changed
    since that commit, and the build of the newer commit pins its own images.
    """
    containers = ["agent", "broker"] if has_broker else ["agent"]
    images = {
        container: cloud.image_digest(f"{repository}/{agent}-{container}:{tag}")
        for container in containers
    }
    for image in images.values():
        if cloud.image_labels(image).get(LABEL_CONFIG_HASH) != config_hash:
            return None
    return images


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
