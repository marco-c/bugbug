import json
from typing import Any

import pytest
from hackbot_deploy import cli, deploy, release
from hackbot_deploy.deploy import (
    ENVIRONMENTS,
    DeployError,
    StoredObject,
    WaitingForInfra,
    deploy_agent,
    deploy_service,
    promote,
)
from hackbot_deploy.schema import config_hash

DEV, STAGE = ENVIRONMENTS["dev"], ENVIRONMENTS["stage"]
REPO = "us-docker.pkg.dev/moz-fx-hackbot-prod/hackbot-prod"
# The runner a test agent gets unless the test says otherwise.
DEFAULT_WITH_BROKER = {"name": "default", "runtime": "cloud_run_job", "broker": {}}


def image(name: str, n: int) -> str:
    return f"{REPO}/{name}@sha256:{n:064x}"


class FakeCloud:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], StoredObject] = {}
        self.labels: dict[str, dict[str, str]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.services: set[str] = set()
        self.updates: list[tuple[str, dict[str, str]]] = []
        self.builds: list[dict[str, Any]] = []
        self.calls: list[str] = []
        self.failing_jobs: set[str] = set()

    # --- setup helpers ---
    def apply(
        self,
        env: deploy.Environment,
        agent: str,
        applied: str,
        compatible: list[str] | None = None,
        runners: list[dict[str, Any]] | None = None,
    ) -> None:
        # Without runners, a default Cloud Run runner with a broker.
        entry: dict[str, Any] = {
            "runner": runners or [DEFAULT_WITH_BROKER],
            "applied": applied,
            "compatible": compatible or [applied],
        }
        body = {"agents": {agent: entry}}
        self.put(env.registry_bucket, "applied.json", body)

    def build(
        self,
        ref: str,
        config_hash: str,
        created: str = "2026-10-09T10:00:00Z",
        version: str = "1.0.0",
    ) -> str:
        self.labels[ref] = {
            deploy.LABEL_CONFIG_HASH: config_hash,
            deploy.LABEL_CREATED: created,
            deploy.LABEL_REVISION: "abc123",
            deploy.LABEL_VERSION: version,
        }
        return ref

    def put(self, bucket: str, name: str, body: dict) -> None:
        current = self.objects.get((bucket, name))
        self.objects[(bucket, name)] = StoredObject(
            json.dumps(body).encode(), (current.generation if current else 0) + 1
        )

    def record(self, env: deploy.Environment, agent: str) -> dict:
        return json.loads(
            self.objects[(env.registry_bucket, f"deployments/{agent}.json")].data
        )

    # --- the Cloud protocol ---
    def read_object(self, bucket: str, name: str) -> StoredObject | None:
        return self.objects.get((bucket, name))

    def write_object(
        self, bucket: str, name: str, data: bytes, if_generation_match: int
    ) -> None:
        current = self.objects.get((bucket, name))
        if (current.generation if current else 0) != if_generation_match:
            raise DeployError("precondition failed")
        self.objects[(bucket, name)] = StoredObject(data, if_generation_match + 1)

    def image_labels(self, ref: str) -> dict[str, str]:
        return self.labels.get(ref, {})

    def get_service(self, project: str, region: str, name: str) -> dict[str, Any]:
        if name not in self.services:
            raise DeployError(f"reading Cloud Run service {name}: 404 not found")
        return {"name": name}

    def set_job_images(
        self, project: str, region: str, name: str, images: dict[str, str]
    ) -> None:
        if name not in self.jobs:
            raise DeployError(f"updating Cloud Run Job {name}: 404 not found")
        for container in self.jobs[name]["template"]["template"]["containers"]:
            container["image"] = images[container["name"]]
        self.updates.append((name, images))
        self.calls.append(f"set {name}")

    def run_job(self, project: str, region: str, name: str) -> None:
        self.calls.append(f"run {name}")
        if name in self.failing_jobs:
            raise DeployError(f"{name}: execution {name}-x7k2p failed; see its logs")

    def get_build(self, project: str, location: str, build_id: str) -> dict[str, Any]:
        return next(b for b in self.builds if b["id"] == build_id)

    def ongoing_builds(
        self,
        project: str,
        location: str,
        trigger_id: str | None = None,
        tag: str | None = None,
    ) -> list[dict[str, Any]]:
        return [
            b
            for b in self.builds
            if (
                tag in b.get("tags", [])
                if tag
                else b.get("buildTriggerId") == trigger_id
            )
            and b["status"] in ("QUEUED", "WORKING")
        ]


@pytest.fixture
def cloud() -> FakeCloud:
    fake = FakeCloud()
    fake.apply(DEV, "bug-fix", "h2", ["h1", "h2"])
    return fake


def ship(
    cloud: FakeCloud,
    n: int,
    config_hash: str = "h2",
    created: str = "2026-10-09T10:00:00Z",
    **kw: Any,
):
    images = {
        "agent": cloud.build(image("bug-fix-agent", n), config_hash, created),
        "broker": cloud.build(image("bug-fix-broker", n), config_hash, created),
    }
    return deploy_agent(cloud, "bug-fix", DEV, images, actor="test", **kw)


def test_deploys_and_records(cloud: FakeCloud) -> None:
    result = ship(cloud, 1)

    assert result.action == "deployed"
    record = cloud.record(DEV, "agents/bug-fix")
    assert record["images"] == result.images
    assert (record["config_hash"], record["revision"], record["history"]) == (
        "h2",
        "abc123",
        [],
    )


def test_waits_for_infra_when_the_shape_is_not_applied(cloud: FakeCloud) -> None:
    with pytest.raises(WaitingForInfra, match="h3"):
        ship(cloud, 1, config_hash="h3")
    assert (DEV.registry_bucket, "deployments/agents/bug-fix.json") not in cloud.objects


def test_waits_for_infra_when_the_agent_is_not_applied(cloud: FakeCloud) -> None:
    with pytest.raises(WaitingForInfra):
        deploy_agent(
            cloud, "new-agent", DEV, {"agent": cloud.build(image("new-agent", 1), "h1")}
        )


def test_refuses_tags(cloud: FakeCloud) -> None:
    with pytest.raises(DeployError, match="digest"):
        deploy_agent(cloud, "bug-fix", DEV, {"agent": f"{REPO}/bug-fix-agent:latest"})


def test_refuses_images_built_for_different_shapes(cloud: FakeCloud) -> None:
    images = {
        "agent": cloud.build(image("bug-fix-agent", 1), "h2"),
        "broker": cloud.build(image("bug-fix-broker", 1), "h1"),
    }
    with pytest.raises(DeployError, match="different shapes"):
        deploy_agent(cloud, "bug-fix", DEV, images)


def test_refuses_images_without_the_label(cloud: FakeCloud) -> None:
    with pytest.raises(DeployError, match="label"):
        deploy_agent(
            cloud,
            "bug-fix",
            DEV,
            {"agent": image("bug-fix-agent", 1), "broker": image("bug-fix-broker", 1)},
        )


def test_the_container_set_must_match_the_runners(cloud: FakeCloud) -> None:
    with pytest.raises(DeployError, match="containers"):
        deploy_agent(
            cloud,
            "bug-fix",
            DEV,
            {"agent": cloud.build(image("bug-fix-agent", 1), "h2")},
        )


def test_redeploying_the_same_images_is_a_no_op(cloud: FakeCloud) -> None:
    ship(cloud, 1)
    assert ship(cloud, 1).action == "unchanged"
    assert cloud.record(DEV, "agents/bug-fix")["history"] == []


def test_an_older_build_does_not_replace_a_newer_one(cloud: FakeCloud) -> None:
    ship(cloud, 2, created="2026-10-09T12:00:00Z")
    with pytest.raises(DeployError, match="--force"):
        ship(cloud, 1, created="2026-10-09T11:00:00Z")
    assert (
        ship(cloud, 1, created="2026-10-09T11:00:00Z", force=True).action == "deployed"
    )


def test_rollback_goes_back_one_deployment_at_a_time(cloud: FakeCloud) -> None:
    first, second, third = (
        ship(cloud, n, created=f"2026-10-09T1{n}:00:00Z").images for n in (1, 2, 3)
    )

    assert deploy_agent(cloud, "bug-fix", DEV, rollback=True).images == second
    assert deploy_agent(cloud, "bug-fix", DEV, rollback=True).images == first
    with pytest.raises(DeployError, match="no earlier deployment"):
        deploy_agent(cloud, "bug-fix", DEV, rollback=True)
    assert cloud.record(DEV, "agents/bug-fix")["images"] == first
    assert third not in [
        h["images"] for h in cloud.record(DEV, "agents/bug-fix")["history"]
    ]


def test_rollback_keeps_earlier_deployments_of_the_same_images(
    cloud: FakeCloud,
) -> None:
    # A, B, C, B again (forced), D: the history is B, C, B, A.
    a, b, c = (
        ship(cloud, n, created=f"2026-10-09T1{n}:00:00Z").images for n in (1, 2, 3)
    )
    ship(cloud, 2, created="2026-10-09T12:00:00Z", force=True)
    ship(cloud, 4, created="2026-10-09T14:00:00Z")

    steps = [
        deploy_agent(cloud, "bug-fix", DEV, rollback=True).images for _ in range(4)
    ]
    assert steps == [b, c, b, a]


def test_rollback_refuses_explicit_images(cloud: FakeCloud) -> None:
    first = ship(cloud, 1).images
    ship(cloud, 2, created="2026-10-09T11:00:00Z")

    with pytest.raises(DeployError, match="takes no images"):
        deploy_agent(cloud, "bug-fix", DEV, first, rollback=True)
    assert cloud.record(DEV, "agents/bug-fix")["images"] != first


@pytest.mark.parametrize(
    "flags",
    [
        ["--image", image("hackbot-api", 1)],
        ["--agent-image", image("bug-fix", 1)],
        ["--broker-image", image("bug-fix-broker", 1)],
    ],
)
def test_rollback_cli_takes_no_images(flags: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["rollback", "bug-fix", "--env", "dev", *flags])
    assert exc.value.code == 2


def test_rollback_onto_a_compatible_older_shape(cloud: FakeCloud) -> None:
    cloud.apply(DEV, "bug-fix", "h1")
    old = ship(cloud, 1, config_hash="h1").images
    # An expand moves the applied shape to h2; h1 stays compatible.
    cloud.apply(DEV, "bug-fix", "h2", ["h1", "h2"])
    ship(cloud, 2, config_hash="h2", created="2026-10-09T11:00:00Z")

    assert deploy_agent(cloud, "bug-fix", DEV, rollback=True).images == old


def test_rollback_is_refused_past_a_contract(cloud: FakeCloud) -> None:
    cloud.apply(DEV, "bug-fix", "h1")
    ship(cloud, 1, config_hash="h1")
    # A contract resets compatible to the new shape alone.
    cloud.apply(DEV, "bug-fix", "h2", ["h2"])
    ship(cloud, 2, config_hash="h2", created="2026-10-09T11:00:00Z")

    with pytest.raises(DeployError, match="contract"):
        deploy_agent(cloud, "bug-fix", DEV, rollback=True)


def test_dry_run_changes_nothing(cloud: FakeCloud) -> None:
    result = ship(cloud, 1, dry_run=True)
    assert result.action == "would be deployed"
    assert (DEV.registry_bucket, "deployments/agents/bug-fix.json") not in cloud.objects


def test_a_concurrent_deploy_is_detected(cloud: FakeCloud) -> None:
    ship(cloud, 1)
    real_read = cloud.read_object

    def stale_read(bucket: str, name: str) -> StoredObject | None:
        stored = real_read(bucket, name)
        if name.startswith("deployments/") and stored:
            return StoredObject(stored.data, stored.generation - 1)
        return stored

    cloud.read_object = stale_read  # type: ignore[method-assign]
    with pytest.raises(DeployError, match="precondition"):
        ship(cloud, 2, created="2026-10-09T11:00:00Z")


def test_promote_records_the_source_environment_images(cloud: FakeCloud) -> None:
    images = ship(cloud, 1).images
    cloud.apply(STAGE, "bug-fix", "h2")

    result = promote(cloud, "agents/bug-fix", DEV, STAGE, actor="test")
    assert (result.action, result.images) == ("deployed", images)
    assert cloud.record(STAGE, "agents/bug-fix")["images"] == images
    assert promote(cloud, "agents/bug-fix", DEV, STAGE).action == "unchanged"


def test_promote_waits_for_infra_in_the_target(cloud: FakeCloud) -> None:
    ship(cloud, 1)
    cloud.apply(STAGE, "bug-fix", "h1")
    with pytest.raises(WaitingForInfra):
        promote(cloud, "agents/bug-fix", DEV, STAGE)


def test_environment_names_match_the_terraform() -> None:
    assert ENVIRONMENTS["dev"].job_name("bug-fix") == "hackbot-agent-bug-fix-dev"
    assert ENVIRONMENTS["prod"].job_name("bug-fix") == "hackbot-agent-bug-fix"
    assert (
        ENVIRONMENTS["stage"].registry_bucket == "moz-fx-hackbot-nonprod-registry-stage"
    )
    assert ENVIRONMENTS["prod"].registry_bucket == "moz-fx-hackbot-prod-registry"
    assert ENVIRONMENTS["stage"].service_name("hackbot-api") == "hackbot-api-stage"
    assert ENVIRONMENTS["prod"].service_name("hackbot-ui") == "hackbot-ui"


# --- Services ----------------------------------------------------------------


@pytest.fixture
def services() -> FakeCloud:
    fake = FakeCloud()
    for env in (DEV, STAGE):
        fake.services |= {
            env.service_name("hackbot-api"),
            env.service_name("hackbot-ui"),
        }
        # The API's migration Job, with a container named like the service's.
        fake.jobs[env.migration_job_name("hackbot-api")] = {
            "template": {
                "template": {
                    "containers": [{"name": "hackbot-api", "image": "placeholder"}]
                }
            }
        }
    return fake


def api_image(cloud: FakeCloud, n: int, created: str = "2026-10-09T10:00:00Z") -> str:
    ref = f"{REPO}/hackbot-api@sha256:{n:064x}"
    # Service images carry no config hash: services have no gate.
    cloud.labels[ref] = {deploy.LABEL_CREATED: created, deploy.LABEL_REVISION: "abc123"}
    return ref


def test_service_deploys_without_a_gate(services: FakeCloud) -> None:
    result = deploy_service(
        services, "hackbot-api", DEV, api_image(services, 1), actor="test"
    )

    assert result.action == "deployed"
    assert result.config_hash is None
    record = services.record(DEV, "services/hackbot-api")
    assert record["images"] == {"hackbot-api": api_image(services, 1)}
    assert (record["runtime"], record["config_hash"]) == ("cloud_run_service", None)


def test_service_refuses_tags(services: FakeCloud) -> None:
    with pytest.raises(DeployError, match="digest"):
        deploy_service(services, "hackbot-api", DEV, f"{REPO}/hackbot-api:latest")


def test_deployables_are_named_by_their_path() -> None:
    assert deploy.split_id("agents/bug-fix") == ("agents", "bug-fix")
    assert deploy.split_id("services/hackbot-api") == ("services", "hackbot-api")
    for bad in ("bug-fix", "jobs/bug-fix", "agents/", "agents/a/b"):
        with pytest.raises(DeployError, match="not a deployable"):
            deploy.split_id(bad)


def test_service_redeploy_is_a_no_op_and_stale_builds_are_refused(
    services: FakeCloud,
) -> None:
    deploy_service(
        services, "hackbot-api", DEV, api_image(services, 2, "2026-10-09T12:00:00Z")
    )
    assert (
        deploy_service(
            services, "hackbot-api", DEV, api_image(services, 2, "2026-10-09T12:00:00Z")
        ).action
        == "unchanged"
    )
    with pytest.raises(DeployError, match="--force"):
        deploy_service(
            services, "hackbot-api", DEV, api_image(services, 1, "2026-10-09T11:00:00Z")
        )


def test_service_rollback_goes_back_one_deployment_at_a_time(
    services: FakeCloud,
) -> None:
    first, second = (
        deploy_service(
            services,
            "hackbot-api",
            DEV,
            api_image(services, n, f"2026-10-09T1{n}:00:00Z"),
        ).images
        for n in (1, 2)
    )
    deploy_service(
        services, "hackbot-api", DEV, api_image(services, 3, "2026-10-09T13:00:00Z")
    )

    assert deploy_service(services, "hackbot-api", DEV, rollback=True).images == second
    assert deploy_service(services, "hackbot-api", DEV, rollback=True).images == first


def test_service_rollback_refuses_an_explicit_image(services: FakeCloud) -> None:
    first = api_image(services, 1, "2026-10-09T11:00:00Z")
    deploy_service(services, "hackbot-api", DEV, first)
    deploy_service(
        services, "hackbot-api", DEV, api_image(services, 2, "2026-10-09T12:00:00Z")
    )

    with pytest.raises(DeployError, match="takes no images"):
        deploy_service(services, "hackbot-api", DEV, first, rollback=True)
    assert services.record(DEV, "services/hackbot-api")["images"] != {
        "hackbot-api": first
    }


def test_promote_dispatches_services(services: FakeCloud) -> None:
    images = deploy_service(services, "hackbot-api", DEV, api_image(services, 1)).images
    result = promote(services, "services/hackbot-api", DEV, STAGE, actor="test")
    assert result.images == images
    assert services.record(STAGE, "services/hackbot-api")["images"] == images


def build(id: str, created: str, status: str = "WORKING", trigger: str | None = "t1"):
    return {
        "id": id,
        "createTime": created,
        "status": status,
        **({"buildTriggerId": trigger} if trigger else {}),
    }


def test_a_build_stops_while_an_older_one_of_its_trigger_runs() -> None:
    fake = FakeCloud()
    fake.builds = [
        build("older", "2026-10-10T13:25:39.093624Z", status="QUEUED"),
        build("this", "2026-10-10T13:25:40Z"),
        build("newer", "2026-10-10T13:26:00Z"),
        build("finished", "2026-10-10T13:00:00Z", status="SUCCESS"),
        build("other-trigger", "2026-10-10T13:00:00Z", trigger="t2"),
    ]
    assert deploy.older_builds(fake, "p", "us-west1", "this") == ["older"]
    assert deploy.older_builds(fake, "p", "us-west1", "older") == []


def test_builds_with_a_tag_take_turns_across_triggers() -> None:
    fake = FakeCloud()
    tagged = {"tags": ["hackbot-prod-release"]}
    fake.builds = [
        {**build("promotion", "2026-10-10T13:00:00Z", trigger="promote"), **tagged},
        {**build("other", "2026-10-10T13:10:00Z", trigger="unrelated")},
        {**build("this", "2026-10-10T13:25:40Z", trigger="rollback"), **tagged},
    ]
    assert deploy.older_builds(
        fake, "p", "us-west1", "this", tag="hackbot-prod-release"
    ) == ["promotion"]
    # Without the tag, only the rollback trigger's own builds count.
    assert deploy.older_builds(fake, "p", "us-west1", "this") == []


def test_a_build_started_by_hand_is_never_stopped() -> None:
    fake = FakeCloud()
    fake.builds = [
        build("older", "2026-10-10T13:00:00Z", trigger=None),
        build("this", "2026-10-10T13:25:40Z", trigger=None),
    ]
    assert deploy.older_builds(fake, "p", "us-west1", "this") == []


D = "sha256:" + "0" * 64


@pytest.mark.parametrize(
    "ref",
    [
        f"evil.example#.us-docker.pkg.dev/x@{D}",
        f"us-west1-docker.pkg.dev@evil.example/x@{D}",
        f"us-docker.pkg.dev:443@evil.example/x@{D}",
        f"user@us-docker.pkg.dev/x@{D}",
        f"us-docker.pkg.dev/x@{D}@evil.example",
        f"us-docker.pkg.dev/x?y@{D}",
        "us-docker.pkg.dev/x@sha256:abc",
    ],
)
def test_malformed_image_references_are_refused(ref: str) -> None:
    with pytest.raises(DeployError, match="not a valid image reference"):
        deploy.split_image(ref)


def test_image_references_split_into_host_path_and_digest() -> None:
    assert deploy.split_image(f"us-west1-docker.pkg.dev/p/r/agent@{D}") == (
        "us-west1-docker.pkg.dev",
        "p/r/agent",
        D,
    )


class SignedIn:
    def identity(self) -> str | None:
        return "someone@mozilla.com"

    def get_build(self, project: str, location: str, build_id: str) -> dict[str, Any]:
        if build_id == "approved":
            return {"approval": {"result": {"approverAccount": "approver@mozilla.com"}}}
        return {}


@pytest.mark.parametrize(
    ("env", "actor"),
    [
        ({"HACKBOT_DEPLOY_ACTOR": "release-bot", "GITHUB_ACTOR": "x"}, "release-bot"),
        ({"GITHUB_ACTOR": "octocat", "BUILD_ID": "b1"}, "github:octocat"),
        # A trigger run by hand leaves the pusher binding unresolved.
        ({"GITHUB_ACTOR": "$(push.pusher.name)", "BUILD_ID": "b1"}, "cloudbuild:b1"),
        ({"GITHUB_ACTOR": "", "BUILD_ID": "b1"}, "cloudbuild:b1"),
        # A build that waited for approval: whoever approved it.
        (
            {"BUILD_ID": "approved", "PROJECT_ID": "p", "LOCATION": "l"},
            "approver@mozilla.com",
        ),
        ({"BUILD_ID": "b1", "PROJECT_ID": "p", "LOCATION": "l"}, "cloudbuild:b1"),
        ({}, "someone@mozilla.com"),
    ],
)
def test_deployed_by(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], actor: str
) -> None:
    for var in (
        "HACKBOT_DEPLOY_ACTOR",
        "GITHUB_ACTOR",
        "BUILD_ID",
        "PROJECT_ID",
        "LOCATION",
    ):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    assert cli._actor(SignedIn()) == actor  # type: ignore[arg-type]


def test_the_record_carries_the_version(cloud: FakeCloud) -> None:
    ship(cloud, 1)
    assert cloud.record(DEV, "agents/bug-fix")["version"] == "1.0.0"


def test_a_release_is_a_version_new_to_the_environment(cloud: FakeCloud) -> None:
    assert deploy.release_needed(cloud, DEV, "agents/bug-fix", "1.0.0") == (True, None)
    ship(cloud, 1)
    assert deploy.release_needed(cloud, DEV, "agents/bug-fix", "1.0.0") == (
        False,
        "abc123",
    )
    assert deploy.release_needed(cloud, DEV, "agents/bug-fix", "1.1.0") == (
        True,
        "abc123",
    )


def test_a_build_waits_for_older_builds_of_its_trigger() -> None:
    fake = FakeCloud()
    fake.builds = [
        build("older", "2026-10-10T13:00:00Z"),
        build("this", "2026-10-10T13:25:40Z"),
    ]
    waited: list[list[str]] = []

    def older_finishes(seconds: float) -> None:
        fake.builds[0]["status"] = "SUCCESS"

    deploy.wait_for_older_builds(
        fake,
        "p",
        "us-west1",
        "this",
        timeout_seconds=60,
        on_wait=waited.append,
        sleep=older_finishes,
    )
    assert waited == [["older"]]


def test_waiting_gives_up_after_the_timeout() -> None:
    fake = FakeCloud()
    fake.builds = [
        build("older", "2026-10-10T13:00:00Z"),
        build("this", "2026-10-10T13:25:40Z"),
    ]
    now = iter([0.0, 30.0, 61.0])
    with pytest.raises(DeployError, match="still running after 60s"):
        deploy.wait_for_older_builds(
            fake,
            "p",
            "us-west1",
            "this",
            timeout_seconds=60,
            sleep=lambda seconds: None,
            clock=lambda: next(now),
        )


def write_agent(root, agent: str, version: str, broker: bool = False) -> None:
    (root / "agents" / agent).mkdir(parents=True)
    (root / "agents" / agent / "VERSION").write_text(f"{version}\n")
    table = (
        '[[deploy.runner]]\nname = "default"\nruntime = "cloud_run_job"\n'
        'cpu = "1"\nmemory = "1Gi"\n'
    )
    if broker:
        table += "[deploy.runner.broker]\n"
    (root / "agents" / agent / "hackbot.toml").write_text(table)


@pytest.fixture
def repo(tmp_path, cloud: FakeCloud):
    """bug-fix 1.0.0 already in stage, test-repair 2.0.0 never deployed."""
    write_agent(tmp_path, "bug-fix", "1.0.0", broker=True)
    write_agent(tmp_path, "test-repair", "2.0.0")
    cloud.apply(STAGE, "bug-fix", "h2")
    deploy_agent(
        cloud,
        "bug-fix",
        STAGE,
        {
            "agent": cloud.build(image("bug-fix-agent", 1), "h2"),
            "broker": cloud.build(image("bug-fix-broker", 1), "h2"),
        },
    )
    return tmp_path


def test_a_push_releases_what_changed_version(cloud: FakeCloud, repo) -> None:
    planned = release.plan(cloud, STAGE, repo, pusher="marco-c")
    assert [(p.name, p.version, p.previous) for p in planned] == [
        ("agents/test-repair", "2.0.0", None)
    ]
    assert planned[0].config_hash and not planned[0].has_broker


@pytest.mark.parametrize("pusher", ["", "$(push.pusher.name)"])
def test_a_build_run_by_hand_releases_regardless(
    cloud: FakeCloud, repo, pusher: str
) -> None:
    planned = release.plan(cloud, STAGE, repo, names=["agents/bug-fix"], pusher=pusher)
    assert [(p.name, p.previous, p.has_broker) for p in planned] == [
        ("agents/bug-fix", "abc123", True)
    ]


@pytest.mark.parametrize(
    ("branch", "expected"),
    [
        ("dev/agents/bug-fix", "agents/bug-fix"),
        ("dev/agents/bug-fix/suhaib-retry", "agents/bug-fix"),
        ("dev/services/hackbot-api/x/y", "services/hackbot-api"),
    ],
)
def test_dev_branches_name_what_to_release(branch: str, expected: str) -> None:
    assert release.from_branch(branch) == expected


@pytest.mark.parametrize(
    "branch", ["master", "dev/agents/", "dev/agents/$(rm)", "dev/other/bug-fix"]
)
def test_other_branches_are_refused(branch: str) -> None:
    with pytest.raises(DeployError, match="expected dev/agents"):
        release.from_branch(branch)


def test_dev_releases_the_branch_always(cloud: FakeCloud, repo) -> None:
    planned = release.plan(
        cloud, DEV, repo, branch="dev/agents/bug-fix/try", pusher="x"
    )
    assert [p.name for p in planned] == ["agents/bug-fix"]


@pytest.mark.parametrize("branch", ["dev/agents/all", "dev/agents/all/try"])
def test_dev_agents_all_releases_every_agent(cloud: FakeCloud, repo, branch) -> None:
    planned = release.plan(cloud, DEV, repo, branch=branch, pusher="x")
    assert [p.name for p in planned] == ["agents/bug-fix", "agents/test-repair"]


def test_dev_services_all_is_refused(cloud: FakeCloud, repo) -> None:
    with pytest.raises(DeployError, match="dev/services/all"):
        release.plan(cloud, DEV, repo, branch="dev/services/all", pusher="x")


def test_plan_lines_round_trip() -> None:
    item = release.Planned("agents/bug-fix", "1.0.0", None, "h2", True)
    assert item.line() == "agents/bug-fix 1.0.0 - h2 broker"
    assert release.Planned.parse(item.line()) == item
    service = release.Planned("services/hackbot-api", "0.2.0", "abc")
    assert release.Planned.parse(service.line()) == service


def test_release_deploys_what_built_and_names_what_failed(
    cloud: FakeCloud, tmp_path
) -> None:
    root, digests = tmp_path / "repo", tmp_path / "digests"
    digests.mkdir()
    write_agent(root, "bug-fix", "1.1.0", broker=True)
    write_agent(root, "test-repair", "2.1.0")
    shape = release.agent_shape(root, "bug-fix")
    digest = config_hash("bug-fix", shape)
    # Dev has applied bug-fix's shape, not test-repair's.
    cloud.apply(DEV, "bug-fix", digest)
    (digests / "bug-fix-agent.digest").write_text(
        cloud.build(image("bug-fix-agent", 2), digest) + "\n"
    )
    (digests / "bug-fix-broker.digest").write_text(
        cloud.build(image("bug-fix-broker", 2), digest) + "\n"
    )
    test_repair = config_hash("test-repair", release.agent_shape(root, "test-repair"))
    (digests / "test-repair-agent.digest").write_text(
        cloud.build(image("test-repair-agent", 2), test_repair) + "\n"
    )
    planned = [
        release.Planned("agents/bug-fix", "1.1.0", None, digest, True),
        release.Planned("agents/test-repair", "2.1.0", None, test_repair, False),
        release.Planned("agents/build-repair", "3.0.0", None, "h3", False),
    ]
    released, failed = release.run(
        cloud, DEV, planned, digests, actor="test", root=root
    )
    assert released == ["agents/bug-fix 1.1.0"]
    assert failed == [
        "agents/test-repair: its shape isn't applied in dev; apply the infra PR, then rerun",
        "agents/build-repair: its images didn't build",
    ]
    record = cloud.record(DEV, "agents/bug-fix")
    assert record["images"]["agent"] == image("bug-fix-agent", 2)
    assert record["shape"] == shape


def test_release_plan_reads_the_build_environment(
    cloud: FakeCloud, repo, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(cli, "GoogleCloud", lambda: cloud)
    monkeypatch.setenv("AGENTS", "bug-fix")
    monkeypatch.setenv("PUSHER", "$(push.pusher.name)")  # a run by hand
    monkeypatch.setenv("BRANCH_NAME", "master")
    plan = tmp_path / "plan.txt"
    with pytest.raises(SystemExit) as exit_:
        cli.app(
            [
                "release-plan",
                "--env",
                "stage",
                "--output",
                str(plan),
                "--root",
                str(repo),
            ]
        )
    assert exit_.value.code == 0
    assert plan.read_text().split()[:3] == ["agents/bug-fix", "1.0.0", "abc123"]


def test_an_api_deploy_migrates_with_the_new_image_first(services: FakeCloud) -> None:
    ref = api_image(services, 1)
    result = deploy_service(services, "hackbot-api", DEV, ref)
    migrate = DEV.migration_job_name("hackbot-api")
    assert migrate == "hackbot-api-migrate-dev"
    assert result.action == "deployed"
    # Only the migration Job: the service is left to the apply that follows.
    assert services.updates == [(migrate, {"hackbot-api": ref})]
    assert services.calls == [f"set {migrate}", f"run {migrate}"]
    assert services.record(DEV, "services/hackbot-api")["images"] == {
        "hackbot-api": ref
    }


def test_a_failed_migration_writes_no_record(
    services: FakeCloud,
) -> None:
    services.failing_jobs.add(DEV.migration_job_name("hackbot-api"))
    with pytest.raises(
        DeployError, match="hackbot-api-migrate-dev: execution .* failed"
    ):
        deploy_service(services, "hackbot-api", DEV, api_image(services, 1))
    assert [name for name, _ in services.updates] == ["hackbot-api-migrate-dev"]
    assert (
        DEV.registry_bucket,
        "deployments/services/hackbot-api.json",
    ) not in services.objects


def test_a_missing_migration_job_fails_the_deploy(services: FakeCloud) -> None:
    del services.jobs[DEV.migration_job_name("hackbot-api")]
    with pytest.raises(DeployError, match="hackbot-api-migrate-dev"):
        deploy_service(services, "hackbot-api", DEV, api_image(services, 1))
    assert services.updates == []


def test_rollback_and_dry_run_never_migrate(services: FakeCloud) -> None:
    deploy_service(
        services, "hackbot-api", DEV, api_image(services, 1, "2026-10-09T10:00:00Z")
    )
    deploy_service(
        services, "hackbot-api", DEV, api_image(services, 2, "2026-10-09T11:00:00Z")
    )
    services.calls.clear()

    deploy_service(
        services,
        "hackbot-api",
        DEV,
        api_image(services, 3, "2026-10-09T12:00:00Z"),
        dry_run=True,
    )
    assert services.calls == []

    result = deploy_service(services, "hackbot-api", DEV, rollback=True)
    assert result.action == "rolled back"
    assert services.calls == []


def test_services_without_migrations_just_deploy(services: FakeCloud) -> None:
    ref = f"{REPO}/hackbot-ui@sha256:{1:064x}"
    services.build(ref, "-")
    deploy_service(services, "hackbot-ui", DEV, ref)
    assert services.calls == []


# --- Runners -----------------------------------------------------------------

DEFAULT = {"name": "default", "runtime": "cloud_run_job", "cpu": "6", "memory": "24Gi"}
ANDROID = {"name": "android", "runtime": "cloud_batch", "machine_type": "n2-standard-8"}


def runner_cloud(*runners: dict[str, Any]) -> FakeCloud:
    """Repro with ``runners`` applied at h1."""
    fake = FakeCloud()
    fake.apply(DEV, "repro", "h1", runners=list(runners))
    return fake


def repro_images(cloud: FakeCloud, n: int, *containers: str) -> dict[str, str]:
    return {c: cloud.build(image(f"repro-{c}", n), "h1") for c in containers}


def test_a_runner_job_name_adds_the_runner() -> None:
    assert DEV.job_name("repro", "default") == "hackbot-agent-repro-dev"
    assert DEV.job_name("repro", "big") == "hackbot-agent-repro--big-dev"
    assert ENVIRONMENTS["prod"].job_name("repro", "big") == "hackbot-agent-repro--big"


def test_a_batch_runner_is_deployed_by_the_record() -> None:
    broker = {"cpu": "1", "memory": "512Mi"}
    cloud = runner_cloud(
        {**DEFAULT, "broker": broker},
        {**ANDROID, "broker": {}},
    )
    images = repro_images(cloud, 1, "agent", "broker")

    result = deploy_agent(cloud, "repro", DEV, images, actor="test")

    assert result.action == "deployed"
    # The record is what the API reads for the Batch runner.
    record = cloud.record(DEV, "agents/repro")
    assert record["images"] == images
    assert record["runtime"] == "cloud_run_job"
    assert record["runners"] == {"default": "cloud_run_job", "android": "cloud_batch"}


def test_a_broker_only_on_a_batch_runner_still_needs_its_image() -> None:
    cloud = runner_cloud(DEFAULT, {**ANDROID, "broker": {}})
    with pytest.raises(DeployError, match=r"runs containers \['agent', 'broker'\]"):
        deploy_agent(cloud, "repro", DEV, repro_images(cloud, 1, "agent"))

    images = repro_images(cloud, 1, "agent", "broker")
    deploy_agent(cloud, "repro", DEV, images, actor="test")
    assert cloud.record(DEV, "agents/repro")["images"] == images


def test_a_service_terraform_does_not_manage_is_refused(services: FakeCloud) -> None:
    with pytest.raises(DeployError, match="hackbot-iu-dev: 404"):
        deploy_service(services, "hackbot-iu", DEV, api_image(services, 1))
    assert not [k for k in services.objects if k[1].startswith("deployments/")]


# --- Prod's promotions and rollbacks -----------------------------------------


def test_a_rollback_steps_the_record_back_without_migrating(
    services: FakeCloud,
) -> None:
    first = deploy_service(
        services, "hackbot-api", DEV, api_image(services, 1, "2026-10-09T10:00:00Z")
    ).images
    deploy_service(
        services, "hackbot-api", DEV, api_image(services, 2, "2026-10-09T11:00:00Z")
    )
    services.updates.clear()
    services.calls.clear()

    result = deploy_service(services, "hackbot-api", DEV, rollback=True)
    assert result.action == "rolled back"
    assert services.updates == []
    assert services.calls == []
    assert services.record(DEV, "services/hackbot-api")["images"] == first


def test_a_promotion_for_a_commit_stage_moved_on_from_is_superseded(
    services: FakeCloud,
) -> None:
    deploy_service(services, "hackbot-api", DEV, api_image(services, 1))
    result = promote(
        services,
        "services/hackbot-api",
        DEV,
        STAGE,
        revision="def456",
    )
    assert result.action == "superseded"
    assert f"run {STAGE.migration_job_name('hackbot-api')}" not in services.calls
    assert (
        STAGE.registry_bucket,
        "deployments/services/hackbot-api.json",
    ) not in services.objects

    result = promote(
        services,
        "services/hackbot-api",
        DEV,
        STAGE,
        revision="abc123",
    )
    assert result.action == "deployed"


def test_promote_writes_what_happened_for_later_steps(
    services: FakeCloud, tmp_path, monkeypatch
) -> None:
    ref = api_image(services, 1)
    services.labels[ref][deploy.LABEL_VERSION] = "1.2.0"
    deploy_service(services, "hackbot-api", DEV, ref)
    monkeypatch.setattr(cli, "GoogleCloud", lambda: services)
    monkeypatch.setenv("HACKBOT_DEPLOY_ACTOR", "test")
    output = tmp_path / "promotion.json"
    args = ["promote", "services/hackbot-api", "--from", "dev", "--to", "stage"]
    args += ["--revision", "abc123", "--output", str(output)]

    with pytest.raises(SystemExit):
        cli.app(args)
    written = json.loads(output.read_text())
    assert written["action"] == "deployed"
    assert written["name"] == "services/hackbot-api"
    assert written["environment"] == "stage"
    assert written["version"] == "1.2.0"


def test_spacelift_apply_skips_a_superseded_promotion(tmp_path) -> None:
    result = tmp_path / "promotion.json"
    result.write_text(json.dumps({"action": "superseded"}))
    with pytest.raises(SystemExit) as done:
        cli.main(["spacelift-apply", "--result", str(result)])
    assert done.value.code == 0


@pytest.mark.parametrize("action", ["deployed", "rolled back", "unchanged"])
def test_spacelift_apply_applies_whatever_was_recorded(tmp_path, action: str) -> None:
    # Unchanged too: a retry after a failed apply finds the record written,
    # and the apply is what's left. Without a stack, it fails.
    result = tmp_path / "promotion.json"
    result.write_text(json.dumps({"action": action}))
    assert cli.main(["spacelift-apply", "--result", str(result)]) == 1


def test_a_rollback_happens_once_per_request(services: FakeCloud) -> None:
    images = [
        deploy_service(
            services,
            "hackbot-api",
            DEV,
            api_image(services, n, f"2026-10-09T1{n}:00:00Z"),
        ).images
        for n in (1, 2, 3)
    ]

    first = deploy.rollback(services, "services/hackbot-api", DEV, request="m1")
    assert first.action == "rolled back"
    assert first.images == images[1]

    # The build is retried after its apply failed: the same request again.
    retry = deploy.rollback(services, "services/hackbot-api", DEV, request="m1")
    assert retry.action == "unchanged"
    assert services.record(DEV, "services/hackbot-api")["images"] == images[1]

    # Another request rolls back further.
    again = deploy.rollback(services, "services/hackbot-api", DEV, request="m2")
    assert again.images == images[0]


def test_a_deploy_after_a_rollback_forgets_its_request(services: FakeCloud) -> None:
    for n in (1, 2):
        deploy_service(
            services,
            "hackbot-api",
            DEV,
            api_image(services, n, f"2026-10-09T1{n}:00:00Z"),
        )
    deploy.rollback(services, "services/hackbot-api", DEV, request="m1")
    deploy_service(
        services, "hackbot-api", DEV, api_image(services, 3, "2026-10-09T13:00:00Z")
    )
    assert "request" not in services.record(DEV, "services/hackbot-api")


# --- Shapes in records -------------------------------------------------------

SHAPE = {
    "runner": [
        {
            "name": "default",
            "runtime": "cloud_run_job",
            "cpu": "1",
            "memory": "1Gi",
            "timeout_seconds": 7200,
            "broker": {"cpu": "1", "memory": "512Mi"},
        }
    ]
}
SHAPE2 = {
    "secret_env": {"WANDB_API_KEY": "wandb-api-key"},  # pragma: allowlist secret
    "runner": [
        {
            "name": "android",
            "runtime": "cloud_batch",
            "machine_type": "n2-standard-8",
            "timeout_seconds": 7200,
            "broker": {},
        },
        {**SHAPE["runner"][0], "memory": "2Gi"},
    ],
}


def ship_shaped(
    cloud: FakeCloud,
    n: int,
    shape: dict[str, Any] | None,
    env: deploy.Environment = DEV,
    built_for: dict[str, Any] | None = None,
    **kw: Any,
):
    digest = config_hash("bug-fix", built_for or shape or SHAPE)
    images = {
        "agent": cloud.build(image("bug-fix-agent", n), digest),
        "broker": cloud.build(image("bug-fix-broker", n), digest),
    }
    return deploy_agent(cloud, "bug-fix", env, images, shape=shape, actor="test", **kw)


def test_without_applied_json_a_shape_change_ships_with_a_release() -> None:
    cloud = FakeCloud()
    ship_shaped(cloud, 1, SHAPE)
    result = ship_shaped(cloud, 2, SHAPE2, force=True)

    assert result.action == "deployed"
    record = cloud.record(DEV, "agents/bug-fix")
    assert record["shape"] == SHAPE2
    assert record["runners"] == {"android": "cloud_batch", "default": "cloud_run_job"}
    assert record["config_hash"] == config_hash("bug-fix", SHAPE2)
    assert record["history"][0]["shape"] == SHAPE


def test_a_rollback_restores_the_shape_with_the_images() -> None:
    cloud = FakeCloud()
    ship_shaped(cloud, 1, SHAPE)
    ship_shaped(cloud, 2, SHAPE2, force=True)

    result = deploy.rollback(cloud, "agents/bug-fix", DEV, actor="test")

    assert result.action == "rolled back"
    record = cloud.record(DEV, "agents/bug-fix")
    assert record["shape"] == SHAPE
    assert record["images"]["agent"] == image("bug-fix-agent", 1)
    assert record["runners"] == {"default": "cloud_run_job"}


def test_without_applied_json_a_shape_is_required() -> None:
    with pytest.raises(DeployError, match="no shape given"):
        ship_shaped(FakeCloud(), 1, None)


def test_a_rollback_refuses_a_deployment_without_a_shape() -> None:
    cloud = FakeCloud()
    ship_shaped(cloud, 2, SHAPE)
    record = cloud.record(DEV, "agents/bug-fix")
    record["history"] = [
        {
            "images": {
                "agent": cloud.build(image("bug-fix-agent", 1), "h1"),
                "broker": cloud.build(image("bug-fix-broker", 1), "h1"),
            },
            "config_hash": "h1",
        }
    ]
    cloud.put(DEV.registry_bucket, "deployments/agents/bug-fix.json", record)

    with pytest.raises(DeployError, match="no shape recorded"):
        deploy.rollback(cloud, "agents/bug-fix", DEV, actor="test")


def test_the_images_must_be_built_for_the_shape() -> None:
    cloud = FakeCloud()
    with pytest.raises(DeployError, match="built for shape"):
        ship_shaped(cloud, 1, SHAPE2, built_for=SHAPE)
    assert (DEV.registry_bucket, "deployments/agents/bug-fix.json") not in cloud.objects


@pytest.mark.parametrize(
    ("shape", "error"),
    [
        ({"runner": [{**SHAPE["runner"][0], "memory_gb": 1}]}, "not a valid shape"),
        ({"runner": [{**SHAPE["runner"][0], "cpu": 1}]}, "canonical"),
        ({"secret_env": {}, **SHAPE}, "canonical"),
    ],
)
def test_a_shape_must_be_valid_and_canonical(shape, error) -> None:
    with pytest.raises(DeployError, match=error):
        ship_shaped(FakeCloud(), 1, shape)


def test_with_applied_json_the_gate_holds_and_the_shape_is_recorded() -> None:
    cloud = FakeCloud()
    cloud.apply(DEV, "bug-fix", config_hash("bug-fix", SHAPE))
    ship_shaped(cloud, 1, SHAPE)
    assert cloud.record(DEV, "agents/bug-fix")["shape"] == SHAPE

    with pytest.raises(WaitingForInfra):
        ship_shaped(cloud, 2, SHAPE2, force=True)


def test_the_same_images_again_add_a_missing_shape() -> None:
    cloud = FakeCloud()
    cloud.apply(DEV, "bug-fix", config_hash("bug-fix", SHAPE))
    ship_shaped(cloud, 1, None, built_for=SHAPE)
    assert "shape" not in cloud.record(DEV, "agents/bug-fix")

    result = ship_shaped(cloud, 1, SHAPE)

    assert result.action == "deployed"
    record = cloud.record(DEV, "agents/bug-fix")
    assert (record["shape"], record["history"]) == (SHAPE, [])


def test_a_promotion_carries_the_shape() -> None:
    cloud = FakeCloud()
    ship_shaped(cloud, 1, SHAPE2)

    result = promote(cloud, "agents/bug-fix", DEV, STAGE, actor="test")

    assert result.action == "deployed"
    assert cloud.record(STAGE, "agents/bug-fix")["shape"] == SHAPE2


def _unshaped_record(cloud: FakeCloud, digest: str, history: list[str]) -> None:
    cloud.put(
        DEV.registry_bucket,
        "deployments/agents/bug-fix.json",
        {
            "images": {"agent": image("bug-fix-agent", 9)},
            "config_hash": digest,
            "history": [
                {"images": {"agent": image("bug-fix-agent", i)}, "config_hash": h}
                for i, h in enumerate(history)
            ],
        },
    )


def test_backfill_adds_the_shape_where_the_hash_matches() -> None:
    cloud = FakeCloud()
    digest = config_hash("bug-fix", SHAPE)
    _unshaped_record(cloud, digest, [digest, "older"])

    report = deploy.backfill_shapes(
        cloud, DEV, {"bug-fix": SHAPE, "test-repair": SHAPE}
    )

    record = cloud.record(DEV, "agents/bug-fix")
    assert record["shape"] == SHAPE
    assert record["history"][0]["shape"] == SHAPE
    assert "shape" not in record["history"][1]
    assert report == [
        "agents/bug-fix: shape added; 1 history entries filled; "
        "1 history entries left without (can't be rolled back to)",
        "agents/test-repair: no record in dev",
    ]
    # Run again, nothing left to do but report.
    assert deploy.backfill_shapes(cloud, DEV, {"bug-fix": SHAPE}) == [
        "agents/bug-fix: has a shape; 1 history entries left without (can't be rolled back to)"
    ]


def test_backfill_skips_a_record_built_for_another_shape() -> None:
    cloud = FakeCloud()
    _unshaped_record(cloud, "other", [])
    generation = cloud.objects[
        (DEV.registry_bucket, "deployments/agents/bug-fix.json")
    ].generation

    [line] = deploy.backfill_shapes(cloud, DEV, {"bug-fix": SHAPE})

    assert line.startswith("agents/bug-fix: skipped: runs shape other")
    assert (
        cloud.objects[
            (DEV.registry_bucket, "deployments/agents/bug-fix.json")
        ].generation
        == generation
    )


def test_backfill_dry_run_writes_nothing() -> None:
    cloud = FakeCloud()
    _unshaped_record(cloud, config_hash("bug-fix", SHAPE), [])

    [line] = deploy.backfill_shapes(cloud, DEV, {"bug-fix": SHAPE}, dry_run=True)

    assert line == "agents/bug-fix: would be shape added"
    assert "shape" not in cloud.record(DEV, "agents/bug-fix")


def test_deploy_cli_records_the_checkouts_shape(tmp_path, monkeypatch) -> None:
    cloud = FakeCloud()
    monkeypatch.setattr(cli, "GoogleCloud", lambda: cloud)
    monkeypatch.setenv("HACKBOT_DEPLOY_ACTOR", "test")
    write_agent(tmp_path, "bug-fix", "1.0.0", broker=True)
    shape = release.agent_shape(tmp_path, "bug-fix")
    digest = config_hash("bug-fix", shape)
    agent = cloud.build(image("bug-fix-agent", 1), digest)
    broker = cloud.build(image("bug-fix-broker", 1), digest)

    with pytest.raises(SystemExit) as exit_:
        cli.main(
            [
                "deploy",
                "agents/bug-fix",
                "--env",
                "dev",
                "--agent-image",
                agent,
                "--broker-image",
                broker,
                "--root",
                str(tmp_path),
            ]
        )

    assert exit_.value.code == 0
    assert cloud.record(DEV, "agents/bug-fix")["shape"] == shape


def test_backfill_shapes_cli(tmp_path, monkeypatch, capsys) -> None:
    cloud = FakeCloud()
    monkeypatch.setattr(cli, "GoogleCloud", lambda: cloud)
    write_agent(tmp_path, "bug-fix", "1.0.0", broker=True)
    shape = release.agent_shape(tmp_path, "bug-fix")
    _unshaped_record(cloud, config_hash("bug-fix", shape), [])

    with pytest.raises(SystemExit) as exit_:
        cli.main(
            [
                "backfill-shapes",
                "--env",
                "dev",
                "--agents-dir",
                str(tmp_path / "agents"),
            ]
        )

    assert exit_.value.code == 0
    assert capsys.readouterr().out == "agents/bug-fix: shape added\n"
    assert cloud.record(DEV, "agents/bug-fix")["shape"] == shape
