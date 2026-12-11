"""Tests for POST /agents/{agent_name}/runs: requester attribution and dedupe.

These go through a TestClient rather than calling the handler directly: the
`X-On-Behalf-Of` normalization and the dedupe key live in the parameters'
annotations (`UserEmail` and `DedupeKey` in app/routers/runs.py), so they only
run as part of FastAPI's request handling. The
GCS/Cloud Run collaborators are monkeypatched and the DB session is the shared
`FakeSession`, so no GCP or Postgres is needed.
"""

import json
import uuid
from types import SimpleNamespace

import pytest
from app import batch, gcs, jobs, registry
from app.auth import require_api_key
from app.database.models import Account
from app.schemas import IdentityProvider, RunStatus
from sqlalchemy import Select
from sqlalchemy.dialects import postgresql


@pytest.fixture(autouse=True)
def _stub_gcp(monkeypatch):
    async def fake_policy(run_id, timeout_seconds):
        return {"url": "https://upload.example/", "fields": {"key": "v"}}

    async def fake_trigger(job_name, env, timeout_seconds):
        return "projects/p/locations/l/jobs/j/executions/e"

    monkeypatch.setattr(gcs, "run_prefix", lambda run_id: f"results/{run_id}/")
    monkeypatch.setattr(gcs, "generate_results_policy", fake_policy)
    monkeypatch.setattr(jobs, "trigger_execution", fake_trigger)


def _create(client, headers=None):
    resp = client.post(
        "/agents/bug-fix/runs", json={"bug_id": 1889001}, headers=headers or {}
    )
    assert resp.status_code == 201, resp.text
    return resp


def test_create_run_records_requested_by_from_header(client, db):
    _create(client, {"X-On-Behalf-Of": "someone@mozilla.com"})
    assert db.added.requested_by == "someone@mozilla.com"


def test_create_run_normalizes_requested_by_case_and_whitespace(client, db):
    # Stored lowercased/stripped so the list_runs filter can match exactly.
    _create(client, {"X-On-Behalf-Of": "  Someone@Mozilla.COM  "})
    assert db.added.requested_by == "someone@mozilla.com"


def test_create_run_records_requested_via_from_caller(client, db):
    client.app.dependency_overrides[require_api_key] = lambda: (
        "listener@example.iam.gserviceaccount.com"
    )
    _create(client)
    assert db.added.requested_via == "listener@example.iam.gserviceaccount.com"


def _requester(**identity):
    return json.dumps(identity)


def test_create_run_records_the_account_and_source(client, db):
    _create(
        client,
        {
            "Hackbot-Source": "bugzilla",
            "Hackbot-Requester": _requester(
                provider="bugzilla",
                id="560562",
                nick="josé",
                name="José",
                email="jose@example.com",
            ),
        },
    )

    assert db.account == {
        "identity_provider": "bugzilla",
        "external_id": "560562",
        "nickname": "josé",
        "real_name": "José",
        "email": "jose@example.com",
    }
    assert db.added.account_id == db.account_id
    assert db.added.source == "bugzilla"


def test_create_run_links_the_ui_email_to_a_google_account(client, db):
    _create(client, {"X-On-Behalf-Of": "  Someone@Mozilla.COM  "})

    assert db.account == {
        "identity_provider": "google",
        "external_id": "someone@mozilla.com",
        "nickname": "someone",
        "real_name": None,
        "email": "someone@mozilla.com",
    }
    assert db.added.account_id == db.account_id
    assert db.added.source == "ui"


def test_create_run_reuses_a_returning_persons_account_without_writing_it(client, db):
    db.existing_account = Account(
        id=5,
        identity_provider=IdentityProvider.bugzilla,
        external_id="560562",
        nickname="alice",
    )

    _create(
        client,
        {
            "Hackbot-Source": "bugzilla",
            "Hackbot-Requester": _requester(
                provider="bugzilla", id="560562", nick="alice"
            ),
        },
    )

    assert db.account is None
    assert db.added.account_id == 5


def test_create_run_finds_a_google_account_still_keyed_on_the_email(client, db):
    db.existing_account = Account(
        id=5, identity_provider=IdentityProvider.google, external_id="a@mozilla.com"
    )

    _create(
        client,
        {
            "Hackbot-Requester": _requester(
                provider="google", id="104857362910485736291", email="A@Mozilla.com"
            )
        },
    )

    (lookup,) = [
        stmt
        for stmt in db.statements
        if isinstance(stmt, Select) and Account.__table__ in stmt.columns_clause_froms
    ]
    params = lookup.compile(dialect=postgresql.dialect()).params
    assert ["104857362910485736291", "a@mozilla.com"] in params.values()
    assert db.account is None
    assert db.added.account_id == 5


@pytest.mark.parametrize(
    "requester",
    [
        "not json",
        _requester(provider="bugzilla"),
        _requester(provider="pulse", id="560562"),
    ],
)
def test_create_run_rejects_an_invalid_requester(client, db, requester):
    resp = client.post(
        "/agents/bug-fix/runs",
        json={"bug_id": 1889001},
        headers={"Hackbot-Requester": requester},
    )
    assert resp.status_code == 422
    assert db.added is None


def test_create_run_rejects_an_unknown_source(client):
    resp = client.post(
        "/agents/bug-fix/runs",
        json={"bug_id": 1889001},
        headers={"Hackbot-Source": "pulse"},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize("headers", [{}, {"X-On-Behalf-Of": "   "}])
def test_create_run_leaves_run_unattributed_without_header(client, db, headers):
    # Automation (e.g. the Phabricator webhook) omits the header entirely; a
    # blank one must not land as an empty-string requester either.
    _create(client, headers)
    assert db.added.requested_by is None


# --- deduplication ---


def _holding_run():
    """A run already holding the key, as the dedupe lookup would return it."""
    return SimpleNamespace(
        run_id=uuid.uuid4(),
        agent="bug-fix",
        status=RunStatus.running.value,
        dedupe_key="push:autoland:abc",
    )


def _create_keyed(client, key="push:autoland:abc"):
    return client.post(
        "/agents/bug-fix/runs",
        json={"bug_id": 1889001},
        params={"dedupe_key": key},
    )


def _lose_the_key(db, winner):
    """Make the next insert lose the key to `winner`, as the index would.

    ON CONFLICT DO NOTHING writes nothing and returns nothing, and the run that
    won the key is there to be read afterwards, which is the only way a request
    collapses.
    """
    db.conflict = True
    db.matches = [winner]


def test_keyed_request_records_the_key_on_the_new_run(client, db):
    # Stripped, so the same name spelled with stray whitespace is the same name.
    assert _create_keyed(client, key="  push:autoland:abc  ").status_code == 201
    assert db.added.dedupe_key == "push:autoland:abc"


def test_keyed_request_is_answered_with_the_run_holding_the_key(client, db):
    winner = _holding_run()
    _lose_the_key(db, winner)

    resp = _create_keyed(client)

    # 200, not 201: this request created nothing.
    assert resp.status_code == 200, resp.text
    assert resp.json()["run_id"] == str(winner.run_id)
    # Nothing of ours was written, and skipping the conflict rather than raising
    # it leaves the transaction usable, so there is nothing to roll back either.
    assert db.commits == 0
    assert db.rollbacks == 0
    # The run handed back is looked up by agent as well as by key: two agents
    # may hold the same key, and the other one's run is a different answer.
    lookup = str(db.stmt.compile(compile_kwargs={"literal_binds": True}))
    assert "runs.agent = 'bug-fix'" in lookup
    assert "runs.dedupe_key = 'push:autoland:abc'" in lookup


def test_deduplicated_request_still_saves_a_new_requesters_account(client, db):
    _lose_the_key(db, _holding_run())

    resp = client.post(
        "/agents/bug-fix/runs",
        json={"bug_id": 1889001},
        params={"dedupe_key": "push:autoland:abc"},
        headers={"Hackbot-Requester": _requester(provider="bugzilla", id="560562")},
    )

    assert resp.status_code == 200, resp.text
    assert db.account["external_id"] == "560562"
    # No run was claimed, so this commit is the account's.
    assert db.commits == 1


@pytest.mark.parametrize(
    ("module", "attr"),
    [(gcs, "generate_results_policy"), (jobs, "trigger_execution")],
)
def test_a_run_that_cannot_start_records_why_and_keeps_its_key(
    client, db, monkeypatch, module, attr
):
    # Both happen after the claim, so both are one failure to a caller: the run
    # exists, says why, and holds its name still, so a repeated trigger gets the
    # failure rather than quietly starting the work again.
    async def fail(*_a, **_k):
        raise RuntimeError("no quota")

    monkeypatch.setattr(module, attr, fail)

    assert _create_keyed(client).status_code == 502
    assert db.added.status == RunStatus.failed.value
    assert "no quota" in db.added.error
    assert db.added.dedupe_key == "push:autoland:abc"


@pytest.mark.parametrize("raw", ["", "   ", "x" * 500])
def test_an_unusable_dedupe_key_is_rejected(client, db, raw):
    # Blank is not taken as "no key": a caller that built a name out of a value
    # it did not have is told, rather than every such caller sharing the empty
    # name.
    assert _create_keyed(client, key=raw).status_code == 422
    assert db.added is None


# --- chained runs ---


def _parent(**fields):
    defaults = {
        "agent": "test-repair",
        "status": RunStatus.succeeded.value,
        "artifacts": [],
    }
    return SimpleNamespace(run_id=uuid.uuid4(), **{**defaults, **fields})


def _chain(client, db, monkeypatch, parent):
    async def get(model, key):
        return parent if parent and key == parent.run_id else None

    async def fake_urls(run_id, names, expiration_seconds):
        return {name: f"https://get.example/{run_id}/{name}" for name in names}

    envs = []

    async def fake_trigger(job_name, env, timeout_seconds):
        envs.append(env)
        return "projects/p/locations/l/jobs/j/executions/e"

    monkeypatch.setattr(db, "get", get)
    monkeypatch.setattr(gcs, "generate_artifact_download_urls", fake_urls)
    monkeypatch.setattr(jobs, "trigger_execution", fake_trigger)
    parent_run_id = parent.run_id if parent else uuid.uuid4()
    resp = client.post(
        "/agents/test-repair-fix/runs", json={"parent_run_id": str(parent_run_id)}
    )
    return resp, envs


def test_a_chained_run_gets_signed_urls_for_its_parents_artifacts(
    client, db, monkeypatch
):
    parent = _parent(artifacts=[{"name": "verdict.json"}])

    resp, envs = _chain(client, db, monkeypatch, parent)

    assert resp.status_code == 201, resp.text
    assert envs[0]["PARENT_RUN_ID"] == str(parent.run_id)
    assert json.loads(envs[0]["PARENT_ARTIFACTS"]) == {
        "verdict.json": f"https://get.example/{parent.run_id}/verdict.json"
    }


def test_a_chained_run_needs_a_succeeded_parent(client, db, monkeypatch):
    resp, envs = _chain(
        client, db, monkeypatch, _parent(status=RunStatus.running.value)
    )

    assert resp.status_code == 422
    assert "has not succeeded" in resp.text
    assert envs == []


def test_a_chained_run_needs_an_existing_parent(client, db, monkeypatch):
    resp, envs = _chain(client, db, monkeypatch, None)

    assert resp.status_code == 422
    assert "Unknown parent run" in resp.text
    assert db.added is None
    assert envs == []


def test_an_unchained_run_gets_no_parent_artifacts(client, db, monkeypatch):
    envs = []

    async def fake_trigger(job_name, env, timeout_seconds):
        envs.append(env)
        return "projects/p/locations/l/jobs/j/executions/e"

    monkeypatch.setattr(jobs, "trigger_execution", fake_trigger)
    _create(client)
    assert "PARENT_ARTIFACTS" not in envs[0]


# --- Runners -------------------------------------------------------------------


@pytest.fixture
def triggered(monkeypatch):
    """Records each execution started: (job name, env)."""
    calls = []

    async def fake_trigger(job_name, env, timeout_seconds):
        calls.append((job_name, env))
        return "projects/p/locations/l/jobs/j/executions/e"

    monkeypatch.setattr(jobs, "trigger_execution", fake_trigger)
    return calls


BATCH_SPEC = {
    "taskGroups": [
        {
            "taskCount": 1,
            "taskSpec": {
                "runnables": [
                    {
                        "displayName": "broker",
                        "background": True,
                        "container": {"options": "--network=host"},
                    },
                    {
                        "displayName": "agent",
                        "container": {"options": "--device=/dev/kvm --network=host"},
                        "environment": {"variables": {"SHARED": "from-terraform"}},
                    },
                ],
                "maxRunDuration": "10800s",
                "maxRetryCount": 0,
            },
        }
    ],
    "allocationPolicy": {"instances": [{"instanceTemplate": "t"}]},
}


@pytest.fixture
def registry_state(monkeypatch):
    """What the registry holds: bug-fix's applied runners, specs and images."""
    state = {
        "runners": {
            "default": {"name": "default", "runtime": "cloud_run_job"},
            "big": {"name": "big", "runtime": "cloud_run_job"},
            "android": {"name": "android", "runtime": "cloud_batch"},
        },
        "specs": {"android": BATCH_SPEC},
        "images": {"agent": "agent@sha256:a", "broker": "broker@sha256:b"},
    }

    async def applied_runner(agent, runner):
        return state["runners"].get(runner) if agent == "bug-fix" else None

    async def batch_job_spec(agent, runner):
        return state["specs"].get(runner)

    async def deployed_images(agent):
        return state["images"]

    monkeypatch.setattr(registry, "applied_runner", applied_runner)
    monkeypatch.setattr(registry, "batch_job_spec", batch_job_spec)
    monkeypatch.setattr(registry, "deployed_images", deployed_images)
    return state


@pytest.fixture
def submitted(monkeypatch):
    """Records each Batch job submitted: (job id, job)."""
    calls = []

    async def fake_submit(job_id, job):
        calls.append((job_id, job))
        return f"projects/p/locations/l/jobs/{job_id}"

    monkeypatch.setattr(batch, "submit", fake_submit)
    return calls


def test_a_run_without_a_runner_goes_to_the_default_job(client, db, triggered):
    _create(client)

    [(job_name, env)] = triggered
    assert job_name == "hackbot-agent-bug-fix"
    assert env["HACKBOT_RUNNER"] == "default"
    assert db.added.inputs["runner"] == "default"


def test_a_run_on_a_runner_goes_to_its_job(client, db, triggered, registry_state):
    resp = client.post("/agents/bug-fix/runs", json={"bug_id": 1, "runner": "big"})

    assert resp.status_code == 201, resp.text
    [(job_name, env)] = triggered
    assert job_name == "hackbot-agent-bug-fix--big"
    assert env["HACKBOT_RUNNER"] == "big"
    # A platform field: the agent gets it as HACKBOT_RUNNER, not as an input.
    assert "RUNNER" not in env
    assert db.added.inputs["runner"] == "big"


def test_a_runner_the_agent_lacks_is_refused_before_a_run_exists(
    client, db, triggered, registry_state
):
    resp = client.post(
        "/agents/bug-fix/runs",
        json={"bug_id": 1, "runner": "gpu"},
        params={"dedupe_key": "some-key"},
    )

    assert resp.status_code == 422
    assert "has no runner 'gpu'" in resp.text
    assert db.added is None
    assert triggered == []


def test_the_runner_lookup_comes_before_any_query(client, db, triggered, monkeypatch):
    # A network call, so no transaction is held across it: it runs before the
    # parent run is read, which then refuses the unknown parent.
    looked_up = []

    async def applied_runner(agent, runner):
        looked_up.append((agent, runner))
        return {"name": runner, "runtime": "cloud_run_job"}

    monkeypatch.setattr(registry, "applied_runner", applied_runner)
    resp = client.post(
        "/agents/test-repair-fix/runs",
        json={"parent_run_id": str(uuid.uuid4()), "runner": "big"},
    )

    assert looked_up == [("test-repair-fix", "big")]
    assert resp.status_code == 422
    assert "Unknown parent run" in resp.text


@pytest.mark.parametrize("runner", ["Big", "big--x", "a" * 21, ""])
def test_a_malformed_runner_name_is_refused(client, db, triggered, runner):
    resp = client.post("/agents/bug-fix/runs", json={"bug_id": 1, "runner": runner})

    assert resp.status_code == 422
    assert db.added is None


def test_a_batch_runner_submits_a_batch_job(
    client, db, triggered, registry_state, submitted
):
    resp = client.post("/agents/bug-fix/runs", json={"bug_id": 7, "runner": "android"})

    assert resp.status_code == 201, resp.text
    assert triggered == []
    [(job_id, job)] = submitted
    run_id = str(db.added.run_id)
    assert job_id == f"run-{run_id}"
    assert db.added.execution_name == f"projects/p/locations/l/jobs/run-{run_id}"

    broker, agent = job["taskGroups"][0]["taskSpec"]["runnables"]
    assert broker["container"]["imageUri"] == "broker@sha256:b"
    assert agent["container"]["imageUri"] == "agent@sha256:a"
    # The run's environment goes on the agent, next to Terraform's, and never
    # on the broker.
    variables = agent["environment"]["variables"]
    assert variables["SHARED"] == "from-terraform"
    assert variables["BUG_ID"] == "7"
    assert variables["HACKBOT_RUNNER"] == "android"
    assert variables["RUN_ID"] == run_id
    assert "environment" not in broker
    assert job["labels"] == {"run_id": run_id, "agent": "bug-fix", "runner": "android"}
    # The spec the registry handed over is left as it was.
    assert (
        "imageUri"
        not in BATCH_SPEC["taskGroups"][0]["taskSpec"]["runnables"][1]["container"]
    )


def test_a_batch_runs_upload_policy_covers_its_queue_and_run_time(
    client, db, monkeypatch, registry_state, submitted
):
    timeouts = []

    async def fake_policy(run_id, timeout_seconds):
        timeouts.append(timeout_seconds)
        return {"url": "https://upload.example/", "fields": {"key": "v"}}

    monkeypatch.setattr(gcs, "generate_results_policy", fake_policy)
    client.post("/agents/bug-fix/runs", json={"bug_id": 7, "runner": "android"})

    assert timeouts == [10800 + 600]


def test_an_input_too_large_for_batch_is_refused_before_a_run_exists(
    client, db, registry_state, submitted
):
    resp = client.post(
        "/agents/bug-fix/runs",
        json={
            "bug_id": 7,
            "runner": "android",
            "revision_id": 1,
            "comment": "x" * (101 * 1024),
        },
    )

    assert resp.status_code == 422
    assert "COMMENT" in resp.text
    assert db.added is None
    assert submitted == []


def test_a_batch_runner_without_a_spec_is_unavailable(
    client, db, registry_state, submitted
):
    registry_state["specs"] = {}

    resp = client.post("/agents/bug-fix/runs", json={"bug_id": 7, "runner": "android"})

    assert resp.status_code == 503
    assert db.added is None


def test_a_batch_run_with_no_fitting_images_fails_visibly(
    client, db, registry_state, submitted
):
    registry_state["images"] = None

    resp = client.post("/agents/bug-fix/runs", json={"bug_id": 7, "runner": "android"})

    assert resp.status_code == 502
    assert db.added.status == RunStatus.failed.value
    assert "no deployed images that fit its applied shape" in db.added.error
    assert submitted == []
