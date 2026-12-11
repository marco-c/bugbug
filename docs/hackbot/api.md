# hackbot-api

The control plane. FastAPI on Cloud Run, backed by Cloud SQL Postgres. It is the only
component that knows the agent catalog, and the only writer of run state.

## Endpoints

### Public — `X-API-Key`

| Method | Path                              | Does                                                                 |
| ------ | --------------------------------- | -------------------------------------------------------------------- |
| GET    | `/agents`                         | The catalog, each with its input JSON schema                         |
| POST   | `/agents/{agent}/runs`            | Validate inputs, create a run, start an execution                    |
| GET    | `/runs`                           | List runs; filter by `agent`, `status`, `requested_by`, `dedupe_key` |
| GET    | `/runs/{run_id}`                  | One run: status, inputs, summary, artifacts                          |
| GET    | `/runs/{run_id}/artifacts/{path}` | A short-lived signed GCS download URL                                |
| GET    | `/runs/{run_id}/actions`          | Recorded actions and their apply state                               |
| POST   | `/runs/{run_id}/actions/apply`    | Apply all pending actions (idempotent)                               |
| GET    | `/health`                         | Health check                                                         |

`POST /agents/{agent}/runs` accepts an `X-On-Behalf-Of` header carrying the requesting
user's email, stored as `requested_by` — the caller is a trusted service (the UI), so this
is attribution, not authentication. It also takes a `dedupe_key` query parameter, which
decides whether the request starts a run at all (see [Deduplication](#deduplication)).

Every agent input schema includes `require_review`, which defaults to `false`. When set,
all of the run's actions stay pending for manual approval, including action types the
agent lists in `always_apply_actions`; otherwise, the agent's existing auto-apply policy
decides. The value is stored with the run inputs so it remains available at completion,
but it is not forwarded to the agent environment or prompt. Retriggers preserve the value
because they reuse the original inputs.

Every agent input schema also includes `runner`, which picks where the run executes: one
of the runners in the agent's `[deploy]` table (`hackbot.toml`). It defaults to `default`,
which every agent has and which runs on the agent's own Cloud Run Job. Any other runner is
looked up in the environment's `applied.json` (in the deployment registry), which says
its runtime: a `cloud_run_job` runner runs on the Job `hackbot-agent-<agent>--<runner>`,
a `cloud_batch` one as a Cloud Batch job (see [Cloud Batch runs](#cloud-batch-runs)). A
runner the agent doesn't have is refused with a 422 before any run is created, so the
request can be corrected and sent again under the same `dedupe_key`. The agent gets the value as `HACKBOT_RUNNER` (`HackbotContext.runner`), not
as an input. A key still belongs to one run whatever its runner: a caller that wants a run
per runner puts the runner in the key.

Artifact downloads are restricted to artifacts already listed on the run, which both scopes
the download to that run's prefix and prevents probing unrelated objects.

### Inbound webhooks — their own authentication

| Method | Path                    | Does                                                    |
| ------ | ----------------------- | ------------------------------------------------------- |
| POST   | `/webhooks/phabricator` | `@hackbot` mention on a revision triggers a bug-fix run |
| POST   | `/webhooks/bugzilla`    | `needinfo?` on the bot account triggers a bug-fix run   |
| POST   | `/webhooks/slack`       | Every event Slack sends this app                        |

## Creating a run

```
validate payload against the agent's input schema  ── 422 on mismatch
look up a non-default runner in applied.json        ── 422 if it isn't there
   (Batch: its job spec, and every input under 100 KiB ── 503 / 422)
insert Run(status=pending) and commit              ── the key is now claimed
   ...unless the unique index rejects it           ── 200 + the run that won
mint a V4 signed POST policy scoped to runs/<run_id>/
trigger a Cloud Run Job execution with env overrides on the `agent` container
   (Batch: submit the runner's job, filled in for the run)
store execution_name
```

Env overrides are the run id, the results bucket/prefix/policy, and the inputs mapped from
the schema. If the policy or the trigger fails the run is marked `failed` with the reason and
the caller gets a 502 — a run row always exists, so a failed start is visible rather than
lost.

The insert comes **first**, so a duplicate is turned away before anything is prepared for
it, and it **commits** before the dispatch, so no transaction is held open across a call to
Cloud Run (the pool is 5 plus 5 overflow) and the row survives a crash mid-dispatch. Neither
is what makes deduplication correct, the unique index is. The cost is that a crash in between
leaves a pending run with no execution, which the stale-run sweep finalizes.

### Cloud Batch runs

A run on a `cloud_batch` runner is one Cloud Batch job, `run-<run_id>`, whose name is the
run's `execution_name`. Terraform writes the static part of each Batch runner's job to the
registry, `batch/<agent>--<runner>.json`: the VM (instance template and service account),
the `broker` and `agent` runnables with their shared environment and secrets, the run time
and the state-change notifications. The API adds the images the agent is deployed with
(`deployments/agents/<agent>.json`), the run's environment on the `agent` runnable only,
and `run_id`, `agent` and `runner` labels.

The deployed images are used while they fit the shape Terraform applied (their
`config_hash` is in its `compatible` list in `applied.json`). After a contract, the record
only catches up on the agent's next deploy, so until then a run takes the images Terraform
pinned for the new shape, and fails if there are none.

Batch passes each environment variable to `docker run` as one argument, which Linux caps at
128 KiB, and a job over it can stay queued without ever failing. So a run whose inputs have
a variable over 100 KiB is refused with a 422 before it exists; large inputs belong in GCS.
The signed upload policy covers the job's run time plus `batch_queue_allowance_seconds`
(10 minutes), the time a job can wait for its VM and image. Cancelling a Batch run is not
supported; it ends at its run time.

Known limit: nothing holds a job to that allowance. A job that waits longer for a VM (when
the region is out of quota, say) still runs its full time, so its last uploads can fail
once the policy expires, and the run ends without its summary. A VM usually comes in 2.5 to
3 minutes. The fix is to delete a job that hasn't finished by the run's deadline, which
needs the same support as cancelling, or to give the agent a fresh policy when it starts.

## Deduplication

External triggers fan out: 20 build tasks fail on one push, Phabricator retries a delivery,
a Slack button gets clicked twice. A caller **gives the work a key** with `?dedupe_key=`,
scoped to the agent, and the rule is the whole design:

> a key belongs to one run, for good.

A new run answers `201`. A request whose key another run already holds answers `200` with
that run, which is not an error and needs no handling; `GET /runs?dedupe_key=…` finds it
again later. The key is coalescing rather than a request fingerprint: requests sharing one
may carry different inputs, and the first to arrive is the one that runs.

Recurrence lives in the key, since only the caller knows whether the work may happen again:

| Intent                             | Key                                      |
| ---------------------------------- | ---------------------------------------- |
| Investigate this push exactly once | `push:<project>:<revision>`              |
| ...but let tomorrow try again      | `push:<project>:<revision>:<YYYY-MM-DD>` |
| Handle this delivery exactly once  | `phab-txn:<phid>`, `ni:<flag-id>`        |
| Let this button be pressed once    | `frontend-triage-run:<run-id>`           |
| Always run                         | (omit the parameter)                     |

A run keeps its key whatever becomes of it, a failed dispatch included, so a repeated
trigger gets the failure rather than a silent retry. A transient error therefore spends that
key: key the work differently, or run unkeyed.

## Run states

```
pending ──> running ──> succeeded
                   └──> failed
                   └──> timed_out
```

Terminal status is decided in `finalize_run` from the **execution status** and the
**`summary.json`** together:

| Execution     | `summary.json`   | Result                                |
| ------------- | ---------------- | ------------------------------------- |
| cancelled     | any              | `timed_out`                           |
| any           | missing          | `failed`                              |
| any           | `status != "ok"` | `failed`                              |
| not succeeded | `status == "ok"` | `failed` (exited non-zero despite ok) |
| succeeded     | `status == "ok"` | `succeeded`                           |

Requiring both to agree is deliberate: an OOM kill after a clean `summary.json` write, or a
crash before writing one, both land as failures rather than false successes.

## Completion detection

`GET /runs/{run_id}` is a plain database read. Completion is detected **out of band**:

```
Cloud Run Job execution completes
  → Cloud Logging sink on the `system_event` completion audit log
  → Pub/Sub push
  → POST /internal/events/agent-run-finished
  → finalize_run
```

The completion log fires for success and failure alike, including OOM and crash. The route
only has to identify _which_ run finished — `finalize_run` re-queries the authoritative
execution status rather than trusting the payload. Correlation is on `execution_name`, with
a suffix match as a fallback so a v1/v2 resource-name prefix mismatch doesn't break it.

A Cloud Batch run reports through its job's notifications instead:

```
Cloud Batch job changes state (queued, running, succeeded, failed)
  → JOB_STATE_CHANGED notification on the runner's Pub/Sub topic
  → Pub/Sub push
  → POST /internal/events/batch-job-state-changed
  → finalize_run
```

The job's name is in the message's `JobName` attribute, with the project number where the
run stored the project id; the suffix match on the job id absorbs that. `finalize_run` asks
Batch for the job's state (it tells a Batch job from a Cloud Run execution by its name), so
a queued job stays pending, the stale-run sweep included, and a started one moves to
running.

`finalize_run` is idempotent via `finalized_at`, because push delivery is at-least-once. It
reads `summary.json`, lists the artifacts, sets the terminal state, and publishes
`run.completed`.

## Events

One topic per domain, `<domain>-events` — `agent-run-events` today. Events carry routing
keys as Pub/Sub **attributes** (`event_type`, `agent`, `status`) because subscription
filters can only match attributes, never the body; the JSON body carries the fuller
payload.

Publishing is best-effort and never raises: the `Run` row is durably committed first, so a
lost publish means a delayed downstream reaction, not lost primary state.

`run.completed` currently drives one consumer, `apply-run-actions`. Additional consumers
(notifications, outbound webhooks) get their **own route** named after their own job, and a
new event domain gets its own topic rather than overloading this one — keeping IAM,
retention and schema separable.

## Data model

Two tables, defined in [app/database/models.py](../../services/hackbot-api/app/database/models.py); schema changes go through Alembic
([services/hackbot-api/alembic/](../../services/hackbot-api/alembic/)).

Every API deploy runs `alembic upgrade head` first, with the new image, from a
Cloud Run Job (`hackbot-api-migrate`), and rolls the new code out only if it
succeeds. Migrations are **forward only**:

- A migration runs while the previous release still serves, so it must work
  with that release's code: add columns nullable or with a default, and drop
  things a release later.
- A rollback swaps the image back and never downgrades; the `downgrade()`s drop
  columns and tables, so running one loses data. Fix a bad migration with a
  new one. A deliberate downgrade is a manual, break-glass step (see
  webservices-infra `hackbot/README.md`, Deploys).
- dev is shared: a branch deployed with a new migration moves dev's database
  ahead, and other branches' deploys then fail until dev is downgraded by hand.

**`runs`** is the system of record for a run — its inputs, execution name, summary,
artifacts and terminal state. Listing orders by `created_at desc, run_id desc` rather than
timestamp alone, so offset paging stays stable when two runs share a timestamp.
`dedupe_key` carries one index, `uq_runs_dedupe_key` over `(dedupe_key, agent)`, **unique**:

- **Unique**, because a key names one run for good, so the index is the decision about a
  duplicate trigger rather than a check on one. Runs without a key are unconstrained, since
  Postgres treats each NULL as distinct.
- **`dedupe_key` first**, so the same index answers `GET /runs?dedupe_key=…`, which carries
  no agent. The reverse order would constrain exactly the same thing but only serve lookups
  that name the agent.

**`run_actions`** holds one row per entry in a run's `summary.json` actions, unique on
`(run_id, idx)`, carrying that action's apply state. That uniqueness is what makes replays
idempotent — see [actions.md](actions.md).

## Local development

Commands and the full config reference are in [deployment.md](deployment.md). Two things
specific to this service:

- **The inbound HMAC keys have no defaults**, so a missing one fails at startup rather than
  silently accepting or rejecting deliveries. `SLACK_SIGNING_SECRET` is validated non-blank
  rather than merely present, so `=""` fails too and nothing downstream carries an
  unconfigured case.
- **Signing GCS URLs needs an impersonating credential** —
  `gcloud auth application-default login --impersonate-service-account=<sa>`. See
  [security.md](security.md) for why, and what the deployed service needs instead.
