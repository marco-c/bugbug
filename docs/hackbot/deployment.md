# Deployment and configuration

Everything runs on GCP in a Hackbot-only project.

| Component                | Runs as                                               | Deployed by                                                                                  |
| ------------------------ | ----------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `hackbot-api`            | Cloud Run **service** + Cloud SQL Postgres            | Outside this repo                                                                            |
| Agents                   | Cloud Run **Job**, one per agent                      | Outside this repo                                                                            |
| Event wiring             | Logging sink, Pub/Sub topic + subscriptions, Eventarc | Outside this repo                                                                            |
| `hackbot-ui`             | Cloud Run **service**                                 | [services/hackbot-ui/deploy.sh](../../services/hackbot-ui/deploy.sh)                         |
| `hackbot-pulse-listener` | Cloud Run **worker pool** (no HTTP)                   | [services/hackbot-pulse-listener/deploy.sh](../../services/hackbot-pulse-listener/deploy.sh) |

**Only the UI and listener have deploy scripts in this repository.** Provisioning for the
API, the agent Jobs, and the event plumbing lives elsewhere; code comments referring to a
`deploy-events.sh` refer to that external tooling. If you add a component here, add its
deploy script alongside it and list it above.

Both scripts follow the same pattern: build, push to Artifact Registry, then deploy —
creating a dedicated least-privilege service account and granting it
`secretmanager.secretAccessor` on only the secrets it reads. Secret values are read from
env (so `source .env` works) and used only to seed a secret that does not exist yet —
existing secrets are never overwritten. Rotate with `gcloud secrets versions add`.

## The agent Job shape

An agent's Job manifest declares one or two containers per task, built as separate targets
of the same Dockerfile:

- **`agent`** — `python -m hackbot_agents.<name>`. No credentials. Receives the
  per-execution env overrides.
- **`broker`** (when the agent needs credentialed reads) —
  `python -m hackbot_agents.<name>.broker`. Holds the API keys, fully configured at deploy
  time, and is never touched by per-execution overrides.

The container name `agent` is what per-execution overrides target, so it must match.
`task_count=1`, timeout from `JOB_EXECUTION_TIMEOUT_SECONDS` (default 8h). `hackbot.toml` is
copied into the image's working directory, where the runtime discovers it.

Registering the agent in `AGENT_REGISTRY` requires the Job to exist under the `job_name`
given there.

The agent's infrastructure is declared in its own `hackbot.toml`, under `[deploy]`, and
applied by Terraform in mozilla/webservices-infra. `[deploy]` holds the agent's secrets and
one or more **runners** (`[[deploy.runner]]`), the places a run can execute, each with its
own runtime, sizing, timeout, workspace and broker. Every agent has a runner called
`default`, whose Job is the `hackbot-agent-<name>` above; another `cloud_run_job` runner gets
the Job `hackbot-agent-<name>--<runner>`. Images ship separately and never need an infra PR;
one build serves every runner. See [tools/hackbot-deploy](../../tools/hackbot-deploy/README.md).

## Cloud Batch runners

A `cloud_batch` runner runs each job on its own VM, discarded after the run. The same two
containers run as Batch runnables: the broker as a background runnable, then the agent.
What follows was measured in hackbot-dev (us-west1, n2-standard-8, December 2026) with an
Android emulator in the agent container.

What infra provides (the template and job spec per runner, the rest shared):

- An instance template, `hackbot-agent-<agent>--<runner><suffix>`, with the runner's
  `machine_type`, nested virtualization when `nested_virtualization = true`, the subnet
  and no external IP. The stock `batch-debian-12-official` image is enough for `/dev/kvm`;
  custom VM images (`host_image`) aren't supported yet.
- The agent account (`hackbot-agent-job`) as the VM's service account, as on Cloud Run, so
  federation to model providers works unchanged. It gains `roles/logging.logWriter`,
  `roles/batch.agentReporter` and `roles/serviceusage.serviceUsageConsumer` (without it,
  Batch can't send notifications), and read on the image repository: a Batch VM pulls
  images as it, where Cloud Run pulls as its service agent. It already reads the agent's
  and broker's secrets.
- A VPC subnet with Private Google Access, since the VMs get no external IP, and Cloud NAT
  for everything else the containers reach on the internet.
- A Pub/Sub topic for job state changes, which the Batch service agent (created by infra,
  since Google only creates it on first use) can publish to, with a push subscription to
  hackbot-api's `/internal/events/batch-job-state-changed`.
- The runner's **job spec** in the registry bucket, `batch/<agent>--<runner>.json`: a Batch
  `Job` (camelCase JSON, as the API takes it) with everything but the run's own parts:
  - one task group, `taskCount` 1, `maxRetryCount` 0, `maxRunDuration` the runner's
    `timeout_seconds` (`"7200s"`), and `computeResource` the VM's size (Batch's default is
    2 vCPU and 2000 MiB);
  - a `broker` runnable (when the runner has a broker), `background: true`, then an `agent`
    one, each with its shared environment and `secretVariables`, and no image;
  - `--network=host` on both containers (by default each gets its own network namespace,
    and the agent can't reach the broker on localhost), and `--device=/dev/kvm` on the
    agent only with nested virtualization (without it, the container doesn't start and the
    job fails within seconds);
  - `allocationPolicy` naming the instance template and its service account (Batch refuses
    a job whose account differs from the template's), and `logsPolicy` to Cloud Logging;
  - a `JOB_STATE_CHANGED` notification to the topic.
- For hackbot-api's account: `roles/batch.jobsEditor`, `roles/iam.serviceAccountUser` on
  the agent account, and read access to the registry bucket.

What hackbot-api adds when it submits a job (see [api.md](api.md#cloud-batch-runs)): the
images from the agent's deployment record, the run's environment on the `agent` runnable,
and labels. It refuses a run with an input over 100 KiB: each variable becomes a single
`docker run` argument, and Linux refuses longer ones (a 256 KB variable failed in the spike,
and a 4 MB one left the job in SCHEDULED indefinitely). It matches notifications to runs by
job id, since their `JobName` uses the project number.

An agent whose `hackbot.toml` declares a broker waits for it to come up, since Batch starts
the next runnable without waiting for the background one to be ready (about 2 seconds in
the spike).

Timing: about 2.5 to 3 minutes from submitting the job to the agent running, mostly VM boot
and the image pull (64 seconds for a 5.2 GB image). The Android emulator then boots in
about 40 seconds.

Batch logs the full `docker run` command it builds, with secret and env values; see
[security.md](security.md#cloud-batch-runners).

## Environments

`ENVIRONMENT` (`development` / `production`) selects the Sentry environment and, in the
listener, the Pulse queue name — both local and prod authenticate as the same Pulse user, so
the queue name must vary or the two consumers steal each other's messages.

Weave tracing has its own per-environment projects (`hackbot-prod`, `hackbot-dev`,
`hackbot-test`) selected by `WEAVE_PROJECT` — see [tracing.md](tracing.md).

## Configuration reference

Every service parses its config once with `pydantic-settings`, so its `Settings` class is
the authoritative list of what it reads — defaults included, which is the part that drifts
fastest:

| Service                  | Read the config from                                                                                                                 |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `hackbot-api`            | [services/hackbot-api/app/config.py](../../services/hackbot-api/app/config.py)                                                       |
| `hackbot-pulse-listener` | [services/hackbot-pulse-listener/app/config.py](../../services/hackbot-pulse-listener/app/config.py)                                 |
| `hackbot-ui`             | [services/hackbot-ui/.env.example](../../services/hackbot-ui/.env.example)                                                           |
| Agent containers         | [libs/hackbot-runtime/hackbot_runtime/context.py](../../libs/hackbot-runtime/hackbot_runtime/context.py) + the agent's `AgentInputs` |

Two things those files do not tell you:

- **Nested models bind from prefixed vars**, splitting on the first underscore only:
  `PHABRICATOR_API_KEY` → `phabricator.api_key`, `WEBHOOK_SECRET` → `webhook.secret`,
  `BUGZILLA_WEBHOOK_SECRET` → `bugzilla_webhook.secret`, `SLACK_SIGNING_SECRET` →
  `slack.signing_secret`.
- **An agent container's env arrives from three places.** Per-execution overrides from the
  API (`RUN_ID`, the results bucket/prefix/policy, one var per input-schema field, and
  `PARENT_ARTIFACTS` for a chained run); static
  Job env fixed at deploy time (`BROKER_URL`, `SOURCE_REPO`, the Anthropic federation ids,
  `OPENAI_FEDERATION_RULE_ID`, `OTARI_FEDERATION_RULE_ID`, `WEAVE_PROJECT`); and local-only
  fallbacks (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OTARI_API_KEY`, `WANDB_API_KEY`,
  `ARTIFACTS_DIR`). Only the first
  varies per run.

The listener also honours `DRY_RUN=true`, which logs intended calls without POSTing them.

## Running locally

The repo is a `uv` workspace (`agents/*`, `libs/*`, `services/*`, `tools/*`), so everything shares one
lockfile.

**An agent**, exactly as it ships, via its `compose.yml`:

```bash
# .env at the repo root: ANTHROPIC_API_KEY, BUGZILLA_API_URL, BUGZILLA_API_KEY, ...
BUG_ID=1234567 docker compose up bug-fix-agent --build
```

Compose starts the broker alongside the agent, just like the Job does. With no upload
policy configured, `summary.json`, logs, attachments and the source patch are written to
`~/hackbot/artifacts/<run_id>` on the host under the same keys they'd have in GCS. Apply the
agent's changes with `git am changes/changes.patch`.

Add a new agent's `compose.yml` to the root `docker-compose.yml` `include:` list.

**The services:**

```bash
uv run --package hackbot-api uvicorn app.main:app --reload
uv run --package hackbot-pulse-listener python -m app
cd services/hackbot-ui && npm install && npm run dev
```

**Tests:**

```bash
uv run pytest libs/hackbot-runtime/tests
uv run --package hackbot-api pytest services/hackbot-api/tests
uv run --package hackbot-pulse-listener pytest services/hackbot-pulse-listener/tests
```

## Observability

- **Traces** — Weave, one project per environment. [tracing.md](tracing.md).
- **Errors** — Sentry, per service, tagged with environment and release.
- **Logs** — Cloud Logging. The same completion logs that drive finalization are the record
  of every execution.
- **Run history** — the `runs` and `run_actions` tables are the system of record, queryable
  through `GET /runs`.
