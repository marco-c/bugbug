# Trust boundaries

The central constraint: **an agent container is the least trusted component in the system.**
It runs model-directed code against untrusted input (bug reports, review comments, CI logs),
so it is given no durable credential and no ability to change anything directly.

## What the agent container can and cannot do

| Can                                                       | Cannot                                     |
| --------------------------------------------------------- | ------------------------------------------ |
| Read Bugzilla / Phabricator via the broker's loopback URL | Hold or read a Bugzilla or Phabricator key |
| Call Anthropic with a short-lived federated token         | Hold a long-lived Anthropic API key        |
| Write objects under its own run's GCS prefix              | Read or write another run's objects        |
| Edit its own ephemeral checkout                           | Push anywhere, or land anything            |
| _Record_ a Bugzilla comment or Phabricator revision       | Actually post one                          |

Each of those is a different mechanism.

## The broker sidecar

An agent that needs credentialed reads ships a second container from the same image. The
broker holds the third-party API keys (Secret Manager-backed, configured at deploy time) and
exposes them as capabilities over loopback (`BROKER_URL`, e.g. `http://127.0.0.1:8765`):

- `/{bugzilla,phabricator}/mcp` — read-only MCP tool servers, live during the run.
- `GET /phabricator/revision/{id}/patch` — a revision's base commit and raw diff, so a
  follow-up run can reproduce the revision's tree without a Conduit key.
- `/phabricator/api` — a Conduit proxy allow-listing a few read methods and substituting
  the real key, for agent code that has to call Conduit directly (`uplift-resolve` fetches each
  source's raw diff this way before rendering its prompt).

It exposes only what a run legitimately needs, and only reads — every write goes through the
recorded-actions path instead. **Per-execution env overrides target the `agent` container by
name**, which is what stops a run's inputs from reaching or altering the broker's
environment.

Today `bug-fix`, `build-repair`, `frontend-triage`, `gecko-triage`, `perf-fix-scout`, `autowebcompat-repro`,
`autowebcompat-diagnosis`, `autowebcompat-etp` and `uplift-resolve` run a broker.
`test-repair` reaches an MCP server via an injected `BUGZILLA_MCP_URL` instead, and
`test-plan-generator` needs no credentialed reads at all. The invariant holds in every case:
**the key is never in the agent container.**

## Workload Identity Federation

Anthropic, OpenAI and W&B all accept a Google-signed OIDC identity token exchanged for a
short-lived access token, so none needs a static key in the container. The runtime sets up
federation only for the model providers in the agent's `[[llm_provider]]` (Anthropic by
default), and for W&B in every agent.

The runtime fetches that token from the GCP metadata server, writes it to a private file the
SDK reads, and keeps refreshing it in the background — Google tokens outlive neither a long
run nor a single exchange, so the file has to stay fresh for the whole run
([hackbot_runtime/wif.py](../../libs/hackbot-runtime/hackbot_runtime/wif.py)).
Weave also caches the W&B access token past the point W&B accepts it, so each refresh drops
that cache too.

Federation is enabled by the presence of `ANTHROPIC_FEDERATION_RULE_ID`. An
`ANTHROPIC_API_KEY` set _alongside_ it is refused with an error, because the key would take
precedence and silently shadow federation. The token's audience defaults to
`https://api.anthropic.com` and can be overridden with `ANTHROPIC_AUDIENCE`.

OpenAI federation is enabled by the presence of `OPENAI_FEDERATION_RULE_ID`, which exposes
the token through `OPENAI_IDENTITY_TOKEN_FILE`. The token's audience defaults to
`https://api.openai.com/v1` and can be overridden with `OPENAI_WIF_AUDIENCE`. Here WIF has
precedence over an `OPENAI_API_KEY`, so a leftover key only logs a warning.

otari, the gateway `dataset-eval`'s open-model harnesses use, federates the same way when
`OTARI_FEDERATION_RULE_ID` is set. Those harnesses read a static key once, so they reach
otari through a local proxy that exchanges the identity token and puts a fresh access token
on every request
([otari_wif.py](../../agents/dataset-eval/hackbot_agents/dataset_eval/prompt_executor/harnesses/otari_wif.py)).

## The signed upload policy

An agent has **no GCP write identity for results** (in an environment with a `cloud_batch`
runner, its account has three narrow roles that write nothing of a run's, see
[Cloud Batch runners](#cloud-batch-runners)). Its only write capability for results is a V4
signed GCS POST policy minted per run by hackbot-api and passed in as env:

- `starts-with $key, runs/<run_id>/` — cannot write outside its own prefix.
- `content-length-range 0..5 GiB`.
- Expires at the job timeout plus a grace window.

Downloads for humans work the same way in reverse: hackbot-api mints a short-lived signed
GET URL for one artifact, and only for an artifact already listed on the run. The bucket is
never public.

On Cloud Run the API has no private key to sign with (the metadata server gives tokens
only), so it wraps its own credentials with `impersonated_credentials` targeting itself,
delegating `sign_bytes` to the IAM `signBlob` API. This is why its service account needs
`roles/iam.serviceAccountTokenCreator` **on itself**.

## Cloud Batch runners

A `cloud_batch` runner runs each job on its own VM, discarded after the run. On Cloud Run,
Google's platform collects the containers' output and tracks the execution with its own
identity. On Batch, an agent process on the VM does both, as the VM's service account.

That account is the agent account, `hackbot-agent-job`, the one Cloud Run agents run as,
so the Workload Identity Federation rules for model providers apply unchanged. In an
environment with any `cloud_batch` runner it gains three roles:

- `roles/logging.logWriter`, to ship the containers' output to Cloud Logging.
- `roles/batch.agentReporter`, to report the task's state to Batch.
- `roles/serviceusage.serviceUsageConsumer`, without which Batch can't send the job's
  notifications.

The agent container reaches the VM's metadata server, as it must: the runtime gets its
identity tokens for Workload Identity Federation there. So it can also get an access token
for that account, and use these roles. Because the account is shared, so can every agent
in that environment, Cloud Run ones included. The exposure is accepted:

- A forged log entry can't be an audit log, and a run's completion reaches hackbot-api as
  a Batch notification through Pub/Sub, not through logs, so it can't fake a run ending.
- `serviceUsageConsumer` lets the account call APIs billed to the project; it grants no
  access to any resource.
- `agentReporter` reports task state for the project's Batch jobs. We haven't checked
  whether Batch ties a report to the VM sending it; if it doesn't, an agent could misreport
  another Batch run's task, ending it early or marking it failed. It can't read that run's
  inputs or results.
- The VM serves one run, so escaping the container gains nothing the container doesn't
  already have. Kernel sandboxes (gVisor, microVMs) would not help here, and would get in
  the way of `/dev/kvm`, which the Android emulator needs.

A separate account for Batch VMs would keep these roles away from Cloud Run agents, at the
cost of duplicating every federation rule for it.

The broker's secrets are no different from Cloud Run: there too, the Job's service account
reads them (the platform resolves them with it), and the agent container can get a token
for it from the metadata server. The broker keeps the keys out of the agent's environment
and prompts; it is not a boundary against agent code that goes looking for them.

Batch does add one exposure: its agent logs the full `docker run` command it builds, in
`batch_agent_logs`, with the values of the broker's `secretVariables` and every
environment variable of the run (the signed upload policy included). Anyone who can read
the project's logs can read them. Per-run env is also readable on Cloud Run, from the
execution's overrides. Accepted for now, since only developers can read the logs, and to
be fixed for both runtimes together: for example, the broker reading its secrets from
Secret Manager by name, and per-run values passed outside env.

Possible hardening, not done: a metadata filter in front of the agent container that serves
identity tokens for the audiences the runtime uses and refuses access tokens. That would
take away these roles and the secrets, on Batch, where we own the VM.

## Authenticating callers of hackbot-api

Four distinct schemes, one per class of caller:

| Caller                      | Scheme                                                                                 |
| --------------------------- | -------------------------------------------------------------------------------------- |
| UI, pulse listener, scripts | `X-API-Key`, compared in constant time                                                 |
| Phabricator                 | HMAC-SHA256 over the raw body, constant-time compared                                  |
| Slack                       | HMAC-SHA256 over `v0:{timestamp}:{raw body}`, plus a 5-minute timestamp window (Bolt)  |
| Eventarc / Pub/Sub push     | Google-signed OIDC bearer token, verified for audience **and** issuing service account |

The push-token check is not redundant with platform IAM. The service allows unauthenticated
invocations — that is how API-key callers reach it at all — so IAM on the subscription does
not protect these routes on its own. The token is verified in the route.

## Authenticating humans (UI)

Google OAuth, `@mozilla.com` only, enforced twice: once in the OAuth callback before a
session is issued, and again on every server-side proxy request. Sessions are stateless
signed+encrypted cookies. The middleware's cookie check is an optimistic guard, not the
authority. See [triggers.md](triggers.md).

## Authorizing `@hackbot` mentions

A webhook signature proves the delivery came from Phabricator; it says nothing about _who_
commented. So the comment author must additionally be a member of a configured Phabricator
project. A Bugzilla `needinfo?` is held to the same bar: the requester must be in a configured
Bugzilla group. [triggers.md](triggers.md) covers that check and the other guards on the path.

## Authorizing Slack clicks

The same split applies, and the second half is not built yet: a valid signature proves the
delivery came from the Slack app, not _who_ clicked.

## Recorded actions as a review gate

The record-then-apply split ([actions.md](actions.md)) is a security property as much as a
correctness one: proposed effects are inspectable before they land, auto-apply is off by
default, and only a `succeeded` run's actions are ever applied.

## Secrets

Secrets live in Secret Manager and are mounted as env vars on the service or Job that needs
them. Each deployed service runs as its **own least-privilege service account** granted
`secretmanager.secretAccessor` on only the secrets it reads. Locally, secrets come from a
root `.env`, which is never committed.
