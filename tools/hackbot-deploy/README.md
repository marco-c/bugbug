# hackbot-deploy

Deploy tooling for hackbot: the `[deploy]` table in each agent's
`hackbot.toml`, the generator that turns those tables into `agents.json` for
mozilla/webservices-infra, and the script that ships images for agents and for
the API and UI.

The split it enforces: **Terraform owns an agent's infrastructure, this owns
which image runs on it.** Changing an agent's code ships without touching the
infra repo. Changing its `[deploy]` table changes its shape, which goes through
an infra PR first.

## The `[deploy]` table

```toml
[deploy.secret_env]               # optional, for the agent on every runner:
WANDB_API_KEY = "wandb-api-key"   # env var -> Secret Manager secret *name*

[[deploy.runner]]                 # one or more; exactly one is "default"
name = "default"
runtime = "cloud_run_job"
cpu = "6"
memory = "24Gi"
timeout_seconds = 7200            # default

[deploy.runner.workspace]         # optional disk-backed /workspace
size = "40Gi"

[deploy.runner.broker]            # optional credential sidecar
cpu = "1"                         # default
memory = "512Mi"                  # default

[deploy.runner.broker.secret_env] # optional, on top of the shared broker secrets
SOME_OTHER_KEY = "phabricator-unprivileged-api-key"

[[deploy.runner]]
name = "android"
runtime = "cloud_batch"
machine_type = "n2-standard-8"
nested_virtualization = true      # optional: KVM, /dev/kvm in the agent container
timeout_seconds = 10800

[deploy.runner.broker]            # a background runnable: nothing to size
secret_env = { OTHER_KEY = "bugzilla-unprivileged-api-key" }
```

A **runner** is a place a run can execute. A request picks one with
`inputs.runner`; without it, it runs on `default`. Each runner says everything
about itself (nothing is inherited from another runner), so Terraform can read
one on its own. The secrets of the agent container are agent-wide; everything
else is per runner. A `[deploy.runner.*]` sub-table belongs to the
`[[deploy.runner]]` above it, so keep each runner's sub-tables right after it.

The runtimes:

- `cloud_run_job`: a Cloud Run Job, `hackbot-agent-<agent>` for `default` and
  `hackbot-agent-<agent>--<runner>` for any other. Each container is sized on
  its own.
- `cloud_batch`: a Cloud Batch job per run, on a `machine_type` VM, for what
  Cloud Run can't give: bigger machines and KVM. The containers share the VM,
  so neither the runner nor its broker takes `cpu` or `memory`. There is no
  lasting resource to deploy onto: the API starts each job from the images in
  the deployment record.

A runner's resources are named after `<agent>--<runner>` (just `<agent>` for
`default`). Agent and runner names are lowercase words joined by single
hyphens, never `--`, so names can't collide: `bug-fix` with runner `android`
is `bug-fix--android`, and an agent called `bug-fix-android` keeps its own
name. Runner names are short, and the generator refuses one whose Job name
would pass 63 characters in any environment (`hackbot-agent-` and `-stage`
included).

Unknown keys are errors, so a typo fails instead of falling back to a default.
The table must also fit the limits webservices-infra's Terraform enforces on
every shape (schema.py keeps a copy; change both together), so a bad table
fails its own release rather than every Terraform apply:

- at most 4 runners; `timeout_seconds` from 1 to 172800 (48 hours);
- `cloud_run_job`: `cpu` (runner and broker) one of 1, 2, 4, 6, 8; `memory`
  (runner and broker) at most 32Gi;
- `workspace.size` at most 200Gi;
- `cloud_batch`: `machine_type` one of n2-standard-4, n2-standard-8,
  n2-standard-16; no `host_image` yet;
- the agent's `secret_env` may only name `wandb-api-key`, a broker's only
  `bugzilla-unprivileged-api-key` and `phabricator-unprivileged-api-key`
  (agents and brokers share one account; this keeps the broker's keys out of
  the agent container), and neither may set a variable Terraform already sets
  (`BROKER_URL` among them).

There is no plain `env`: a constant belongs in the image's Dockerfile, and
anything that differs per environment comes from the variables Terraform gives
every agent. Only secrets need infrastructure.
An agent with no `[deploy]` table isn't deployed and is left out of the
manifest. The runtime ignores the table (`libs/hackbot-runtime` has a test
pinning that).

Any secret named here must be readable by the agent account in
webservices-infra (`local.secret_readers`); its plan fails otherwise.

## The `[build]` table

```toml
[[build.github]]                                 # one, for now
repository = "mozilla/internal-aidev-plugins"    # a private repository
rev = "855215814ae71f7dd4012ebdb1cb56b55aa0b431" # a full commit
```

Internal repositories the image fetches at build time, each at a pinned commit.
The agent's Dockerfile does the fetch, reading this table with the shared
`scripts/fetch_repos.py` in a `repo-fetch` stage, with one BuildKit secret,
`github_token`, and copies the part it needs:

```dockerfile
COPY --from=repo-fetch /repos/internal-aidev-plugins/plugins/perf /opt/perf-plugin
```

Locally that is your `GITHUB_TOKEN` (the agent's `compose.yml`). In Cloud Build,
the Tokens step (`agents/cloudbuild.yaml`) runs `build-tokens`, which gets a
short-lived read token from the build's GitHub connection for each planned
agent with this table, and the Build step passes it on. Each repository must be
in that connection's GitHub App installation and linked in webservices-infra
(`local.build_github_repositories`).

`check-build` checks every agent's table, and the `hackbot-build-tables`
pre-commit hook runs it whenever a `hackbot.toml` changes, so a bad table fails
review rather than a release. The table isn't part of the agent's shape, and
the runtime ignores it.

## Generating `agents.json`

```sh
uv run --package hackbot-deploy python -m hackbot_deploy manifest \
    --previous ../webservices-infra/hackbot/tf/modules/resources/agents.json \
    --output ../webservices-infra/hackbot/tf/modules/resources/agents.json
```

`--previous` is required in practice: each agent's `compatible` list (the
shapes a rollback can still reach) is carried forward from it. The summary on
stderr classifies every agent:

| change                            | meaning                                                                                                                                                                                                                | rollback                         |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| `expand`                          | added runner, sizing, timeout, added secret, added workspace, KVM turned on                                                                                                                                            | still possible onto older images |
| `contract`                        | runner removed or renamed, a runner's runtime or `host_image` changed, broker added or removed (including the agent's first broker, on an added runner), KVM turned off, secret or workspace removed, secret repointed | cut off                          |
| `added` / `removed` / `unchanged` | as named                                                                                                                                                                                                               |                                  |

A removal is a contract because an image built for the old shape may read
what's gone; that includes a whole runner, and a renamed runner is a removal.
So is the agent's first broker, even on a new runner: builds from before it
have no broker image, so a rollback onto one couldn't fill the broker's
container.
So is pointing an existing variable at a different secret: the
old image was never run against it. A broker either way changes the container
set, and a different VM image or losing KVM may take away what the old image
needs.

An entry mirrors the `[deploy]` table: `secret_env`, then the `runner` list,
sorted by name so reordering the TOML doesn't churn the file. That is
`schema_version` 2; a version 1 manifest (one `runtime` per agent, from before
runners) is refused. An apply never changes an agent's images (Terraform takes
them from its deployment record), so an environment keeps running its current
image on the new shape until the next deploy: an expand fits it; for a
contract, ship the code that stops needing what's removed first.

`config_hash` is sha256 over the canonical JSON of the entry (sorted keys, no
whitespace, UTF-8) with the agent's name added and the bookkeeping keys
(`config_hash`, `compatible`) removed, first 16 hex characters. webservices-infra documents the same
algorithm; the two must not drift. The file is written with 4-space indent and
non-ASCII escaped, exactly as that repo's `pretty-format-json` hook wants.

## Deploying

```sh
hackbot-deploy deploy  agents/bug-fix --env dev --agent-image …@sha256:… --broker-image …@sha256:…
hackbot-deploy deploy  services/hackbot-api --env dev --image …@sha256:…
hackbot-deploy promote agents/bug-fix --from stage --to prod
hackbot-deploy rollback services/hackbot-ui --env prod
```

A deploy only writes the deployment record; nothing here updates Cloud Run.
Terraform runs every Job and service on the images its record names, so the
environment's next apply (`spacelift-apply`, which every build runs after
writing records) is what puts them on.

Everything deployable is named by its path in the repository, which also says
what it is, so no list of names is kept anywhere: `agents/<name>` is an agent
with a `[deploy]` table, deployed onto its runners, and `services/<name>` is
a service with its own `cloudbuild.yaml`, deployed as a Cloud Run service. A
service takes `--image`; an agent takes `--agent-image` (plus `--broker-image`
where it has a broker). Mixing them up is an error. Resource names keep their
own form (`hackbot-agent-bug-fix-dev`, `hackbot-api-dev`), since Cloud Run
names can't hold a slash.

(`uv run --package hackbot-deploy python -m hackbot_deploy …` from the repo
root.) Credentials are Application Default Credentials, so the same command
works from Cloud Build, GitHub Actions and a laptop.

What an agent deploy checks, in order:

1. Images are pinned by digest, never a tag, and are in Artifact Registry
   (`<region>-docker.pkg.dev`): reading their labels sends credentials to that
   host.
2. The images carry `hackbot.config_hash` and agree on it, and the shape to
   record (from the checkout's `hackbot.toml`, or for a promotion or rollback,
   from the record) is a valid `[deploy]` table in canonical form that hashes
   to it.
3. **The gate**, only while Terraform still publishes `applied.json` in the
   registry bucket. A forward deploy needs that hash to equal the shape applied
   there; a rollback needs it in `compatible`. Without `applied.json` there is
   no gate: Terraform builds the agent from the shape in its record, so a shape
   change ships with a release like an image does.
4. An older build doesn't replace a newer one (`--force` to override; dev
   deploys always pass it). A build waits for older builds of its trigger
   (`wait-turn`), but a manual deploy can still race one, so this matters.
5. The images given are the ones the agent needs (`agent`, plus `broker` if
   any runner has one).

An agent's record carries its `shape`: its `[deploy]` table exactly as
`agents.json` has it (`runner`, and `secret_env` when it has any), and every
history entry keeps its own, so a rollback restores the shape with the images.
A rollback to an entry without one is refused once `applied.json` is gone.
Terraform puts an agent's images on the Job of every `cloud_run_job` runner,
each Job taking the images of the containers it has; the API reads a run's
runner from the record's shape and starts each `cloud_batch` job from the
record's images.

`backfill-shapes --env <env> [--dry-run]` adds the shape to records written
before records had one. It takes each agent's shape from the checkout's
`hackbot.toml` and writes it only into a record (or history entry) whose
`config_hash` is that shape's hash; the rest are reported and left alone. Run
it once per environment, from a checkout of what that environment runs.

A service deploy skips the gate (2, 3 and 5): its infrastructure is written by
hand in webservices-infra and changes there first. The service has to exist
(a typo would otherwise write a record nothing applies), and only its image
is recorded, by the service's one container, which has the service's name.

A service in `MIGRATIONS` (`hackbot-api`) first runs its schema migrations: the
new image goes on its migration Job (`hackbot-api-migrate<suffix>`), which runs
`alembic upgrade head`, and the record is written only if that execution
succeeds. A missing Job or a failed execution fails the deploy with nothing
recorded. A rollback or a dry run never migrates: migrations are forward only
(docs/hackbot/api.md). The old image serves until the apply that follows, so
for that long it runs against the new schema: migrations must keep working for
the image before them (add first, remove in a later release).

Then it writes `deployments/<id>.json` (`deployments/agents/bug-fix.json`) with the images,
version, commit, build time and a deployment history (and for an agent, its
`runners`, name to runtime). The write is conditioned on the record's generation, so
two concurrent deploys can't silently overwrite each other. A rollback steps
back through that history one deployment at a time.

Exit codes: `0` done or nothing to do, `1` failed, `3` waiting for infra (the
image's shape isn't applied in that environment; only while `applied.json`
exists). The build configs treat `3` as a failure: apply the infra PR, then
rerun.

The environment names (projects, the `-dev`/`-stage` suffix, bucket names)
mirror the Terraform in webservices-infra. Change one, change both.

## Prod

Prod follows stage, and only through its own Cloud Build triggers: no build
deploys it directly, and services and rollbacks need an approval.

A stage release that succeeds asks prod to follow (`request-promotions`): one
Pub/Sub message per agent or service it released, naming it and the commit it
was released from, to prod's promotions topic (webservices-infra,
`hackbot/tf/modules/resources/promotion.tf`). Prod's triggers run
`infra/hackbot/promote.yaml` from the default branch, as prod's release
account: agents at once, services once someone in bugbug approves the build.
A promotion builds nothing. It runs `promote --revision`, which
copies stage's record into prod's (or reports that stage has moved on, or
that prod already runs it), running the API's migrations first. Then
`spacelift-apply` has Spacelift apply prod, which is what puts the
images on, and a service's Sentry release (`<service>@<version>`) is marked
deployed to production. The approver is recorded as `deployed_by`. Only
stage's triggers pass the topic (`_PROMOTION_TOPIC`); without it,
`request-promotions` does nothing.

Rolling prod back works the same way. Someone in bugbug publishes
`{"name": "<kind>/<name>"}` to prod's rollbacks topic; once someone approves
it, `infra/hackbot/rollback.yaml` runs `rollback` and the
Spacelift apply. An agent's shape travels in its record, so a promotion or a
rollback moves the shape along with the images.

## Building and releasing

A release is a version bump: the `VERSION` file of an agent
(`agents/<agent>/VERSION`) or a service (`services/<service>/VERSION`), which
its package also reads. Images are tagged with their commit and labelled with
their version (`org.opencontainers.image.version`).
Six Cloud Build triggers, created in webservices-infra, run the build configs:

| trigger                                 | runs on                                                         | deploys                                                                         |
| --------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `stage-agents`                          | the default branch, touching `agents/*/VERSION`                 | to stage, every agent whose version isn't the one stage runs, one after another |
| `stage-hackbot-api`, `stage-hackbot-ui` | the default branch, touching `services/<service>/VERSION`       | to stage, if its version isn't the one stage runs                               |
| `dev-agents`                            | `dev/agents/<agent>` or `dev/agents/<agent>/<anything>`         | that agent to dev, always (`dev/agents/all`: every agent)                       |
| `dev-hackbot-api`, `dev-hackbot-ui`     | `dev/services/<service>` or `dev/services/<service>/<anything>` | the service to dev, always                                                      |

```sh
git push -f upstream HEAD:dev/agents/bug-fix               # try a branch in dev
git push -f upstream HEAD:dev/services/hackbot-api/my-fix  # a suffix keeps branches apart
git push -f upstream HEAD:dev/agents/all                   # every agent, one after another
```

`all` is reserved: no agent can be called that.

Dev is a shared sandbox: the last push wins. The branches have to be in
mozilla/ai-dev, not a fork.

A stage trigger run by hand deploys regardless of version: `stage-agents`
releases every agent, or just those in `_AGENTS=bug-fix,test-repair`, and a
service's trigger redeploys the service. A newer build waits for older builds
of the same trigger (`wait-turn`).

The tool makes every decision; the build configs only build images and call
it. `release-plan` writes what to release (in dev, what the branch names;
otherwise each agent's, or the named service's, package version against the
environment's record, or everything on a run by hand), one `name version
previous-commit config-hash broker` line each. `release` records those whose
images built, one after another: one failing doesn't stop the others, and it
fails at the end, naming them; a rerun only redoes those. `spacelift-apply`
then applies the environment, which deploys what was recorded. The services' builds
also make the Sentry release `<service>@<version>` (dev builds add
`+<commit>`), with the commits since what the environment ran before, and mark
its deploy there.

After `release`, and before the services' Sentry step, `spacelift-apply`
applies the environment's Terraform (webservices-infra, `hackbot/tf/<env>`),
which reads the deployment records just written, through its Spacelift stack,
and waits for the run: the build fails if the apply fails, or if its plan has
changes the stack won't apply without a confirm.
The build's service account (the environment's `<env>-release` account) logs
in to Spacelift with a Google ID token, through an OIDC API key that accepts
only that account (mozilla/global-platform-admin), so there's no secret. The trigger
passes the stack and key ID (`_SPACELIFT_STACK_ID`, `_SPACELIFT_API_KEY_ID`,
from webservices-infra); until it does, they're empty and the step does
nothing. Nothing released
means nothing to apply.
