# hackbot-client

A small async Python client for the Hackbot API. It lets you trigger
agent runs and apply the actions a run produced.

## Installation

The package lives in this repository's uv workspace. To use it from another
workspace member, add it to that member's `pyproject.toml`:

```toml
[project]
dependencies = [
    "hackbot-client",
]

[tool.uv.sources]
hackbot-client = { workspace = true }
```

## Authentication

`HackbotClient` picks the first available auth method, in this order:

1. **API key** (deprecated): pass `api_key=...`. It is sent as the
   `X-API-Key` header. API key auth will be removed soon, so do not use it in
   new code.
2. **Service account key file**: pass `key_file="/path/to/key.json"`. Useful
   when running outside GCP.
3. **GCP metadata server**: used when neither of the above is given, for
   example on Cloud Run or GCE.

Service account ID tokens use `base_url` as their audience, so `base_url` must
match the URL the API server is configured with. The service account must also
be on the API's allowlist of service accounts, or requests are rejected with
HTTP 401.

## Usage

### Trigger a run

```python
import asyncio

from hackbot_client import HackbotClient


async def main() -> None:
    # Uses the GCP metadata server. Outside GCP, pass key_file="key.json".
    client = HackbotClient()
    try:
        run = await client.trigger_run("my-agent", {"bug_id": 123456})
        print(run.run_id, run.status, run.is_new)
    finally:
        await client.close()


asyncio.run(main())
```

The inputs must match the agent's input schema, otherwise the API rejects the
request. `base_url` defaults to `https://hackbot-api.moz.tools`. Pass a
different value to target another deployment.

### Avoid duplicate runs

Pass a `dedupe_key` to make triggering idempotent. The first request starts the
run and returns `is_new=True`. Later requests for the same agent with the same
key start nothing and return the same run with `is_new=False`.

```python
run = await client.trigger_run(
    "my-agent",
    {"bug_id": 123456},
    dedupe_key="bug-123456",
)
if not run.is_new:
    print(f"Run {run.run_id} already exists")
```

### Apply a run's actions

`apply_actions` applies every action of a run that has not landed yet. It is
safe to call more than once. A successful call does not mean every action
landed, so check the result:

```python
actions = await client.apply_actions(run.run_id)
if not actions.all_applied:
    print(f"Some actions failed: {actions.failure_summary}")
```

## Errors

- `HackbotAPIError`: the request failed or the API returned a non-2xx status.
- `HackbotInvalidResponseError`: a subclass of `HackbotAPIError`, raised when
  the API answered successfully but with a body that cannot be parsed.
