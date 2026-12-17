"""Apply an environment's Terraform through Spacelift, and wait for it.

A release writes the environment's deployment records; Terraform in
webservices-infra reads them (hackbot/tf/modules/resources/images.tf). This
triggers the environment's Spacelift stack so that apply happens now, and
waits for it, so the build fails if the apply does.

Which stack, and which API key, the build's trigger passes in
(webservices-infra, hackbot/tf/modules/resources/build.tf). A trigger that
passes none yet triggers nothing.

The key is an OIDC one: the build exchanges a Google ID token for its own
service account (the environment's release account) for a Spacelift token, so
there's no secret. The key only accepts that account (mozilla/
global-platform-admin, spacelift/tf/root/rbac.tf).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from hackbot_deploy.deploy import DeployError

GRAPHQL_URL = "https://mozilla.app.spacelift.io/graphql"
# The client ID the API keys accept (rbac.tf), and so the ID token's audience.
AUDIENCE = "mozilla.app.spacelift.io"
POLL_SECONDS = 10
# The only run state that means the apply succeeded.
SUCCESS = "FINISHED"
# A run waiting for someone to confirm it in Spacelift: the plan has changes
# the stack's policy won't apply on its own.
UNCONFIRMED = "UNCONFIRMED"

_LOGIN = """mutation Login($id: ID!, $secret: String!) {
  apiKeyUser(id: $id, secret: $secret) { jwt }
}"""
_TRIGGER = """mutation Trigger($stack: ID!) {
  runTrigger(stack: $stack) { id }
}"""
_HISTORY = """query Run($stack: ID!, $run: ID!) {
  stack(id: $stack) { run(id: $run) { history { state terminal stateVersion } } }
}"""

Post = Callable[..., Any]


@dataclass(frozen=True)
class Target:
    stack_id: str
    api_key_id: str


def target(stack_id: str, api_key_id: str) -> Target | None:
    """The stack and key the trigger passed, or None if it passed neither."""
    if not stack_id and not api_key_id:
        return None
    if not stack_id or not api_key_id:
        raise DeployError(
            "Spacelift needs both a stack and an API key; the trigger passed only one"
        )
    return Target(stack_id=stack_id, api_key_id=api_key_id)


METADATA = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts"
)
IAM_CREDENTIALS = "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts"


def google_id_token(
    audience: str = AUDIENCE,
    *,
    get: Callable[..., Any] = requests.get,
    generate: Callable[[str, str], str] | None = None,
) -> str:
    """An ID token for the account the build runs as.

    Cloud Build's metadata server won't issue one for ``default`` when the
    build runs as a chosen account ("please provide a user-specified service
    account"), so ask for the account by email. If it refuses that too, the
    account mints its own through the IAM Credentials API
    (roles/iam.serviceAccountOpenIdTokenCreator on itself; webservices-infra,
    build.tf).
    """
    headers = {"Metadata-Flavor": "Google"}
    try:
        email = get(f"{METADATA}/default/email", headers=headers, timeout=10)
        email.raise_for_status()
        account = email.text.strip()
    except requests.RequestException as exc:
        raise DeployError(
            f"can't read the build's service account from the metadata server: {exc}. "
            "This runs as a service account (Cloud Build)."
        ) from exc

    try:
        token = get(
            f"{METADATA}/{account}/identity",
            params={"audience": audience, "format": "full"},
            headers=headers,
            timeout=10,
        )
        if token.ok and token.text.strip():
            return token.text.strip()
        refused = f"{token.status_code} {token.text.strip()}"
    except requests.RequestException as exc:
        refused = str(exc)

    try:
        return (generate or _generate_id_token)(account, audience)
    except Exception as exc:
        raise DeployError(
            f"can't get a Google ID token for {audience} as {account}: the metadata "
            f"server refused ({refused}), and so did the IAM Credentials API ({exc})"
        ) from exc


def _generate_id_token(account: str, audience: str) -> str:
    """Mint an ID token for ``account`` with the build's own access token."""
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    response = AuthorizedSession(credentials).post(
        f"{IAM_CREDENTIALS}/{account}:generateIdToken",
        json={"audience": audience, "includeEmail": True},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["token"]


def _graphql(
    post: Post, query: str, variables: dict[str, Any], token: str | None = None
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = post(
            GRAPHQL_URL,
            json={"query": query, "variables": variables},
            headers=headers,
            timeout=30,
        )
    except requests.RequestException as exc:
        raise DeployError(f"Spacelift: {exc}") from exc
    if response.status_code >= 400:
        raise DeployError(
            f"Spacelift: HTTP {response.status_code}: {response.text[:500]}"
        )
    try:
        body = response.json()
    except ValueError:
        raise DeployError("Spacelift returned invalid JSON") from None
    if body.get("errors"):
        messages = "; ".join(e.get("message", "unknown error") for e in body["errors"])
        raise DeployError(f"Spacelift: {messages}")
    if not isinstance(body.get("data"), dict):
        raise DeployError("Spacelift's response has no data")
    return body["data"]


def run_url(stack_id: str, run_id: str) -> str:
    return f"https://mozilla.app.spacelift.io/stack/{stack_id}/run/{run_id}"


def _latest(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    return max(history, key=lambda t: t.get("stateVersion", 0), default=None)


def apply(
    target: Target,
    *,
    id_token: Callable[[], str] = google_id_token,
    post: Post = requests.post,
    timeout_seconds: float = 3600,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> str:
    """Trigger the stack, wait for the run to end, and return its URL; raise if it didn't succeed."""
    login = _graphql(post, _LOGIN, {"id": target.api_key_id, "secret": id_token()})
    jwt = (login.get("apiKeyUser") or {}).get("jwt")
    if not jwt:
        # Spacelift answers null, not an error, when it doesn't know the key ID
        # or the ID token doesn't match the key's issuer, audience or subject.
        raise DeployError(
            f"Spacelift didn't accept the API key {target.api_key_id}: it doesn't "
            "know the key, or the key doesn't accept this account's ID token"
        )

    triggered = _graphql(post, _TRIGGER, {"stack": target.stack_id}, jwt)
    run_id = (triggered.get("runTrigger") or {}).get("id")
    if not run_id:
        raise DeployError("Spacelift's trigger response has no run")
    url = run_url(target.stack_id, run_id)
    log(f"Triggered {url}")

    deadline = clock() + timeout_seconds
    seen = None
    while True:
        data = _graphql(post, _HISTORY, {"stack": target.stack_id, "run": run_id}, jwt)
        run = ((data.get("stack") or {}).get("run")) or {}
        history = run.get("history") or []
        ended = next((t for t in history if t.get("terminal")), None)
        if ended is not None:
            if ended.get("state") == SUCCESS:
                log(f"Applied: {url}")
                return url
            raise DeployError(f"Spacelift run ended {ended.get('state')}: {url}")
        latest = _latest(history)
        state = latest.get("state") if latest else None
        if state != seen:
            log(f"  {state or 'waiting'}")
            seen = state
        if state == UNCONFIRMED:
            raise DeployError(
                f"Spacelift run needs a confirm: its plan has changes the stack doesn't apply on its own: {url}"
            )
        if clock() >= deadline:
            raise DeployError(
                f"Spacelift run still {state} after {timeout_seconds:.0f}s: {url}"
            )
        sleep(POLL_SECONDS)
