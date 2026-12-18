"""Remote MCP server for running Hackbot agents as the signed-in user.

A proxy, like hackbot-ui: users sign in with Google (MCP OAuth), and this
server calls hackbot-api with its own credential, sending the signed-in
user's email as `X-On-Behalf-Of`. That email only ever comes from the
verified token, never from a tool argument.
"""

import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any
from uuid import UUID

import httpx
import jsonschema
import sentry_sdk
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from hackbot_client import (
    AgentDescriptor,
    HackbotAPIError,
    HackbotClient,
    Identity,
    RunDoc,
    RunStatus,
    Source,
)
from mcp.types import ToolAnnotations
from pydantic import Field
from sentry_sdk.integrations.httpx import HttpxIntegration
from starlette.requests import Request
from starlette.responses import JSONResponse

from hackbot_mcp import __version__
from hackbot_mcp.auth import MozillaGoogleProvider, UnauthorizedError
from hackbot_mcp.auth import current_user as _current_user
from hackbot_mcp.config import Settings
from hackbot_mcp.storage import build_storage, purge_expired

log = logging.getLogger(__name__)

PATCH_ARTIFACT = "changes/changes.patch"

# Set only by hackbot-api's Bugzilla needinfo webhook, which then clears that
# flag; a run started here must not claim one.
WEBHOOK_ONLY_INPUTS = frozenset({"bugzilla_needinfo_flag_id"})

MAX_RUNS = 100

INSTRUCTIONS = """\
Hackbot runs AI agents for Firefox development (fixing bugs, triaging, \
repairing CI failures, resolving uplift conflicts, ...) as remote jobs. Each \
run takes from minutes to over an hour.

- Runs execute remotely on a fresh checkout of the Firefox source. They cannot \
see the user's local changes, branches or uncommitted work.
- Before calling start_run, tell the user which agent and inputs you will use \
and get their confirmation. Use list_agents for the agents and their input \
schemas.
- If start_run answers with already_active, the user already has that run \
going for the bug: tell them about it rather than starting another. Pass \
force=true only when they ask for another run.
- start_run returns immediately. Do not wait or sleep for the run: check on it \
with get_run when the user asks, or poll get_run at intervals of a few \
minutes. list_my_runs finds the user's earlier runs.
- When a run has finished, get_result returns its findings and actions. \
Present the findings as the agent's claims, not as verified facts.
- A run's actions (e.g. posting a Phabricator revision or a Bugzilla comment) \
are held for review by default. Before calling apply_actions, list every \
action whose status is "pending" or "failed", with its parameters, and get \
the user's explicit approval: it applies all of them at once, retrying the \
failed ones, and cannot be undone.
- To apply a run's patch locally, get a download URL for \
"changes/changes.patch" with get_artifact_url, download it, and apply it with \
`git am`; it is an mbox. The URL expires quickly, so download it right away.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)


def current_user() -> Identity:
    try:
        user = _current_user()
    except UnauthorizedError as exc:
        raise ToolError(str(exc)) from None
    # Sentry keeps one scope per request, so this only tags the current one.
    sentry_sdk.set_user({"email": user.email})
    return user


def current_user_email() -> str:
    return current_user().email


def _api_error(exc: HackbotAPIError, what: str) -> ToolError:
    if exc.status_code == 404:
        return ToolError(f"{what} not found")
    if exc.status_code == 422 and exc.detail:
        return ToolError(
            f"Hackbot API rejected the request: {_trim_validation_detail(exc.detail)}"
        )
    log.warning("Hackbot API call failed: %s", exc)
    return ToolError(f"Hackbot API call failed: {exc.detail or exc}")


def _trim_validation_detail(detail: str) -> str:
    """Drop pydantic's noise from a validation error: input echo and doc link."""
    lines = [
        re.sub(r"\s*\[type=.*\]$", "", line)
        for line in detail.splitlines()
        if not line.strip().startswith("For further information visit")
    ]
    return "\n".join(line for line in lines if line.strip())


def _run_view(run: RunDoc, ui_url: str) -> dict[str, Any]:
    view = run.model_dump(mode="json", exclude={"results_prefix", "execution_name"})
    view["url"] = f"{ui_url}/runs/{run.run_id}"
    view["finished"] = run.status not in (RunStatus.pending, RunStatus.running)
    return view


def _validation_problems(error: jsonschema.ValidationError) -> list[str]:
    """Describe a validation error, down to the branch of a union that applies.

    A value matching none of a union's branches (`anyOf`/`oneOf`) only says
    so. When exactly one branch's discriminator matches (no `const`/`enum`
    error, e.g. on uplift-resolve's `kind`), its own errors are what's wrong.
    """
    if error.context:
        branches: dict[Any, list[jsonschema.ValidationError]] = {}
        for sub in error.context:
            branches.setdefault(sub.relative_schema_path[0], []).append(sub)
        matching = [
            subs
            for subs in branches.values()
            if not any(sub.validator in ("const", "enum") for sub in subs)
        ]
        if len(matching) == 1:
            return [p for sub in matching[0] for p in _validation_problems(sub)]
    path = "/".join(map(str, error.absolute_path)) or "(inputs)"
    return [f"{path}: {error.message}"]


def _validate_inputs(agent: AgentDescriptor, inputs: dict[str, Any]) -> None:
    validator = jsonschema.Draft202012Validator(agent.input_schema)
    errors = sorted(validator.iter_errors(inputs), key=lambda e: list(e.path))
    if errors:
        problems = "; ".join(p for e in errors for p in _validation_problems(e))
        raise ToolError(f"Invalid inputs for agent '{agent.name}': {problems}")


def create_server(
    settings: Settings,
    *,
    hackbot: HackbotClient | None = None,
    google_http_client: httpx.AsyncClient | None = None,
) -> FastMCP:
    """Build the server. `hackbot` and `google_http_client` are for tests."""
    storage, base_storage = build_storage(settings)
    auth = MozillaGoogleProvider(
        client_id=settings.google_client_id,
        client_secret=settings.google_client_secret.get_secret_value(),
        base_url=settings.base_url,
        jwt_signing_key=settings.jwt_signing_key.get_secret_value(),
        client_storage=storage,
        http_client=google_http_client,
    )
    client = hackbot or HackbotClient(
        base_url=settings.hackbot_api_url,
        api_key=settings.hackbot_api_key.get_secret_value(),
    )
    ui_url = settings.hackbot_ui_url

    @asynccontextmanager
    async def lifespan(server: FastMCP) -> AsyncIterator[dict]:
        await purge_expired(base_storage)
        try:
            yield {}
        finally:
            await client.close()

    mcp = FastMCP(
        "Hackbot",
        instructions=INSTRUCTIONS,
        version=__version__,
        auth=auth,
        lifespan=lifespan,
    )

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def _active_run_for_bug(agent: str, bug_id: Any, user: str) -> RunDoc | None:
        """The user's pending or running run of `agent` for this bug, if any."""
        # Pending first: a run only moves forward, from pending to running, so
        # one changing between the two queries is still seen by the second.
        for status in (RunStatus.pending, RunStatus.running):
            offset = 0
            while True:
                try:
                    runs = await client.list_runs(
                        agent=agent,
                        status=status,
                        requested_by=user,
                        limit=MAX_RUNS,
                        offset=offset,
                        on_behalf_of=user,
                    )
                except HackbotAPIError as exc:
                    raise _api_error(exc, "Runs") from exc
                for run in runs:
                    if run.inputs.get("bug_id") == bug_id:
                        return run
                if len(runs) < MAX_RUNS:
                    break
                offset += MAX_RUNS
        return None

    async def _get_run(run_id: UUID, user: str) -> RunDoc:
        try:
            return await client.get_run(run_id, on_behalf_of=user)
        except HackbotAPIError as exc:
            raise _api_error(exc, f"Run {run_id}") from exc

    @mcp.tool(annotations=READ_ONLY)
    async def list_agents() -> list[dict[str, Any]]:
        """List the Hackbot agents: their names, descriptions and input schemas."""
        user = current_user_email()
        try:
            agents = await client.list_agents(on_behalf_of=user)
        except HackbotAPIError as exc:
            raise _api_error(exc, "Agents") from exc
        return [agent.model_dump(mode="json") for agent in agents]

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
    async def start_run(
        agent: Annotated[str, Field(description="Agent name, from list_agents.")],
        inputs: Annotated[
            dict[str, Any],
            Field(description="The agent's inputs, matching its input schema."),
        ],
        dedupe_key: Annotated[
            str | None,
            Field(
                description=(
                    "Optional key identifying the work. If this agent already "
                    "has a run with this key, that run is returned instead of "
                    "starting a new one."
                )
            ),
        ] = None,
        auto_apply: Annotated[
            bool,
            Field(
                description=(
                    "Let the agent's actions (Phabricator, Bugzilla, ...) be "
                    "applied automatically when the run succeeds, as for "
                    "Hackbot's own triggers. Only with the user's explicit "
                    "request; by default actions wait for apply_actions."
                )
            ),
        ] = False,
        force: Annotated[
            bool,
            Field(
                description=(
                    "Start a run even though the user already has a pending or "
                    "running run of this agent for the same bug (which is "
                    "returned otherwise). Only when the user wants another, "
                    "e.g. with different inputs."
                )
            ),
        ] = False,
    ) -> dict[str, Any]:
        """Start an agent run, returning as soon as it is queued.

        If the user already has a pending or running run of this agent for
        the same bug, that run is returned instead (`already_active`), unless
        `force` is true. Runs take minutes to hours; check on one with
        get_run, never wait.
        """
        requester = current_user()
        user = requester.email

        if webhook_only := sorted(WEBHOOK_ONLY_INPUTS & inputs.keys()):
            raise ToolError(
                f"{', '.join(webhook_only)}: set by Hackbot's webhooks only"
            )
        if "require_review" in inputs:
            raise ToolError(
                "Don't set 'require_review'; actions are held for review unless "
                "auto_apply is true"
            )

        try:
            agents = {a.name: a for a in await client.list_agents(on_behalf_of=user)}
        except HackbotAPIError as exc:
            raise _api_error(exc, "Agents") from exc
        spec = agents.get(agent)
        if spec is None:
            raise ToolError(
                f"Unknown agent '{agent}'. Available: {', '.join(sorted(agents))}"
            )

        payload = {**inputs, "require_review": not auto_apply}
        _validate_inputs(spec, payload)

        if not force and dedupe_key is None and inputs.get("bug_id") is not None:
            active = await _active_run_for_bug(agent, inputs["bug_id"], user)
            if active is not None:
                log.info(
                    "start_run: %s already has %s run %s for bug %s",
                    user,
                    agent,
                    active.run_id,
                    inputs["bug_id"],
                )
                return {
                    "run_id": str(active.run_id),
                    "agent": active.agent,
                    "status": active.status.value,
                    "is_new": False,
                    "already_active": True,
                    "require_review": active.inputs.get("require_review"),
                    "message": (
                        f"You already have a {active.status.value} {agent} run "
                        f"for bug {inputs['bug_id']}; returning it instead of "
                        "starting another. Pass force=true to start another."
                    ),
                    "url": f"{ui_url}/runs/{active.run_id}",
                }

        try:
            run = await client.trigger_run(
                agent,
                payload,
                # TODO: drop on_behalf_of once hackbot-api reads only the
                # requester, as for hackbot-ui.
                on_behalf_of=user,
                identity=requester,
                source=Source.mcp,
                dedupe_key=dedupe_key,
            )
        except HackbotAPIError as exc:
            raise _api_error(exc, f"Agent '{agent}'") from exc

        # A dedupe key that matched an existing run returns it as it was
        # started, so its own review policy is what holds, not this request's.
        require_review = payload["require_review"]
        if not run.is_new:
            existing = await _get_run(run.run_id, user)
            require_review = existing.inputs.get("require_review")
        log.info(
            "start_run: %s started %s run %s (new: %s, review: %s)",
            user,
            agent,
            run.run_id,
            run.is_new,
            require_review,
        )
        return {
            "run_id": str(run.run_id),
            "agent": run.agent,
            "status": run.status.value,
            # False: the dedupe key matched an existing run, which may be
            # someone else's and may already have finished.
            "is_new": run.is_new,
            "require_review": require_review,
            "url": f"{ui_url}/runs/{run.run_id}",
        }

    @mcp.tool(annotations=READ_ONLY)
    async def get_run(run_id: UUID) -> dict[str, Any]:
        """Get a run's current state: status, inputs, summary and artifacts."""
        user = current_user_email()
        return _run_view(await _get_run(run_id, user), ui_url)

    @mcp.tool(annotations=READ_ONLY)
    async def list_my_runs(
        agent: str | None = None,
        status: RunStatus | None = None,
        limit: Annotated[int, Field(ge=1, le=MAX_RUNS)] = 20,
    ) -> list[dict[str, Any]]:
        """List the signed-in user's runs, newest first."""
        user = current_user_email()
        try:
            runs = await client.list_runs(
                agent=agent,
                status=status,
                requested_by=user,
                limit=limit,
                on_behalf_of=user,
            )
        except HackbotAPIError as exc:
            raise _api_error(exc, "Runs") from exc
        return [
            {
                "run_id": str(run.run_id),
                "agent": run.agent,
                "status": run.status.value,
                "inputs": run.inputs,
                "created_at": run.created_at.isoformat(),
                "updated_at": run.updated_at.isoformat(),
                "error": run.error,
                "url": f"{ui_url}/runs/{run.run_id}",
            }
            for run in runs
        ]

    @mcp.tool(annotations=READ_ONLY)
    async def get_result(run_id: UUID) -> dict[str, Any]:
        """Get a run's findings, artifacts and actions, with each action's state.

        Actions with status "pending" or "failed" have not been applied;
        apply_actions applies (or retries) all of them, after the user approves.
        """
        user = current_user_email()
        run = await _get_run(run_id, user)
        try:
            actions = await client.list_actions(run_id, on_behalf_of=user)
        except HackbotAPIError as exc:
            raise _api_error(exc, f"Run {run_id}") from exc

        recorded = [action.model_dump(mode="json") for action in actions]
        proposed = run.summary.actions if run.summary else []
        if not recorded and proposed:
            # Not recorded by the API yet (it does once it has processed the
            # finished run), so none of them can have been applied.
            recorded = [
                {
                    "idx": idx,
                    "type": action.get("type"),
                    "params": action.get("params", {}),
                    # As hackbot-api records it: `action_id`, or the legacy
                    # `ref`, which `{{actions.<id>.<field>}}` placeholders name.
                    "ref": action.get("action_id", action.get("ref")),
                    "status": "pending",
                }
                for idx, action in enumerate(proposed)
            ]

        return {
            "run_id": str(run.run_id),
            "agent": run.agent,
            "status": run.status.value,
            "finished": run.status not in (RunStatus.pending, RunStatus.running),
            "error": run.error or (run.summary.error if run.summary else None),
            "findings": run.summary.findings if run.summary else {},
            "artifacts": [artifact.name for artifact in run.artifacts],
            "actions": recorded,
            "url": f"{ui_url}/runs/{run.run_id}",
        }

    @mcp.tool(annotations=READ_ONLY)
    async def get_artifact_url(
        run_id: UUID,
        artifact: Annotated[
            str,
            Field(description="Artifact name, as listed by get_run or get_result."),
        ],
    ) -> dict[str, Any]:
        """Get a short-lived signed URL to download one of a run's artifacts."""
        user = current_user_email()
        try:
            url = await client.get_artifact_url(run_id, artifact, on_behalf_of=user)
        except HackbotAPIError as exc:
            raise _api_error(exc, f"Artifact '{artifact}' of run {run_id}") from exc
        result: dict[str, Any] = {"artifact": artifact, "url": url}
        if artifact == PATCH_ARTIFACT:
            result["note"] = (
                "An mbox of the run's commits: download it (the URL expires "
                "soon), e.g. `curl -fsSL -o changes.patch '<url>'`, then apply "
                "it with `git am changes.patch`."
            )
        return result

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
            openWorldHint=True,
        )
    )
    async def apply_actions(run_id: UUID) -> dict[str, Any]:
        """Apply ALL of a run's unapplied actions at once. Cannot be undone.

        That is every action whose status is "pending" or "failed": failed
        ones are retried. Only after listing each of them and its parameters
        to the user (get_result) and getting their explicit approval. Only the user
        who started the run may apply its actions.
        """
        user = current_user_email()
        run = await _get_run(run_id, user)
        if (run.requested_by or "").strip().lower() != user:
            raise ToolError(
                "Only the user who started this run can apply its actions; "
                "use the Hackbot UI otherwise"
            )
        if run.status != RunStatus.succeeded:
            raise ToolError(
                f"The run has status '{run.status.value}'; only a succeeded "
                "run's actions can be applied"
            )
        try:
            actions = await client.apply_actions(run_id, on_behalf_of=user)
        except HackbotAPIError as exc:
            raise _api_error(exc, f"Run {run_id}") from exc
        log.info(
            "apply_actions: %s applied run %s's actions: %s",
            user,
            run_id,
            ", ".join(f"{a.type}={a.status}" for a in actions) or "none",
        )
        return {
            "run_id": str(run_id),
            "all_applied": actions.all_applied,
            "actions": [
                {
                    "idx": action.idx,
                    "type": action.type,
                    "status": action.status,
                    "result": action.result,
                    "error": action.error,
                }
                for action in actions
            ],
        }

    return mcp


class _DropQueryString(logging.Filter):
    """Drop query strings from uvicorn's access log.

    Google's redirect to /auth/callback carries the authorization code in its
    query string.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn logs (client, method, path with query, http version, status).
        if isinstance(record.args, tuple) and len(record.args) == 5:
            args = list(record.args)
            if isinstance(args[2], str):
                args[2] = args[2].split("?", 1)[0]
            record.args = tuple(args)
        return True


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # httpx logs every request's URL at INFO, and FastMCP sends Google's
    # tokeninfo the access token as a query parameter.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").addFilter(_DropQueryString())


def init_sentry(settings: Settings) -> None:
    sentry_sdk.init(
        dsn=settings.sentry_dsn,
        environment=settings.environment,
        # Incoming OAuth requests carry credentials outside the headers the
        # SDK always filters (Authorization, cookies, ...): /auth/callback's
        # query string has Google's authorization code, /token's form body
        # the codes and refresh tokens, and the frames handling them hold
        # them in locals. The user's email is set explicitly (current_user).
        data_collection={
            "user_info": True,
            "cookies": {"mode": "off"},
            "http_headers": {"request": {"mode": "denylist"}},
            "http_bodies": [],
            "url_query_params": {"mode": "off"},
            "stack_frame_variables": False,
        },
        # Its breadcrumbs and spans record each request's query string
        # unsanitized, which for Google's tokeninfo is the access token.
        disabled_integrations=[HttpxIntegration()],
    )


def main() -> None:
    configure_logging()
    settings = Settings()
    if settings.sentry_dsn:
        init_sentry(settings)
    create_server(settings).run(
        transport="streamable-http",
        host="0.0.0.0",
        port=settings.port,
        # Cloud Run spreads a client's requests across instances, which share
        # no session state.
        stateless_http=True,
    )


if __name__ == "__main__":
    main()
