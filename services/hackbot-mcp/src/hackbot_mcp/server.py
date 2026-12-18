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
from typing import Any

import httpx
import sentry_sdk
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from hackbot_client import (
    HackbotAPIError,
    HackbotClient,
    Identity,
)
from mcp.types import ToolAnnotations
from sentry_sdk.integrations.httpx import HttpxIntegration
from starlette.requests import Request
from starlette.responses import JSONResponse

from hackbot_mcp import __version__
from hackbot_mcp.auth import MozillaGoogleProvider, UnauthorizedError
from hackbot_mcp.auth import current_user as _current_user
from hackbot_mcp.config import Settings
from hackbot_mcp.storage import build_storage, purge_expired

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
Hackbot runs AI agents for Firefox development (fixing bugs, triaging, \
repairing CI failures, resolving uplift conflicts, ...) as remote jobs. Each \
run takes from minutes to over an hour.

- Use list_agents for the agents and their input schemas.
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

    @mcp.tool(annotations=READ_ONLY)
    async def list_agents() -> list[dict[str, Any]]:
        """List the Hackbot agents: their names, descriptions and input schemas."""
        user = current_user_email()
        try:
            agents = await client.list_agents(on_behalf_of=user)
        except HackbotAPIError as exc:
            raise _api_error(exc, "Agents") from exc
        return [agent.model_dump(mode="json") for agent in agents]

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
