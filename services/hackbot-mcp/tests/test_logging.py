"""Credentials must not reach the logs or Sentry."""

import logging

import httpx
import sentry_sdk
from conftest import settings
from hackbot_mcp import server
from starlette.requests import Request

SECRET = "ya29.secret-access-token"


async def _call_tokeninfo() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    ) as client:
        await client.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"access_token": SECRET},
        )


async def test_httpx_requests_are_not_logged(caplog):
    server.configure_logging()
    caplog.set_level(logging.INFO)

    await _call_tokeninfo()

    assert SECRET not in caplog.text


def test_access_log_drops_query_strings():
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1", "GET", "/auth/callback?code=4/secret&state=s", "1.1", 302),
        None,
    )

    assert server._DropQueryString().filter(record)

    assert record.getMessage() == '127.0.0.1:1 - "GET /auth/callback HTTP/1.1" 302'


async def test_sentry_events_do_not_carry_the_token():
    events = []
    server.init_sentry(settings(sentry_dsn="https://key@sentry.example/1"))
    sentry_sdk.get_client().options["before_send"] = lambda event, hint: events.append(
        event
    )
    try:
        await _call_tokeninfo()
        sentry_sdk.capture_message("something failed")
    finally:
        sentry_sdk.init()

    assert len(events) == 1
    assert SECRET not in repr(events[0])


async def test_sentry_events_do_not_carry_incoming_oauth_credentials(hackbot):
    events = []
    server.init_sentry(settings(sentry_dsn="https://key@sentry.example/1"))
    scrub = sentry_sdk.get_client().options["before_send"]
    sentry_sdk.get_client().options["before_send"] = lambda event, hint: events.append(
        scrub(event, hint) if scrub else event
    )
    try:
        # Built after Sentry, which instruments Starlette apps as they're built.
        app = server.create_server(settings(), hackbot=hackbot).http_app()

        async def fail(request: Request):
            await request.form()
            raise RuntimeError("callback failed")

        app.add_route("/fail", fail, methods=["GET", "POST"])
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            await client.post(
                f"/fail?code={SECRET}&state={SECRET}",
                data={"code": SECRET, "refresh_token": SECRET, "code_verifier": SECRET},
                headers={"Authorization": f"Bearer {SECRET}"},
            )
    finally:
        sentry_sdk.init()

    assert events, "the failure was not captured"
    for event in events:
        assert SECRET not in repr(event)
