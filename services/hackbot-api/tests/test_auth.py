import inspect

import pytest
from app import auth
from cachecontrol.adapter import CacheControlAdapter
from fastapi import HTTPException
from google.auth import exceptions as google_auth_exceptions
from google.oauth2 import id_token


@pytest.mark.parametrize(
    "auth_function, kwargs",
    [
        (auth.require_api_key, {"x_api_key": None}),
        (auth.require_push_auth, {}),
    ],
    ids=["require_api_key", "require_push_auth"],
)
@pytest.mark.parametrize(
    "error",
    [
        ValueError(),
        google_auth_exceptions.GoogleAuthError(),
        google_auth_exceptions.TransportError(),
    ],
)
def test_google_token_errors_return_401(monkeypatch, auth_function, kwargs, error):
    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(auth.settings, "hackbot_api_url", "https://hackbot.example")
    monkeypatch.setattr(auth.settings, "push_auth_audience", "https://push.example")
    monkeypatch.setattr(
        auth.settings,
        "push_auth_service_account",
        "pusher@example.iam.gserviceaccount.com",
    )

    monkeypatch.setattr(id_token, "verify_oauth2_token", fail)

    with pytest.raises(HTTPException) as exc:
        auth_function(authorization="Bearer bad", **kwargs)

    assert exc.value.status_code == 401


@pytest.mark.parametrize("dependency", [auth.require_api_key, auth.require_push_auth])
def test_google_auth_dependencies_are_synchronous(dependency):
    # They block on a network request to Google, so FastAPI must run them in
    # its threadpool rather than on the event loop.
    assert not inspect.iscoroutinefunction(dependency)


def test_google_token_verification_uses_cached_cert_session(monkeypatch):
    # Without a caching transport, google-auth fetches Google's certs over
    # HTTPS on every request.
    seen = []

    def verify(_token, request, **_kwargs):
        seen.append(request)
        return {"email": "listener@example.iam.gserviceaccount.com"}

    monkeypatch.setattr(id_token, "verify_oauth2_token", verify)
    monkeypatch.setattr(auth.settings, "hackbot_api_url", "https://hackbot.example")
    monkeypatch.setattr(
        auth.settings,
        "allowed_service_accounts",
        ["listener@example.iam.gserviceaccount.com"],
    )
    monkeypatch.setattr(auth.settings, "push_auth_audience", "https://push.example")
    monkeypatch.setattr(
        auth.settings,
        "push_auth_service_account",
        "listener@example.iam.gserviceaccount.com",
    )

    auth.require_api_key(x_api_key=None, authorization="Bearer token")
    auth.require_push_auth(authorization="Bearer token")

    assert seen == [auth._google_certs_request, auth._google_certs_request]
    adapter = auth._google_certs_request.session.get_adapter(
        "https://www.googleapis.com/"
    )
    assert isinstance(adapter, CacheControlAdapter)
