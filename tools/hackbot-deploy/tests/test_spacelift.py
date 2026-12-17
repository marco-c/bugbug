import json
from typing import Any

import pytest
import requests
from hackbot_deploy import spacelift
from hackbot_deploy.deploy import DeployError

TARGET = spacelift.Target(stack_id="hackbot-dev", api_key_id="KEY")
URL = "https://mozilla.app.spacelift.io/stack/hackbot-dev/run/RUN"


class Response:
    def __init__(self, body: Any, status_code: int = 200) -> None:
        self.body = body
        self.status_code = status_code
        self.text = json.dumps(body)

    def json(self) -> Any:
        return self.body


class FakeSpacelift:
    """Answers the login, the trigger, then each history poll in turn."""

    def __init__(self, *histories: list[dict[str, Any]], login: Any = None) -> None:
        self.histories = list(histories)
        self.login = login or {"data": {"apiKeyUser": {"jwt": "JWT"}}}
        self.requests: list[dict[str, Any]] = []

    def __call__(
        self, url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float
    ) -> Response:
        assert url == spacelift.GRAPHQL_URL
        self.requests.append({"json": json, "auth": headers.get("Authorization")})
        query = json["query"]
        if "apiKeyUser" in query:
            return Response(self.login)
        if "runTrigger" in query:
            return Response({"data": {"runTrigger": {"id": "RUN"}}})
        history = self.histories.pop(0)
        return Response({"data": {"stack": {"run": {"history": history}}}})


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def t(state: str, version: int, terminal: bool = False) -> dict[str, Any]:
    return {"state": state, "stateVersion": version, "terminal": terminal}


def run(fake: FakeSpacelift, timeout: float = 3600) -> str:
    clock = Clock()
    return spacelift.apply(
        TARGET,
        id_token=lambda: "GOOGLE-ID-TOKEN",
        post=fake,
        timeout_seconds=timeout,
        sleep=clock.sleep,
        clock=clock,
        log=lambda _: None,
    )


def test_logs_in_with_the_id_token_triggers_and_waits_for_finished() -> None:
    fake = FakeSpacelift(
        [t("QUEUED", 1)],
        [t("QUEUED", 1), t("PLANNING", 2)],
        [
            t("QUEUED", 1),
            t("PLANNING", 2),
            t("APPLYING", 3),
            t("FINISHED", 4, terminal=True),
        ],
    )
    assert run(fake) == URL
    login, trigger, *polls = fake.requests
    assert login["json"]["variables"] == {"id": "KEY", "secret": "GOOGLE-ID-TOKEN"}
    assert login["auth"] is None
    assert trigger["json"]["variables"] == {"stack": "hackbot-dev"}
    assert trigger["auth"] == "Bearer JWT"
    assert len(polls) == 3
    assert all(
        p["json"]["variables"] == {"stack": "hackbot-dev", "run": "RUN"} for p in polls
    )


@pytest.mark.parametrize(
    "state", ["FAILED", "DISCARDED", "CANCELED", "STOPPED", "SKIPPED"]
)
def test_any_other_terminal_state_fails(state: str) -> None:
    fake = FakeSpacelift([t("PLANNING", 1), t(state, 2, terminal=True)])
    with pytest.raises(DeployError, match=f"ended {state}: {URL}"):
        run(fake)


def test_a_run_waiting_for_a_confirm_fails_at_once() -> None:
    fake = FakeSpacelift([t("PLANNING", 1), t("UNCONFIRMED", 2)])
    with pytest.raises(DeployError, match="needs a confirm"):
        run(fake)


def test_gives_up_after_the_timeout() -> None:
    fake = FakeSpacelift(*[[t("APPLYING", 1)]] * 10)
    with pytest.raises(DeployError, match="still APPLYING after 30s"):
        run(fake, timeout=30)


def test_graphql_errors_are_reported() -> None:
    fake = FakeSpacelift(login={"errors": [{"message": "unauthorized"}]})
    with pytest.raises(DeployError, match="Spacelift: unauthorized"):
        run(fake)


def test_target_is_what_the_trigger_passed() -> None:
    assert spacelift.target("hackbot-dev", "KEY") == TARGET


def test_no_target_until_the_trigger_passes_one() -> None:
    assert spacelift.target("", "") is None


@pytest.mark.parametrize(("stack", "key"), [("hackbot-dev", ""), ("", "KEY")])
def test_half_a_target_fails(stack: str, key: str) -> None:
    with pytest.raises(DeployError, match="only one"):
        spacelift.target(stack, key)


class FakeResponse:
    def __init__(self, text: str, status: int = 200) -> None:
        self.text = text
        self.status_code = status
        self.ok = status < 400

    def raise_for_status(self) -> None:
        if not self.ok:
            raise requests.HTTPError(f"{self.status_code}")


ACCOUNT = "dev-release@moz-fx-hackbot-nonprod.iam.gserviceaccount.com"


def metadata(identity: FakeResponse):
    calls: list[str] = []

    def get(url: str, **kwargs: Any) -> FakeResponse:
        calls.append(url)
        assert kwargs["headers"] == {"Metadata-Flavor": "Google"}
        if url.endswith("/default/email"):
            return FakeResponse(ACCOUNT + "\n")
        assert url.endswith(f"/{ACCOUNT}/identity")
        assert kwargs["params"]["audience"] == spacelift.AUDIENCE
        return identity

    return get, calls


def test_the_id_token_is_asked_for_by_the_build_account_email() -> None:
    get, calls = metadata(FakeResponse("ID-TOKEN"))
    assert spacelift.google_id_token(get=get) == "ID-TOKEN"
    assert len(calls) == 2


def test_the_account_mints_its_own_token_if_the_metadata_server_refuses() -> None:
    get, _ = metadata(
        FakeResponse("please provide a user-specified service account", 404)
    )
    minted: list[tuple[str, str]] = []

    def generate(account: str, audience: str) -> str:
        minted.append((account, audience))
        return "MINTED"

    assert spacelift.google_id_token(get=get, generate=generate) == "MINTED"
    assert minted == [(ACCOUNT, spacelift.AUDIENCE)]


def test_both_refusing_says_why() -> None:
    get, _ = metadata(FakeResponse("nope", 404))

    def generate(account: str, audience: str) -> str:
        raise RuntimeError("403 permission denied")

    with pytest.raises(DeployError, match="404 nope.*403 permission denied"):
        spacelift.google_id_token(get=get, generate=generate)
