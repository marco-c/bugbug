import base64
import json
from typing import Any

import pytest
from hackbot_deploy import promotion_request
from hackbot_deploy.deploy import DeployError

TOPIC = "projects/moz-fx-hackbot-prod/topics/hackbot-promotions"
SHA = "a" * 40


class Response:
    def __init__(self, body: Any, status_code: int = 200) -> None:
        self.body = body
        self.status_code = status_code
        self.text = json.dumps(body)

    def json(self) -> Any:
        return self.body


class FakePubSub:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, url: str, *, json: dict[str, Any], timeout: float) -> Response:
        self.calls.append((url, json))
        ids = [str(i) for i in range(len(json["messages"]))]
        return Response({"messageIds": ids}, self.status_code)


def decoded(body: dict[str, Any]) -> list[dict[str, str]]:
    return [json.loads(base64.b64decode(m["data"])) for m in body["messages"]]


def test_publishes_one_message_per_name_in_one_request() -> None:
    fake = FakePubSub()
    ids = promotion_request.request(
        fake, TOPIC, ["agents/bug-fix", "services/hackbot-api"], SHA
    )
    assert ids == ["0", "1"]
    [(url, body)] = fake.calls
    assert url == f"https://pubsub.googleapis.com/v1/{TOPIC}:publish"
    assert decoded(body) == [
        {"kind": "agents", "name": "agents/bug-fix", "revision": SHA},
        {"kind": "services", "name": "services/hackbot-api", "revision": SHA},
    ]


def test_nothing_released_publishes_nothing() -> None:
    fake = FakePubSub()
    assert promotion_request.request(fake, TOPIC, [], SHA) == []
    assert fake.calls == []


@pytest.mark.parametrize(
    ("topic", "revision", "error"),
    [
        ("hackbot-promotions", SHA, "not a Pub/Sub topic"),
        (f"{TOPIC}/../x", SHA, "not a Pub/Sub topic"),
        (TOPIC, "main", "not a commit"),
        (TOPIC, "", "not a commit"),
    ],
)
def test_bad_input_is_refused_before_publishing(
    topic: str, revision: str, error: str
) -> None:
    fake = FakePubSub()
    with pytest.raises(DeployError, match=error):
        promotion_request.request(fake, topic, ["agents/bug-fix"], revision)
    assert fake.calls == []


def test_only_agents_and_services() -> None:
    with pytest.raises(DeployError, match="not a deployable"):
        promotion_request.request(FakePubSub(), TOPIC, ["tools/x"], SHA)


def test_a_failed_publish_fails() -> None:
    with pytest.raises(DeployError, match="HTTP 403"):
        promotion_request.request(FakePubSub(403), TOPIC, ["agents/bug-fix"], SHA)
