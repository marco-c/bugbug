"""Ask prod to promote what a stage release released.

After a stage release, the build publishes one message per agent or service
it released to prod's promotions topic (webservices-infra,
hackbot/tf/modules/resources/promotion.tf). Prod's own Cloud Build triggers
promote it, as prod's release account: agents at once, services once approved.

A message only names what to promote and the commit it was released from:
``{"kind": "agents", "name": "agents/bug-fix", "revision": "<sha>"}``. Prod
reads the images from stage's deployment record itself, and runs this tool at
that commit only if it's on the default branch.
"""

import base64
import json
import re
from collections.abc import Callable, Iterable
from typing import Any

from hackbot_deploy.deploy import DeployError, split_id

PUBSUB_URL = "https://pubsub.googleapis.com/v1"
_TOPIC = re.compile(
    r"projects/[a-z][a-z0-9-]{4,28}[a-z0-9]/topics/[A-Za-z][\w.~+%-]{2,254}"
)
_REVISION = re.compile(r"[0-9a-f]{40}")

Post = Callable[..., Any]


def message(name: str, revision: str) -> dict[str, Any]:
    """The Pub/Sub message asking prod to promote ``name`` as released at ``revision``."""
    kind, _ = split_id(name)
    data = {"kind": kind, "name": name, "revision": revision}
    return {"data": base64.b64encode(json.dumps(data).encode()).decode()}


def request(post: Post, topic: str, names: Iterable[str], revision: str) -> list[str]:
    """Publish a promotion request for each name; return the message IDs."""
    if not _TOPIC.fullmatch(topic):
        raise DeployError(f"not a Pub/Sub topic: {topic!r}")
    if not _REVISION.fullmatch(revision):
        raise DeployError(f"not a commit: {revision!r}")
    messages = [message(name, revision) for name in names]
    if not messages:
        return []
    response = post(
        f"{PUBSUB_URL}/{topic}:publish", json={"messages": messages}, timeout=30
    )
    if response.status_code >= 400:
        raise DeployError(
            f"publishing to {topic}: HTTP {response.status_code}: {response.text[:500]}"
        )
    return list(response.json().get("messageIds", []))
