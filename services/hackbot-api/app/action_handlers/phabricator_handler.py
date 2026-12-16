"""Apply-side Phabricator actions: submit an already-built diff payload.

``SubmitPatchHandler`` creates a revision and ``UpdatePatchHandler`` adds a diff
to an existing one — one handler per recorded action type, so neither carries
the other's conditionals. What they share (loading the diff artifact, the
``creatediff`` call, the transactions common to both edits) lives in the
module-level helpers above them.

Pairs with the recording side in ``actions/phabricator.py`` and the payload
built agent-side in ``hackbot_runtime.changes.build_phabricator_diff`` (while
the agent still has its own checkout — nothing here ever touches git, a
local repo, or ``moz-phab``). Talks to Phabricator's Conduit API through the
shared ``phabricator_client`` lib, a small ``httpx``-based client that avoids
``libmozdata``'s heavier, bulk/futures-oriented client for these single
lightweight calls.
"""

import json
import logging
import os
import re
from collections.abc import Sequence
from typing import Any

from phabricator_client import PhabricatorClient

from app.action_handlers.base import ActionResult, ApplyContext
from app.agents import AGENT_REGISTRY
from app.config import settings

log = logging.getLogger(__name__)

_DIFF_ARTIFACT_KEY = "changes/phabricator_diff.json"


def _client() -> PhabricatorClient:
    """A client for one action; the caller closes it with ``async with``."""
    return PhabricatorClient(settings.phabricator)


async def _conduit_request(
    client: PhabricatorClient, method: str, **payload: Any
) -> dict:
    return await client.conduit_request(method, **payload)


# Repository PHIDs looked up by name, kept for the life of the process.
_repository_phids: dict[str, str] = {}


async def _repository_phid(client: PhabricatorClient) -> str:
    """The target repository's PHID, needed on every `differential.creatediff` call.

    Prefers an explicit `PHABRICATOR_REPOSITORY_PHID` (simplest, most robust —
    the recommended way to configure this in production) and falls back to a
    `diffusion.repository.search` lookup by short name
    (`PHABRICATOR_REPOSITORY_NAME`, default "mozilla-central") otherwise.
    """
    configured = os.environ.get("PHABRICATOR_REPOSITORY_PHID")
    if configured:
        return configured

    name = os.environ.get("PHABRICATOR_REPOSITORY_NAME", "mozilla-central")
    if name in _repository_phids:
        return _repository_phids[name]
    result = await _conduit_request(client, "diffusion.repository.search")
    for repository in result.get("data", []):
        fields = repository.get("fields", {})
        if fields.get("shortName") == name or fields.get("name") == name:
            _repository_phids[name] = repository["phid"]
            return repository["phid"]
    raise RuntimeError(f"Could not find a Phabricator repository named '{name}'")


async def _revision_phid(client: PhabricatorClient, revision_id: int) -> str | None:
    """The PHID of ``D<revision_id>``, or None (logged) when there is no such revision."""
    result = await _conduit_request(
        client, "differential.revision.search", constraints={"ids": [revision_id]}
    )
    data = result.get("data") or []
    if not data:
        log.warning("Parent revision D%s not found; filing unstacked", revision_id)
        return None
    return data[0]["phid"]


async def _reviewer_phids(client: PhabricatorClient, reviewers: list[str]) -> list[str]:
    """Resolve usernames and ``#group`` names to PHIDs; raise if any is unknown."""
    usernames = [r for r in reviewers if not r.startswith("#")]
    slugs = [r.removeprefix("#") for r in reviewers if r.startswith("#")]
    phids: dict[str, str] = {}
    if usernames:
        result = await _conduit_request(
            client, "user.search", constraints={"usernames": usernames}
        )
        for user in result["data"]:
            phids[user["fields"]["username"].lower()] = user["phid"]
    if slugs:
        result = await _conduit_request(
            client, "project.search", constraints={"slugs": slugs}
        )
        for slug, match in result["maps"]["slugMap"].items():
            phids[f"#{slug}".lower()] = match["projectPHID"]

    unknown = [r for r in reviewers if r.lower() not in phids]
    if unknown:
        raise ValueError(f"Unknown Phabricator reviewers: {', '.join(unknown)}")
    return [phids[r.lower()] for r in reviewers]


# moz-phab's arc commit-message template (see mozphab.commits) — replicated so
# the local:commits message we store matches what moz-phab itself would write.
_ARC_COMMIT_MESSAGE_TEMPLATE = """
{title}

Summary:
{body}

Test Plan:
{test_plan}

Reviewers: {reviewers}

Subscribers:

Bug #: {bug_id}
""".strip()


# Strip any WIP prefix from agent-provided titles. Phabricator's
# ``plan-changes`` transaction already represents draft state, so keeping WIP
# in the visible title only adds cleanup work when promoting to review.
_WIP_PREFIX_RE = re.compile(r"^(?:WIP[: ]|WIP$)", re.IGNORECASE)


def _revision_title(title: str) -> str:
    return _WIP_PREFIX_RE.sub("", title).strip()


async def _revision_fields(client: PhabricatorClient, revision_id: int) -> dict:
    """The current fields (title/summary/status) of an existing revision."""
    result = await _conduit_request(
        client, "differential.revision.search", constraints={"ids": [int(revision_id)]}
    )
    data = result.get("data") or []
    return data[0].get("fields", {}) if data else {}


async def _diff_commits(client: PhabricatorClient, diff_id: Any) -> list[dict]:
    """Return a diff's existing local commits from ``differential.diff.search``."""
    if not diff_id:
        return []

    result = await _conduit_request(
        client,
        "differential.diff.search",
        constraints={"ids": [int(diff_id)]},
        attachments={"commits": True},
        limit=1,
    )
    data = result.get("data") or []
    if not data:
        return []

    commits = data[0].get("attachments", {}).get("commits", {}).get("commits", [])
    return commits if isinstance(commits, list) else []


def _local_commit_author_fields(previous_commits: list[dict]) -> dict[str, str]:
    """Return the previous diff's commit author identity."""
    if not previous_commits:
        return {}

    previous_author = previous_commits[-1].get("author") or {}
    if not previous_author.get("name") or not previous_author.get("email"):
        log.warning(
            "Could not preserve local commit author: previous diff author metadata "
            "is incomplete"
        )
        return {}

    return {
        "author": previous_author["name"],
        "authorEmail": previous_author["email"],
    }


def _arc_commit_message(
    title: str,
    summary: str | None,
    test_plan: str | None,
    bug_id: Any,
    url: str,
    reviewers: list[str] | None = None,
) -> str:
    """Build moz-phab's arc commit message, with the Differential Revision URL.

    Mirrors ``Commit.build_arc_commit_message`` + ``amend_revision_url`` so the
    reconstructed commit reads identically to a moz-phab submission.
    """
    body = summary or ""
    if body:
        body += "\n"
    body += f"\nDifferential Revision: {url}"
    return _ARC_COMMIT_MESSAGE_TEMPLATE.format(
        title=title,
        body=body,
        test_plan=test_plan or "",
        reviewers=", ".join(reviewers or []),
        bug_id=bug_id if bug_id is not None else "",
    )


async def _set_local_commits(
    client: PhabricatorClient,
    diff_id: Any,
    local_commits: dict,
    title: str,
    summary: str | None,
    test_plan: str | None,
    bug_id: Any,
    revision_id: int,
    reviewers: list[str] | None = None,
) -> None:
    """Complete and store moz-phab's ``local:commits`` diff property.

    The git-derived fields (author/time/tree/parents/node) come from the
    agent-built artifact; ``summary`` (the resolved revision title) and the
    arc-formatted ``message`` are filled in here, since they need the revision
    URL.
    """
    message = _arc_commit_message(
        title, summary, test_plan, bug_id, client.revision_url(revision_id), reviewers
    )
    for commit_info in local_commits.values():
        commit_info["summary"] = title
        commit_info["message"] = message

    await _conduit_request(
        client,
        "differential.setdiffproperty",
        diff_id=diff_id,
        name="local:commits",
        data=json.dumps(local_commits),
    )


def _comment(params: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"type": "comment", "value": params["text"]}]


def _inline_comment(params: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "inline",
            "value": {
                "diff": params["diff_id"],
                "path": params["file_path"],
                "isNewFile": params["on_new_side"],
                "line": params["line"],
                # Phabricator counts every covered line; we record the extra ones.
                "length": params["line_length"] + 1,
                "content": params["content"],
            },
        }
    ]


def _inline_done(params: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "inline.done",
            "value": {"commentPHID": params["comment_phid"], "done": True},
        }
    ]


# The `differential.revision.edit` transactions of each action type that only
# edits a revision. These and `phabricator.update_patch` actions on the same
# revision are applied as one edit, so reviewers get one email.
_REVISION_EDITS = {
    "phabricator.add_comment": _comment,
    "phabricator.add_inline_comment": _inline_comment,
    "phabricator.mark_inline_comment_done": _inline_done,
}
_GROUPED_TYPES = {*_REVISION_EDITS, "phabricator.update_patch"}


async def _edit_revision(
    revision_id: int, transactions: list[dict[str, Any]]
) -> ActionResult:
    try:
        async with _client() as client:
            await _conduit_request(
                client,
                "differential.revision.edit",
                objectIdentifier=revision_id,
                transactions=transactions,
            )
    except Exception as exc:
        log.exception("Failed to edit revision D%s", revision_id)
        return ActionResult.failed(str(exc))
    return ActionResult.ok()


class AddCommentHandler:
    async def apply(self, params: dict[str, Any], ctx: ApplyContext) -> ActionResult:
        return await _edit_revision(params["revision_id"], _comment(params))


class AddInlineCommentHandler:
    async def apply(self, params: dict[str, Any], ctx: ApplyContext) -> ActionResult:
        return await _edit_revision(params["revision_id"], _inline_comment(params))


class MarkInlineCommentDoneHandler:
    async def apply(self, params: dict[str, Any], ctx: ApplyContext) -> ActionResult:
        return await _edit_revision(params["revision_id"], _inline_done(params))


class EditRevisionHandler:
    """Applies a group of actions on one revision as a single edit.

    Internal: agents record the grouped actions, never this one.
    """

    async def apply(self, params: dict[str, Any], ctx: ApplyContext) -> ActionResult:
        if params["update"]:
            return await UpdatePatchHandler().apply(
                params["update"], ctx, extra_transactions=params["transactions"]
            )
        return await _edit_revision(params["revision_id"], params["transactions"])


def plan_revision_edits(actions: list[tuple[str, dict[str, Any]]]) -> list[list[int]]:
    """Group the actions that edit the same revision."""
    by_revision: dict[int, list[int]] = {}
    for idx, (action_type, params) in enumerate(actions):
        if action_type in _GROUPED_TYPES:
            by_revision.setdefault(params["revision_id"], []).append(idx)
    return [indices for indices in by_revision.values() if len(indices) > 1]


def merge_revision_edits(entries: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Combine the grouped actions into one edit, in order.

    A run has one diff, so if there are several patch updates the last one wins.
    """
    merged: dict[str, Any] = {
        "revision_id": entries[0][1]["revision_id"],
        "update": None,
        "transactions": [],
    }
    for action_type, params in entries:
        if action_type == "phabricator.update_patch":
            merged["update"] = params
        else:
            merged["transactions"] += _REVISION_EDITS[action_type](params)
    return merged


class SubmitPatchHandler:
    """Applies ``phabricator.submit_patch``: the diff becomes a new revision.

    Nothing exists on the Phabricator side yet, so the agent's title, summary,
    and bug id are what the revision gets, created in a single edit.
    """

    async def apply(self, params: dict[str, Any], ctx: ApplyContext) -> ActionResult:
        bug_id = params["bug_id"]
        summary = params.get("summary")
        test_plan = params.get("test_plan")
        reviewers = params.get("reviewers")

        if not str(bug_id).isdigit():
            return ActionResult.failed(
                f"bug_id {bug_id!r} is not a bug number; if it references a "
                "bugzilla.create_bug action, that action has not been applied."
            )

        try:
            raw = await ctx.download_artifact(_DIFF_ARTIFACT_KEY)
            submission = json.loads(raw)
        except Exception as exc:
            log.exception(
                "Failed to load Phabricator submission artifact for run %s", ctx.run_id
            )
            return ActionResult.failed(
                f"Could not load the Phabricator submission artifact for this run: {exc}"
            )

        try:
            async with _client() as client:
                # Resolve reviewers first, so an unknown name fails before anything
                # is created on Phabricator.
                reviewer_phids = (
                    await _reviewer_phids(client, reviewers) if reviewers else []
                )

                diff_result = await _conduit_request(
                    client,
                    "differential.creatediff",
                    repositoryPHID=await _repository_phid(client),
                    **submission["diff"],
                )

                # Reviewers are set only when the requester asked for them. A new
                # revision has no status yet, so plan-changes rides this same edit,
                # unless the agent opted in to filing its revisions ready for review.
                title = _revision_title(params["title"])
                transactions: list[dict[str, Any]] = [
                    {"type": "update", "value": diff_result["phid"]},
                    {"type": "title", "value": title},
                    {"type": "bugzilla.bug-id", "value": str(bug_id)},
                ]
                spec = AGENT_REGISTRY.get(ctx.agent)
                if spec is None or not spec.submit_patches_for_review:
                    transactions.append({"type": "plan-changes", "value": True})
                if summary:
                    transactions.append({"type": "summary", "value": summary})
                if test_plan:
                    transactions.append({"type": "testPlan", "value": test_plan})
                parent_revision_id = params.get("parent_revision_id")
                if parent_revision_id:
                    parent_phid = await _revision_phid(client, parent_revision_id)
                    if parent_phid:
                        transactions.append(
                            {"type": "parents.set", "value": [parent_phid]}
                        )
                if reviewer_phids:
                    transactions.append(
                        {"type": "reviewers.set", "value": reviewer_phids}
                    )

                revision_result = await _conduit_request(
                    client, "differential.revision.edit", transactions=transactions
                )
                revision_id = revision_result["object"]["id"]

                # Store commit info on the diff, exactly as moz-phab does *after*
                # creating the revision (so the message can embed the Differential
                # Revision URL). Without this, `moz-phab patch` on the revision
                # fails with "a diff without commit information detected".
                await _set_local_commits(
                    client,
                    diff_result["diffid"],
                    submission["local_commits"],
                    title,
                    summary,
                    test_plan,
                    bug_id,
                    revision_id,
                    reviewers,
                )
        except Exception as exc:
            log.exception("Failed to submit Phabricator diff for bug %s", bug_id)
            return ActionResult.failed(str(exc))

        return ActionResult.ok(
            {"revision_id": revision_id, "url": client.revision_url(revision_id)}
        )


class UpdatePatchHandler:
    """Applies ``phabricator.update_patch``: a new diff on an existing revision.

    Title, summary, and test plan change only when the agent passed new ones
    (to reword the commit message); bug id and review status are always left
    as they are, so an update never overwrites something a reviewer or the
    patch author has since edited. The revision's fields are read to rebuild
    the ``local:commits`` message, which has to match the revision. The
    previous diff's commit author is preserved so updating a patch does not
    silently replace the author's identity with Hackbot's synthetic commit
    identity. ``extra_transactions`` from other grouped actions on the revision
    ride the same edit.
    """

    async def apply(
        self,
        params: dict[str, Any],
        ctx: ApplyContext,
        extra_transactions: Sequence[dict[str, Any]] = (),
    ) -> ActionResult:
        revision_id = params["revision_id"]

        try:
            raw = await ctx.download_artifact(_DIFF_ARTIFACT_KEY)
            submission = json.loads(raw)
        except Exception as exc:
            log.exception(
                "Failed to load Phabricator submission artifact for run %s", ctx.run_id
            )
            return ActionResult.failed(
                f"Could not load the Phabricator submission artifact for this run: {exc}"
            )

        try:
            async with _client() as client:
                fields = await _revision_fields(client, revision_id)
                previous_diff_id = fields.get("diffID")
                author_fields = _local_commit_author_fields(
                    await _diff_commits(client, previous_diff_id)
                )
                for commit_info in submission["local_commits"].values():
                    commit_info.update(author_fields)

                diff_result = await _conduit_request(
                    client,
                    "differential.creatediff",
                    repositoryPHID=await _repository_phid(client),
                    **submission["diff"],
                )
                transactions: list[dict[str, Any]] = [
                    {"type": "update", "value": diff_result["phid"]}
                ]
                title = fields.get("title") or f"D{revision_id}"
                summary = fields.get("summary")
                test_plan = fields.get("testPlan")
                if params.get("title"):
                    title = _revision_title(params["title"])
                    transactions.append({"type": "title", "value": title})
                if params.get("summary"):
                    summary = params["summary"]
                    transactions.append({"type": "summary", "value": summary})
                if params.get("test_plan"):
                    test_plan = params["test_plan"]
                    transactions.append({"type": "testPlan", "value": test_plan})
                transactions += extra_transactions

                await _conduit_request(
                    client,
                    "differential.revision.edit",
                    objectIdentifier=revision_id,
                    transactions=transactions,
                )

                await _set_local_commits(
                    client,
                    diff_result["diffid"],
                    submission["local_commits"],
                    title,
                    summary,
                    test_plan,
                    fields.get("bugzilla.bug-id"),
                    revision_id,
                )
        except Exception as exc:
            log.exception("Failed to update Phabricator revision D%s", revision_id)
            return ActionResult.failed(str(exc))

        return ActionResult.ok()
