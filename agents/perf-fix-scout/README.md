# perf-fix-scout

Decides whether a Bugzilla bug is simple enough for Hackbot to solve on its own,
and if so hands it to the [`bug-fix`](../bug-fix/) agent, which fixes it and
submits the patch to Phabricator. Any other bug is left untouched.

## How it works

The run pulls the bug and its comments through the Bugzilla
[broker](hackbot_agents/perf_fix_scout/broker.py), then asks Claude for a
verdict. Claude can read related bugs and attachment lists through the broker and
look up the code on Searchfox; it has no checkout and cannot edit or run anything.
What counts as capable is in
[`prompts/system.md`](hackbot_agents/perf_fix_scout/prompts/system.md): the bug
says clearly what to do, the code to change was found and the change is small,
the fix can be checked in a Linux container, and nobody is already working on it.

- **Capable**: the run records two actions, in this order:

  1. a comment on the bug, rendered from
     [`templates/comment.md`](hackbot_agents/perf_fix_scout/templates/comment.md)
     with the model's reasoning in its **Analysis** section;
  2. an `agents.start_run` that starts `bug-fix` on the bug once this run has
     succeeded.

  The comment is how the analysis reaches the fix: `bug-fix` starts from the bug
  alone, in a run of its own, and reads the comment there with the rest of the
  bug. The hand-off is recorded by code, so the model never picks the agent or
  the bug.

- **Not capable**: nothing is recorded.
- **Skipped** without asking the model:
  - a resolved bug;
  - a security or restricted bug: one in a Bugzilla group, or with a `sec-`,
    `csectype-` or `security` keyword;
  - a bug hackbot was already requested on. That is a pending `needinfo?` for
    hackbot, which starts a `bug-fix` run of its own, or a comment from hackbot,
    which a run that was already there leaves behind;
  - a bug that already has a fix attached: a Phabricator revision or a patch
    that isn't obsolete.

A run fails, without a verdict, when the bug or its comments can't be read.

The actions are auto-applied: a run that judged the bug capable sets
`findings.auto_apply`, which hackbot-api requires before applying anything
unattended. On a run with `require_review`, the comment and the hand-off both
wait for someone to apply them. `summary.json`'s `findings` carries `capable`,
`reasoning`, `auto_apply` and `skip_reason`.

## Triggers

bugbot's `perf_fix_scout` rule starts a run for each bug newly filed by a
Mozilla employee in the Testing components the performance team owns
(Performance, mozperftest, Raptor, Talos, AWSY, Condprofile). The agent itself is
not tied to those components or to who filed the bug.

## Input

- `BUG_ID`: the Bugzilla bug.
- `MODEL`, `MAX_TURNS`, `EFFORT` (optional): Claude settings.

## Running locally

With `ANTHROPIC_API_KEY`, `BUGZILLA_API_URL` and `BUGZILLA_API_KEY` in the repo
root's `.env`:

```sh
BUG_ID=1234567 docker compose --env-file .env -f agents/perf-fix-scout/compose.yml up perf-fix-scout-agent --build
```

This names the agent's own compose file because the root `docker-compose.yml`
also loads every other agent's, and fails unless all the variables they require
are set.

A local run records the actions but doesn't apply them, so nothing is posted and
`bug-fix` is not started. Artifacts are written to `~/hackbot/artifacts/<run_id>`.

## Tests

```sh
cd agents/perf-fix-scout
uv run --extra dev pytest tests/
```
