# autowebcompat-etp

A Claude agent that investigates web-compatibility reports where Firefox's
Enhanced Tracking Protection (ETP) may break a site. It drives a real Firefox
through the Firefox DevTools MCP server and reproduces the report. It then finds
the blocked resources responsible and proposes a fix: an entry for the ETP
exception list (`url-classifier-exceptions` in Remote Settings) or a SmartBlock
shim.

A run on a bug also records the Bugzilla actions the local runner posts by
default, as hackbot actions: the drafted comment, the combined screenshots, the
diagnosis tags and triage, and any close or needinfo the outcome suggests
(`bug_actions.py`, shared with the local runner). Auto-apply is off for this
agent in hackbot-api, so they reach the bug only once someone applies the run.

- `hackbot_agents/autowebcompat_etp/`: the agent (prompt, result schema, harness)
- `hackbot_agents/autowebcompat_etp_compare/`: a second agent that loads a site
  with and without tracker blocking and compares the screenshots
- `mcp/`: the ETP tools added to the DevTools MCP server (`set_etp_mode`,
  `get_content_blocking_log`, ...)
- `local_runner/`: a web UI to start runs, compare them and post the results to
  Bugzilla. See [local_runner/README.md](local_runner/README.md).
- `tests/`: agent tests

## Setting up with a coding agent

The Quick start below can be done by a coding agent such as Claude Code, except
for the secrets and the browser steps. An agent should:

The "Quick start step" numbers below refer to the sections of the Quick start.

1. **Tools (Quick start step 1).** Run the checks in step 1. If a tool is
   missing, list the missing ones and ask before installing anything. If
   `docker info` fails, ask the user to run `colima start --memory 8`. Don't
   start it unasked. Wait until they say it's running, then run `docker info`
   again. Without Docker, stop: the runner can't run anything.
2. **Code (Quick start step 2).** If the current directory is already a
   clone of this repo (it has `agents/autowebcompat-etp`), use it and don't
   clone again.
3. **UI (Quick start step 4).** Build it, and check that
   `agents/autowebcompat-etp/local_runner/web/dist/index.html` exists.
4. **Keys (Quick start step 3).** Ask the user to create `.env` in the repo
   root themselves, then wait until they say it's done. Check only that it
   exists (`test -f .env`). Never create, read, print or log `.env`, and
   never ask for the keys in the chat.
5. **Image.** Build the agent's image now, so the user's first
   run doesn't fail on it:

   ```sh
   docker compose -f agents/autowebcompat-etp/compose.yml --env-file .env build
   ```

   The first build takes several minutes, longer than a coding agent's
   default command timeout (2 minutes in Claude Code). Run it in the
   background, or with a timeout of at least 15 minutes. Redirect the output
   to a log file outside the repo and read only its last lines.

6. **Server (Quick start step 5).** Start it in the background, with
   its output redirected to a log file outside the repo, e.g.
   `~/hackbot/local-runner.log`. Don't run it in the foreground. If port 8000
   is taken (`lsof -a -iTCP:8000 -sTCP:LISTEN` prints something), start it
   with `PORT=` set to a free port, and use that port instead of 8000 in the
   next two steps.
7. **Check.** Within a few seconds the log shows either
   `Setup check passed.` or `WARNING:` lines, each saying what to fix. Then
   check the server and both keys:

   ```sh
   curl -s http://127.0.0.1:8000/api/config   # setup_problems: [], has_* true
   curl -s http://127.0.0.1:8000/api/models   # "fallback": false
   curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/api/whoami  # 200
   ```

   `has_*` only says a key is set. `"fallback": true` from `/api/models`
   means the Anthropic API rejected the key or couldn't be reached; its
   `error` field says which. A status other than 200 from `/api/whoami`
   means Bugzilla rejected the key. Report only these results and any
   `WARNING:` lines, never the keys themselves.

8. **Hand over.** Tell the user to open <http://127.0.0.1:8000> (or the port
   from step 6), and where the server's log is. A server started by a coding
   agent can stop when the agent's session ends. Give the user the command
   from step 5 to run in their own terminal if the page stops
   responding. Steps 6 and 7 (running a bug, reviewing and posting to
   Bugzilla) are for the user. Never post to Bugzilla or start a run unasked,
   because each run costs money.

## Quick start

These steps take you from nothing to a finished run in the local runner UI. Run
every command from the repo root unless a step says otherwise.

### 1. Install the tools

- **git**
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, which runs
  the Python code and installs the Python version it needs (3.14)
- **[Node.js](https://nodejs.org/) 22.12 or newer** (or 20.19+) and
  **[pnpm](https://pnpm.io/installation)**, to build the UI
- **Docker** with [Colima](https://github.com/abiosoft/colima) as the engine:
  runs download a fresh Firefox Nightly inside a container.

On macOS with [Homebrew](https://brew.sh/), one command installs everything:

```sh
brew install git uv node pnpm colima docker docker-compose
```

Check them:

```sh
git --version && uv --version && node --version && pnpm --version
docker info > /dev/null && echo "docker engine running"
```

`docker info` fails if no engine is running (see step 5). `docker compose
version` alone passes even then, so it isn't a check.

### 2. Get the code

```sh
git clone https://github.com/mozilla/bugbug.git
cd bugbug
```

### 3. Add your keys

Create a file named `.env` in the repo root (the `bugbug` directory). Never
commit it. You create and fill this file yourself. If a coding agent is helping
you, it must not write, read or print it, and you must not paste the keys into
the chat.

```dotenv
ANTHROPIC_API_KEY=sk-ant-...
BUGZILLA_API_URL=https://bugzilla.mozilla.org/rest
BUGZILLA_API_KEY=...
```

- `ANTHROPIC_API_KEY`: from the [Claude Console](https://console.anthropic.com/)
  under API keys. Every run uses it and costs money, typically $0.20 to $0.60
  per run.
- `BUGZILLA_API_KEY`: from Bugzilla under Preferences → API Keys. The agent
  only reads bugs. Nothing is posted until you approve it in the UI (step 7).

### 4. Build the UI

```sh
pnpm --dir agents/autowebcompat-etp/local_runner/web install --frozen-lockfile
pnpm --dir agents/autowebcompat-etp/local_runner/web build
```

Run the build again whenever you pull changes to the UI.

### 5. Start the runner

Start the Docker engine first with `colima start` (the default 2 GB of memory
is tight for the image build, so `colima start --memory 8` is safer). Then:

```sh
uv run --locked agents/autowebcompat-etp/local_runner/server.py
```

If a run fails with "failed to connect to the docker API", the engine isn't
running. If the image build dies with `error reading from server: EOF`, the VM
was still starting or ran out of memory. Wait, or `colima restart`, and run
again.

Open <http://127.0.0.1:8000>. The first run builds the agent's Docker image,
which takes a few minutes once. After you pull changes to the agent, tick
**Rebuild image first** on the next run.

The server stays in the foreground until you stop it. To check that it is up
and sees your keys, run this in another terminal. Only the two `has_*` fields
matter, and both should be `true`:

```sh
curl -s http://127.0.0.1:8000/api/config
```

### 6. Run a bug

1. Enter a Bugzilla bug ID, e.g. a report from Web Compatibility → Privacy:
   Site Reports.
2. Under **Config**, pick the target configuration:

   - the ETP level: Auto (the default) takes the level the bug's summary names,
     else Strict; or pick Off, Standard or Strict;
   - optionally EasyList and/or EasyPrivacy;
   - optionally Private Browsing Mode;
   - which ETP exceptions apply.

   The line below shows the baseline it compares against.

3. Leave Model, Effort and Max turns empty for the defaults. Tick **Headless
   Firefox** unless you want to watch the browser.
4. Click **Start run**. The log streams live, and a run usually takes 2 to 10
   minutes.

When it finishes, the result shows:

- whether the site broke in the baseline and the target;
- what was blocked;
- screenshots;
- the proposed fix.

**Compare all runs of bug N** puts every run of that bug side by side, which
helps when you run one bug in several configurations.

### 7. Review and post (optional)

Under **Bugzilla actions**, edit the drafted comment and fields: whiteboard
tags, an optional close or needinfo. Then post them with your Bugzilla key.
Nothing is posted until you do.

### 8. Stop

Press Ctrl+C in the terminal running the server.

### Troubleshooting

- **The port is in use:** start the server on another port, e.g.
  `PORT=8010 uv run --locked agents/autowebcompat-etp/local_runner/server.py`,
  and open that port.
- **"No .env file at ..." or "... is not set" in the UI or the server log:**
  the `.env` file isn't in the repo root, or a key is empty. Restart the server
  after fixing it.

## Target and baseline configurations

Each run tests one **target configuration**:

- **ETP level:** Off, Standard or Strict. The default, Auto, takes the level
  the bug's summary names ("Standard ETP", "ETP Strict", "strict mode"), else
  Strict, and also tests in Private Browsing Mode when the summary names it
  ("PBM", "private browsing", "private window"). The result records the level
  it picked, with `etp_auto: true`.
- **Filter lists:** EasyList and/or EasyPrivacy, layered on top of the ETP level
  and blocking together with it
- **Private Browsing Mode:** test in a fresh private window

The agent compares the target with a **baseline** where the site should work:
ETP Standard for a Strict target, otherwise ETP Off without lists, in the same
kind of window. Off with no lists is a control run: the agent loads the page,
follows the steps and reports whether it works, with no fix.

When a target with lists breaks, the agent retests at the same ETP level without
the lists. If the lists alone cause it, no ETP exception can help. The agent then
reports `not_fixable_by_exception` instead of proposing one.

## Result

The agent submits an `EtpInvestigationResult` (`result.py`). The main fields:

- `broken_in_baseline`, `broken_in_target`, `broken_without_lists`
- `failure_reason`: null when a verified fix is proposed. Otherwise one of
  `not_etp`, `not_reproducible`, `fixed_by_list_update`, `broken_in_baseline`,
  `not_fixable_by_exception`, `exception_not_verified`, `anti_adblock`,
  `blocked*`, `login`, `down`, `other`.
- `proposed_exceptions` / `proposed_shim`
- `blocked_trackers` and screenshots for the baseline, target and fixed stages
- `filter_list_versions`: the EasyList/EasyPrivacy versions that were loaded

## Running the agent without the UI

Inputs come from environment variables: `BUG_ID` or `BUG_DATA`, plus `ETP`
(`auto`, the default, or `off`|`standard`|`strict`; with `BUG_DATA`, `auto`
means Strict), `EASYLIST`, `EASYPRIVACY`, `PRIVATE`, `MODE`
(`investigate`, or `retest` to rerun with the baseline ETP exceptions off),
`EXCEPTIONS_BASELINE` and `EXCEPTIONS_CONVENIENCE` (`true`/`false`; unset keeps
the ETP level's default), `PREFLIGHT`, `MODEL`, `EFFORT`, `MAX_TURNS` and
`HEADLESS`.

In Docker, from the repo root with the `.env` from step 3:

```sh
docker compose -f agents/autowebcompat-etp/compose.yml --env-file .env run --rm \
  -e BUG_ID=2088933 -e ETP=standard -e EASYLIST=true -e PRIVATE=true \
  autowebcompat-etp-agent
```

Results go to `~/hackbot/artifacts/<run id>/`.

## Tests

From the repo root:

```sh
uv run --frozen --package hackbot-agent-autowebcompat-etp --with pytest \
  pytest -q agents/autowebcompat-etp/tests
```

The local runner is a standalone script, so its tests bring their own
dependencies:

```sh
uv run --no-project --python 3.14 --with pytest --with fastapi --with httpx \
  --with python-dotenv --with pillow --with requests --with uvicorn \
  --with anthropic pytest -q agents/autowebcompat-etp/local_runner/tests
```
