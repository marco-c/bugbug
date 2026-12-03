FROM python:3.14 AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=VERSION,target=VERSION \
    uv sync --frozen --no-dev --no-install-workspace --package hackbot-agent-perf-triage

# The agent's own source enters the image through this bind mount rather than a
# COPY. A plain local rebuild has shipped previously-built code from this step:
# it cost three real agent runs against a stale image before it was spotted in
# perf-repro. Docker documents bind-mounted files as part of a step's cache key,
# so the cause is likely elsewhere (e.g. uv's cache reusing a wheel it built for
# the same version), and was never pinned down. Harmless in CI, where every
# build starts cold.
#
# SOURCE_REF makes it moot without --no-cache (which would also discard the apt
# layers): compose.yml passes the current git HEAD, so any commit reruns this
# step and nothing else.
ARG SOURCE_REF=unknown
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,target=/app,rw \
    echo "source ref: ${SOURCE_REF}" \
    && uv sync --locked --no-dev --no-editable --package hackbot-agent-perf-triage

FROM python:3.14 AS base

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PATH="/opt/venv/bin:$PATH"

# The internal repositories hackbot.toml's [build] table names, each at the
# commit it pins, fetched whole into /repos/<repo> by the shared
# tools/hackbot-deploy/scripts/fetch_repos.py. They are private, so the fetch
# takes a BuildKit secret, `github_token`, mounted for this one step and never
# in a layer: a developer's own GITHUB_TOKEN locally
# (compose.yml), a read token from the build's GitHub connection in Cloud Build
# (agents/cloudbuild.yaml). Bind-mounted files are part of the step's cache key
# (Docker's build cache docs), so a change to the table refetches.
#
# Its own stage, so the broker target never needs the secret, and the agent
# stage copies only what it uses.
FROM base AS repo-fetch

RUN --mount=type=secret,id=github_token,required=true \
    --mount=type=bind,source=agents/perf-triage/hackbot.toml,target=/build/hackbot.toml \
    --mount=type=bind,source=tools/hackbot-deploy/scripts/fetch_repos.py,target=/build/fetch_repos.py \
    python /build/fetch_repos.py /build/hackbot.toml /run/secrets/github_token /repos

FROM base AS agent

# profiler-cli for the triage skill's profile step: the profiler-analysis skill
# self-checks for it on PATH and hard-stops without it. No browser libraries --
# this agent never launches Firefox. jq: agent-mode Step 5 checks its JSON with it
# before emitting the result.
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs npm ca-certificates jq \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g @firefox-devtools/profiler-cli \
    && npm cache clean --force

# searchfox-cli, the second tool the skill reaches for. Unlike profiler-cli it
# does NOT hard-stop the skill when absent — it is one of three named routes for
# validating an inference (marker payloads and sample counts are the others), so
# the skill degrades rather than refusing. It is still worth having: --calls-from
# /--calls-to/--can-gc/--field-layout are exactly what root-cause work uses, and
# hackbot_runtime/searchfox.py exposes none of them.
#
# The plan assumed `cargo install`, which would mean a full Rust toolchain
# (rustc+cargo+libllvm is ~1.2GB unpacked) plus a from-source build on every
# cold image. Upstream publishes prebuilt static-ish Linux binaries per release,
# so this is a ~5MB tarball instead. Pinned to a version, not "latest", for the
# same reason the skill itself is pinned: upgrades arrive in a reviewable diff.
ARG SEARCHFOX_CLI_VERSION=0.20.4
RUN set -eux; \
    arch="$(dpkg --print-architecture)"; \
    case "$arch" in \
      amd64) target=x86_64-unknown-linux-gnu ;; \
      arm64) target=aarch64-unknown-linux-gnu ;; \
      *) echo "no searchfox-cli build for $arch" >&2; exit 1 ;; \
    esac; \
    url="https://github.com/padenot/searchfox-cli/releases/download/v${SEARCHFOX_CLI_VERSION}/searchfox-cli-${SEARCHFOX_CLI_VERSION}-${target}.tar.gz"; \
    curl -fsSL "$url" -o /tmp/searchfox-cli.tar.gz; \
    tar -xzf /tmp/searchfox-cli.tar.gz -C /tmp; \
    install -m 0755 "$(find /tmp -type f -name searchfox-cli | head -1)" /usr/local/bin/searchfox-cli; \
    rm -rf /tmp/searchfox-cli.tar.gz /tmp/searchfox-cli-*; \
    searchfox-cli --version

# The `perf` plugin: the skills and the internal top-sites rankings the
# calculator's --classify-domain reads, where hackbot_agents/perf_triage/plugin.py
# looks for them by default.
COPY --from=repo-fetch /repos/internal-aidev-plugins/plugins/perf /opt/perf-plugin

# hackbot.toml lives at the agent root; the runtime discovers it in the cwd.
COPY agents/perf-triage/hackbot.toml /app/hackbot.toml

RUN useradd --create-home --shell /bin/bash agent \
    && mkdir -p /workspace \
    && chown agent:agent /workspace

USER agent

COPY --from=builder /opt/venv /opt/venv

CMD ["python", "-m", "hackbot_agents.perf_triage"]

FROM base AS broker

RUN useradd --create-home --shell /bin/bash broker

USER broker

EXPOSE 8765

COPY --from=builder /opt/venv /opt/venv

CMD ["python", "-m", "hackbot_agents.perf_triage.broker"]
