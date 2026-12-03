r"""Fetch the internal repositories an agent's hackbot.toml [build] table names.

Shared by agent images that bake in private repositories. A Dockerfile runs it
in a build stage, with the token as a BuildKit secret, never in the agent:

    RUN --mount=type=secret,id=github_token,required=true \
        --mount=type=bind,source=agents/<agent>/hackbot.toml,target=/build/hackbot.toml \
        --mount=type=bind,source=tools/hackbot-deploy/scripts/fetch_repos.py,target=/build/fetch_repos.py \
        python /build/fetch_repos.py /build/hackbot.toml /run/secrets/github_token /repos

Each repository is fetched, whole, at its pinned commit into <dest>/<name>, and
the agent stage copies the part it needs. The token goes in a header on the
command line rather than in .git/config, so the copy keeps no trace of it.
Standard library only: it runs in the bare base image. The CI side reads the
same table (tools/hackbot-deploy, build_tokens.py).
"""

import base64
import subprocess
import sys
import tomllib
from pathlib import Path


def dependencies(hackbot_toml: Path) -> list[dict[str, str]]:
    with hackbot_toml.open("rb") as fh:
        return tomllib.load(fh).get("build", {}).get("github", [])


def fetch(repository: str, rev: str, dest: Path, token: str) -> None:
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(dest),
            "-c",
            f"http.extraHeader=Authorization: Basic {auth}",
            "fetch",
            "-q",
            "--depth",
            "1",
            f"https://github.com/{repository}",
            rev,
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"], check=True)


def main(argv: list[str]) -> int:
    hackbot_toml, token_file, dest = (Path(a) for a in argv)
    token = token_file.read_text().strip()
    deps = dependencies(hackbot_toml)
    if deps and not token:
        # Otherwise git fails with "could not read Username", which never says
        # why. Locally the secret is $GITHUB_TOKEN, set but empty.
        print(
            "the github_token secret is empty: set GITHUB_TOKEN to a token that "
            "can read " + ", ".join(d["repository"] for d in deps),
            file=sys.stderr,
        )
        return 1
    for dep in deps:
        name = dep["repository"].split("/", 1)[1]
        try:
            fetch(dep["repository"], dep["rev"], dest / name, token)
        except subprocess.CalledProcessError as exc:
            # The command line holds the token: report only what failed.
            print(
                f"fetching {dep['repository']} at {dep['rev']} failed (exit {exc.returncode})",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
