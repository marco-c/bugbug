"""`mach bootstrap` of the Firefox checkout in artifact mode, as the bug-fix agent runs it.

The command is the one in agent-tools' `bootstrap_firefox`. That module needs the
`firefox` extra (grizzly and its dependencies), which the triage image does not have.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from .isolation import CLI_ENV_PREFIXES, hidden_env

BOOTSTRAP = [
    "./mach",
    "--no-interactive",
    "bootstrap",
    "--application-choice=browser_artifact_mode",
]
BOOTSTRAP_TIMEOUT = 600


def bootstrap_env(environ: dict[str, str]) -> dict[str, str]:
    """``environ`` with every secret blank, the Claude CLI's too."""
    return {
        **environ,
        **hidden_env(environ),
        **{k: "" for k in environ if k.startswith(CLI_ENV_PREFIXES)},
    }


def _run(cmd: list[str], repo: Path) -> subprocess.CompletedProcess:
    """Run ``cmd`` in a new session, and kill its whole group at the timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=repo,
        env=bootstrap_env(dict(os.environ)),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=BOOTSTRAP_TIMEOUT)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def bootstrap(repo: Path) -> bool:
    """Run `mach bootstrap` in ``repo``, and return whether it succeeded.

    A failure does not fail the run. A `mozconfig` that it writes is removed.
    """
    mozconfig = repo / "mozconfig"
    had_mozconfig = mozconfig.exists()
    try:
        done = _run(BOOTSTRAP, repo)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[gecko_triage] mach bootstrap: {e}", file=sys.stderr)
        return False
    finally:
        if not had_mozconfig:
            mozconfig.unlink(missing_ok=True)
    if done.returncode:
        tail = f"{done.stdout}\n{done.stderr}".strip()[-500:]
        print(
            f"[gecko_triage] mach bootstrap failed (exit {done.returncode}): {tail}",
            file=sys.stderr,
        )
        return False
    return True
