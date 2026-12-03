"""The `perf` plugin from mozilla/internal-aidev-plugins: the skills and the rankings.

The plugin carries both skills and the internal top-sites rankings
(`data/top_sites.json`) the calculator's --classify-domain reads. The repository
is internal; the image build fetches it at the commit hackbot.toml's [build]
table pins (the Dockerfile's `repo-fetch` stage) and keeps the plugin in
/opt/perf-plugin, so the job itself needs no GitHub credential.

Which plugin a run uses:

- /plugins-local/perf, when $PERF_PLUGIN_LOCAL_DIR is set: compose.yml mounts
  that host checkout's plugins/perf there, e.g. to try an unmerged skill
  change. An explicit choice, so it must be the plugin.
- /opt/perf-plugin otherwise: the one baked into the image. Compose then mounts
  an empty placeholder at /plugins-local/perf, which is never read.

The choice is made once per run (selected()).

Plugin skills are enabled by their plugin-qualified names.
"""

import functools
import os
from pathlib import Path

from claude_agent_sdk.types import SdkPluginConfig
from perf_triage_calculator.perf_triage import TOP_SITES_ENV

# The host path of a local checkout's plugins/perf. Only compose reads the
# value; in here, being set opts in to MOUNTED_PERF_PLUGIN_DIR.
PERF_PLUGIN_LOCAL_DIR_ENV = "PERF_PLUGIN_LOCAL_DIR"

# In the container: where compose.yml mounts that checkout, and where the
# Dockerfile puts the plugin it bakes in.
MOUNTED_PERF_PLUGIN_DIR = Path("/plugins-local/perf")
BAKED_PERF_PLUGIN_DIR = Path("/opt/perf-plugin")

TRIAGE_SKILL = "perf:triage-perf-bug"
PROFILER_ANALYSIS_SKILL = "perf:profiler-analysis"


def _skill(plugin: Path) -> Path:
    return plugin / "skills" / "triage-perf-bug" / "SKILL.md"


def _top_sites(plugin: Path) -> Path:
    return plugin / "data" / "top_sites.json"


def _is_plugin(plugin: Path) -> bool:
    return _skill(plugin).is_file() and _top_sites(plugin).is_file()


def _select() -> Path:
    if os.environ.get(PERF_PLUGIN_LOCAL_DIR_ENV):
        plugin = MOUNTED_PERF_PLUGIN_DIR
        if not _is_plugin(plugin):
            raise RuntimeError(
                f"{PERF_PLUGIN_LOCAL_DIR_ENV}={os.environ[PERF_PLUGIN_LOCAL_DIR_ENV]} "
                f"is not the perf plugin (no {_skill(plugin)} or "
                f"{_top_sites(plugin)} in the mount); point it at a checkout's "
                f"plugins/perf"
            )
        return plugin
    if not _is_plugin(BAKED_PERF_PLUGIN_DIR):
        raise RuntimeError(
            f"no perf plugin at {BAKED_PERF_PLUGIN_DIR}, where the image build puts it"
        )
    return BAKED_PERF_PLUGIN_DIR


@functools.cache
def selected() -> Path:
    """The plugin this run uses; it stops the run if there is none."""
    return _select()


def ensure_perf_plugin() -> Path:
    """Pick the plugin, export its rankings, and return its directory.

    Sets $PERF_TRIAGE_TOP_SITES, unless already set, to the plugin's rankings,
    which the calculator reads. The run stops without them: triaging without
    the rankings changes ratings.
    """
    plugin = selected()
    os.environ.setdefault(TOP_SITES_ENV, str(_top_sites(plugin)))
    return plugin


def perf_plugin() -> list[SdkPluginConfig]:
    return [{"type": "local", "path": str(selected())}]
