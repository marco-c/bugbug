"""The `perf` plugin from mozilla/internal-aidev-plugins: the skills and the rankings.

The plugin carries both skills and the internal top-sites rankings
(`data/top_sites.json`) the calculator's --classify-domain reads. The repository
is internal; the image build fetches it at the commit hackbot.toml's [build]
table pins (the Dockerfile's `repo-fetch` stage) and keeps the plugin in
/opt/perf-plugin, so the job itself needs no GitHub credential.

Plugin skills are enabled by their plugin-qualified names.
"""

import os
from pathlib import Path

from claude_agent_sdk.types import SdkPluginConfig
from perf_triage_calculator.perf_triage import TOP_SITES_ENV

# Where the Dockerfile puts the plugin it bakes in.
BAKED_PERF_PLUGIN_DIR = Path("/opt/perf-plugin")

TRIAGE_SKILL = "perf:triage-perf-bug"
PROFILER_ANALYSIS_SKILL = "perf:profiler-analysis"


def _top_sites(plugin: Path) -> Path:
    return plugin / "data" / "top_sites.json"


def ensure_perf_plugin() -> Path:
    """Check the plugin is there, export its rankings, and return its directory.

    Sets $PERF_TRIAGE_TOP_SITES, unless already set, to the plugin's rankings,
    which the calculator reads. The run stops without them: triaging without
    the rankings changes ratings.
    """
    plugin = BAKED_PERF_PLUGIN_DIR
    skill = plugin / "skills" / "triage-perf-bug" / "SKILL.md"
    if not skill.is_file() or not _top_sites(plugin).is_file():
        raise RuntimeError(f"no perf plugin at {plugin}, where the image build puts it")
    os.environ.setdefault(TOP_SITES_ENV, str(_top_sites(plugin)))
    return plugin


def perf_plugin() -> list[SdkPluginConfig]:
    return [{"type": "local", "path": str(BAKED_PERF_PLUGIN_DIR)}]
