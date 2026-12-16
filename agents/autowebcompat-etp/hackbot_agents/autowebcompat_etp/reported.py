"""The target configuration a bug's summary names, for `ETP=auto`.

The local runner has a copy of these patterns (it is a standalone script) for
the start form's "Reported: ..." suggestion; keep the two in step.
"""

import re

# Phrases in a bug summary that name the reported configuration, e.g.
# "Broken design with Standard ETP in PBM".
REPORTED_ETP_RE = re.compile(
    r"\b(?:(standard|strict)\s+(?:etp|mode)|etp\s+(standard|strict))\b",
    re.IGNORECASE,
)
REPORTED_PRIVATE_RE = re.compile(
    r"\b(?:pbm|private\s+browsing|private\s+window)\b", re.IGNORECASE
)


def reported_etp(summary: str) -> str | None:
    """The ETP level the summary names ("standard" or "strict"), or None."""
    if match := REPORTED_ETP_RE.search(summary):
        return (match.group(1) or match.group(2)).lower()
    return None


def reports_private(summary: str) -> bool:
    """Whether the summary says the site breaks in Private Browsing Mode."""
    return REPORTED_PRIVATE_RE.search(summary) is not None
