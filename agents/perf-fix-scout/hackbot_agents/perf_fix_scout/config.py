# The Bugzilla tools the agent reads with, by name. The broker serves these and
# no others: `download_attachment` writes files in the container that holds the
# API key, and nothing here needs it.
BUGZILLA_TOOLS = (
    "search_bugs",
    "get_bugs",
    "get_bug_comments",
    "get_bug_attachments",
)

# The agent a capable bug is handed to.
FIX_AGENT = "bug-fix"
