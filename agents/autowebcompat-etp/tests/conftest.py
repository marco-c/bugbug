import pytest
from hackbot_agents.autowebcompat_etp import preflight


@pytest.fixture(autouse=True)
def fresh_bug_fields():
    # bug_fields caches per bug ID; tests fake Bugzilla differently for the same ID.
    preflight.bug_fields.cache_clear()
    yield
    preflight.bug_fields.cache_clear()
