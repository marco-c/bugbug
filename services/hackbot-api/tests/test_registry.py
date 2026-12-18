"""Tests for reading the deployment registry."""

import pytest
from app import registry

RUNNERS = [
    {"name": "android", "runtime": "cloud_batch"},
    {"name": "default", "runtime": "cloud_run_job"},
]


@pytest.fixture
def objects(monkeypatch):
    """The registry bucket's objects, by name."""
    store: dict = {}

    async def read_json(name):
        return store.get(name)

    monkeypatch.setattr(registry, "_read_json", read_json)
    return store


async def test_a_runner_is_found_in_the_records_shape(objects):
    objects["deployments/agents/bug-fix.json"] = {
        "images": {"agent": "a"},
        "shape": {"runner": RUNNERS},
    }
    # applied.json is ignored once the record has a shape.
    objects["applied.json"] = {"agents": {"bug-fix": {"runner": []}}}
    assert (await registry.deployed_runner("bug-fix", "android"))["runtime"] == (
        "cloud_batch"
    )
    assert await registry.deployed_runner("bug-fix", "gpu") is None
    assert await registry.deployed_runner("other", "default") is None


async def test_a_record_without_a_shape_falls_back_to_applied_json(objects):
    objects["deployments/agents/bug-fix.json"] = {"images": {"agent": "a"}}
    objects["applied.json"] = {"agents": {"bug-fix": {"runner": RUNNERS}}}
    assert (await registry.deployed_runner("bug-fix", "android"))["runtime"] == (
        "cloud_batch"
    )


async def test_a_record_without_a_shape_or_applied_json_has_no_runners(objects):
    objects["deployments/agents/bug-fix.json"] = {"images": {"agent": "a"}}
    assert await registry.deployed_runner("bug-fix", "android") is None


async def test_an_agent_without_a_record_is_not_deployed(objects):
    objects["applied.json"] = {"agents": {"bug-fix": {"runner": RUNNERS}}}
    assert await registry.deployed_runner("bug-fix", "android") is None
    assert await registry.deployed_images("bug-fix") is None


async def test_images_and_specs_are_read_by_name(objects):
    objects["deployments/agents/bug-fix.json"] = {
        "images": {"agent": "a"},
        "shape": {"runner": RUNNERS},
    }
    objects["batch/bug-fix--android.json"] = {"taskGroups": []}
    assert await registry.deployed_images("bug-fix") == {"agent": "a"}
    assert await registry.deployed_images("other") is None
    assert await registry.batch_job_spec("bug-fix", "android") == {"taskGroups": []}
    assert await registry.batch_job_spec("bug-fix", "gpu") is None
