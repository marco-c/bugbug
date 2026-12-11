"""Tests for reading the deployment registry."""

import pytest
from app import registry


@pytest.fixture
def objects(monkeypatch):
    """The registry bucket's objects, by name."""
    store: dict = {}

    async def read_json(name):
        return store.get(name)

    monkeypatch.setattr(registry, "_read_json", read_json)
    return store


async def test_a_runner_is_found_in_applied_json(objects):
    objects["applied.json"] = {
        "agents": {
            "bug-fix": {
                "runner": [
                    {"name": "default", "runtime": "cloud_run_job"},
                    {"name": "android", "runtime": "cloud_batch"},
                ],
                "runtime": "cloud_run_job",
            }
        }
    }
    assert (await registry.applied_runner("bug-fix", "android"))["runtime"] == (
        "cloud_batch"
    )
    assert await registry.applied_runner("bug-fix", "gpu") is None
    assert await registry.applied_runner("other", "default") is None


async def test_without_applied_json_no_runner_is_applied(objects):
    assert await registry.applied_runner("bug-fix", "android") is None


async def test_images_and_specs_are_read_by_name(objects):
    objects["applied.json"] = _applied(["h1"])
    objects["deployments/agents/bug-fix.json"] = {
        "images": {"agent": "a"},
        "config_hash": "h1",
    }
    objects["batch/bug-fix--android.json"] = {"taskGroups": []}
    assert await registry.deployed_images("bug-fix") == {"agent": "a"}
    assert await registry.deployed_images("other") is None
    assert await registry.batch_job_spec("bug-fix", "android") == {"taskGroups": []}
    assert await registry.batch_job_spec("bug-fix", "gpu") is None


def _applied(compatible, images=None):
    entry = {"runner": [], "applied": compatible[-1], "compatible": compatible}
    if images is not None:
        entry["images"] = images
    return {"agents": {"bug-fix": entry}}


@pytest.mark.parametrize(
    ("record_hash", "applied", "expected"),
    [
        # The deployment fits the applied shape: the same one, or an older
        # one still compatible (an expand, or a rollback onto it).
        ("h2", _applied(["h1", "h2"], {"agent": "pinned"}), {"agent": "deployed"}),
        ("h1", _applied(["h1", "h2"], {"agent": "pinned"}), {"agent": "deployed"}),
        # A contract left it behind: Terraform's pins for the new shape.
        ("h1", _applied(["h2"], {"agent": "pinned"}), {"agent": "pinned"}),
        # ... and without pins, nothing fits.
        ("h1", _applied(["h2"]), None),
    ],
)
async def test_batch_runs_take_images_that_fit_the_applied_shape(
    objects, record_hash, applied, expected
):
    objects["applied.json"] = applied
    objects["deployments/agents/bug-fix.json"] = {
        "images": {"agent": "deployed"},
        "config_hash": record_hash,
    }
    assert await registry.deployed_images("bug-fix") == expected


async def test_before_the_first_deploy_batch_runs_take_terraforms_pins(objects):
    objects["applied.json"] = _applied(["h1"], {"agent": "pinned"})
    assert await registry.deployed_images("bug-fix") == {"agent": "pinned"}
