import tomllib

import pytest
from hackbot_deploy.schema import CloudRunJobRunner, DeployConfig
from pydantic import ValidationError

JOB = {"name": "default", "runtime": "cloud_run_job", "cpu": "6", "memory": "24Gi"}
BIG = {"name": "big", "runtime": "cloud_run_job", "cpu": "8", "memory": "32Gi"}


def deploy(*runners: dict, **fields: object) -> DeployConfig:
    return DeployConfig.model_validate({**fields, "runner": list(runners or [JOB])})


def test_defaults() -> None:
    config = deploy({**JOB, "broker": {}})
    runner = config.runner[0]
    assert isinstance(runner, CloudRunJobRunner)
    assert runner.timeout_seconds == 7200
    assert (runner.broker.cpu, runner.broker.memory) == ("1", "512Mi")


def test_a_numeric_cpu_is_accepted_as_a_string() -> None:
    assert deploy({**JOB, "cpu": 6}).runner[0].cpu == "6"


def test_the_toml_form_parses() -> None:
    data = tomllib.loads(
        """
[deploy.secret_env]
SOME_KEY = "some-secret"

[[deploy.runner]]
name = "default"
runtime = "cloud_run_job"
cpu = "6"
memory = "24Gi"
[deploy.runner.broker]

[[deploy.runner]]
name = "big"
runtime = "cloud_run_job"
cpu = "8"
memory = "32Gi"
[deploy.runner.broker]
secret_env = { OTHER_KEY = "other-secret" }
"""
    )
    config = DeployConfig.model_validate(data["deploy"])
    default, big = config.runner
    # Each [deploy.runner.broker] belongs to the [[deploy.runner]] above it.
    assert default.broker is not None and default.broker.secret_env == {}
    assert big.broker is not None
    assert big.broker.secret_env == {"OTHER_KEY": "other-secret"}
    assert config.secret_env == {"SOME_KEY": "some-secret"}
    assert config.has_broker


def test_has_broker_is_false_without_any() -> None:
    assert not deploy(JOB, BIG).has_broker


@pytest.mark.parametrize(
    "fields",
    [
        {"memory_gb": "2Gi"},  # a typo must fail, not fall back to a default
        {"runtime": "kubernetes"},
        {"memory": "24GB"},
        {"cpu": "six"},
        {"timeout_seconds": 0},
        # Constants belong in the image; only secrets need infrastructure.
        {"env": {"SOME_SETTING": "value"}},
        {"broker": {"env": {"SOME_SETTING": "value"}}},
        {"broker": {"memory": "lots"}},
        {"broker": {"secret_env": {"KEY": "Not_A_Secret_Name"}}},
        {"workspace": {}},
        # The agent's secrets are agent-wide, not per runner.
        {"secret_env": {"KEY": "some-secret"}},
        {"name": "Default"},
        {"name": "ends-with-"},
    ],
)
def test_invalid_cloud_run_runners_are_rejected(fields: dict) -> None:
    with pytest.raises(ValidationError):
        deploy({**JOB, **fields})


@pytest.mark.parametrize(
    "runners",
    [
        [],
        [{**JOB, "name": "desktop"}],  # no "default"
        [JOB, {**BIG, "name": "default"}],  # two "default"s
    ],
)
def test_runner_lists_need_one_default_and_unique_names(runners: list) -> None:
    with pytest.raises(ValidationError):
        DeployConfig.model_validate({"runner": runners})


@pytest.mark.parametrize(
    "fields",
    [
        {"secret_env": {"lower-case": "some-secret"}},
        {"secret_env": {"KEY": "Not_A_Secret_Name"}},
        # The old single-runner form is gone: runtime and sizing live on a runner.
        {"runtime": "cloud_run_job"},
        {"broker": {}},
    ],
)
def test_invalid_agent_wide_keys_are_rejected(fields: dict) -> None:
    with pytest.raises(ValidationError):
        deploy(JOB, **fields)


def test_manifest_entry_order_and_omissions() -> None:
    config = deploy(
        {
            **JOB,
            "broker": {"secret_env": {"Z": "z-secret", "A": "a-secret"}},
            "workspace": {"size": "40Gi"},
        },
        BIG,
        secret_env={"Z": "z-secret", "A": "a-secret"},
    )
    entry = config.manifest_entry()
    assert list(entry) == ["secret_env", "runner"]
    assert list(entry["secret_env"]) == ["A", "Z"]
    big, default = entry["runner"]  # sorted by name, not TOML order
    assert list(default) == [
        "name",
        "runtime",
        "cpu",
        "memory",
        "timeout_seconds",
        "workspace",
        "broker",
    ]
    assert list(default["broker"]) == ["cpu", "memory", "secret_env"]
    assert list(default["broker"]["secret_env"]) == ["A", "Z"]
    assert list(big) == ["name", "runtime", "cpu", "memory", "timeout_seconds"]


def test_off_values_are_omitted() -> None:
    plain = deploy(JOB).manifest_entry()
    spelled_out = deploy(JOB, secret_env={}).manifest_entry()
    assert plain == spelled_out
    assert "secret_env" not in plain
