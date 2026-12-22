[![PyPI version](https://badge.fury.io/py/mozci.svg)](https://badge.fury.io/py/mozci)
[![Docs](https://readthedocs.org/projects/mozci/badge/?version=latest)](https://mozci.readthedocs.io/en/latest/?badge=latest)

# mozci

A library for inspecting push and task results in Mozilla's CI.

## Installation

To install, run:

```bash
$ pip install mozci
```

## Usage

Basic usage is to instantiate a `Push` object then start accessing properties and call methods.
For example:

```python3
from mozci.push import Push

push = Push("79041cab0cc2", branch="autoland")
print("\n".join([t.label for t in push.tasks if t.failed]))
```

This will print all the failing tasks from a given push. See the
[documentation](https://mozci.readthedocs.io/en/latest/) for more usage details and API docs.

## Contributing

mozci lives in [mozilla/ai-dev](https://github.com/mozilla/ai-dev), under `libs/mozci`, and uses
[uv](https://docs.astral.sh/uv/). From the root of the repository, run:

```bash
$ uv sync --package mozci --extra cache --extra dev
$ cd libs/mozci
$ uv run --no-sync pytest
```

There are also some integration tests that hit live data sources. They are excluded from the
default test run. If needed, you can run them locally via:

```bash
$ uv run --no-sync pytest -o addopts="" tests/test_integration.py
```

To release a new version, change the `VERSION` file.
