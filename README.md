# ai-dev

A monorepo for Mozilla's AI and machine learning tools for software engineering: bug and
quality management, code review, test selection, defect prediction, and autonomous agents
that work against Mozilla's engineering systems.

## Projects

- **[bugbug](docs/bugbug/README.md)**: machine learning models and tools for bug triage,
  test selection and risk analysis.
- **[Hackbot](docs/hackbot/README.md)**: a platform for running autonomous agents against
  Mozilla's engineering systems.

See [docs](docs/README.md) for the full documentation index.

## Repository layout

| Directory             | Contents                                                                                         |
| --------------------- | ------------------------------------------------------------------------------------------------ |
| [bugbug](bugbug/)     | The bugbug Python package. Its scripts and tests are in [scripts](scripts/) and [tests](tests/). |
| [agents](agents/)     | Hackbot agents, each self-contained with its own logic and deployment.                           |
| [services](services/) | Deployable services, such as the Hackbot API and UI, MCP servers and more.                       |
| [libs](libs/)         | Shared libraries, such as the Bugzilla, Phabricator, Lando and TestRail clients.                 |
| [tools](tools/)       | Developer and operations tooling, such as the Hackbot deploy tool.                               |
| [docs](docs/)         | Documentation.                                                                                   |

## Contact

Chat with us in the [#ai4dev:mozilla.org](https://matrix.to/#/#ai4dev:mozilla.org) Matrix room.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).

## License

This project is licensed under the [Mozilla Public License 2.0](LICENSE).
