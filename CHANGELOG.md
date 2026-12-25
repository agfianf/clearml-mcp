# Changelog

All notable changes to this project are listed here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0]

### Added

- 45 tools, so that an assistant can do the whole ClearML loop: create, clone, template, sweep, run, stop and publish experiments, run pipelines, read logs and curves, rank and diff experiments, work with datasets, artifacts and the model registry, organise in bulk, audit projects, and delete.
- Access modes through `CLEARML_MCP_MODE`: `read`, `write` (default) and `full`. Deleting needs `full`.
- Deleting in two steps: a `plan_*` tool previews, `apply_destructive_plan` carries out exactly that plan once.
- Protected tags through `CLEARML_MCP_PROTECTED_TAGS`.
- `limit` and `offset` for `list_tasks` and `search_tasks`, and `limit` for `list_models`.
- Integration tests against a local ClearML server and S3 storage.
- S3 and MinIO storage works without installing boto3 by hand. Extras `gs` and `azure` for the others.

### Changed

- **Breaking:** Python 3.11 or newer is required, because FastMCP 4 needs it.
- **Breaking:** the original tools now report failures as MCP errors instead of returning a dictionary with an `error` key. An unknown project name is such an error too, with similar names in the message.
- **Breaking:** the original lists and counts leave out archived experiments. `include_archived` shows them.
- `get_task_metrics` and `compare_tasks` return the exact last, lowest and highest values. Before, they were averages of neighbouring points in long runs. `iterations` is the number of reported points.
- A server that is down, in maintenance or has a bad certificate gives an error within seconds or, during an upload, about half a minute. The SDK repeats such requests without end.
- The server starts without contacting ClearML first, so a missing VPN shows up as an error of the tool and not as a server that does not start.
- All dependencies are updated, among them FastMCP 4, the MCP SDK 2 and the ClearML SDK 2.4.
- The examples declare their own dependencies, because smolagents still needs version 1 of the MCP SDK.

### Security

- Values that look like secrets are masked in parameters, configuration, logs and diffs.
- The examples no longer contain an API key.

## [0.1.0] - 2025-01-01

First release.
