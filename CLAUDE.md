# ClearML MCP Server

An MCP server (FastMCP 4, stdio) that lets an AI assistant read, run, organise and clean up ClearML. A fork of prassanna-ravishankar/clearml-mcp. [README.md](README.md) has the tools, modes and settings for users.

## Layout

| File in `src/clearml_mcp/` | Holds |
|------|-------|
| `server.py` | The `mcp` object, the instructions the assistant reads, access modes, tool annotations |
| `api.py` | Every call to the ClearML API: session, paging, batches, resolving names to ids |
| `selection.py` | Choosing experiments by filter, and the rules on what may be removed |
| `plans.py` | Store of previewed changes |
| `experiments.py`, `insight.py`, `data.py` | Create and run; logs, curves and comparisons; datasets, artifacts and models |
| `organize.py`, `cleanup.py` | Reversible changes in bulk; deleting |
| `clearml_mcp.py` | The 14 tools of version 0.3.0, imports of the other modules, `main()` |

## Rules for a tool

- Tag it with exactly one of `READ`, `WRITE` or `DESTRUCTIVE` and give it the matching annotation. The modes work through these tags; `tests/test_tool_catalogue.py` checks them.
- A tool that deletes only previews. It stores a plan with exact ids, and `apply_destructive_plan` checks the safeguards again before it deletes.
- Report failures with `ToolError` and say what to do next. Never return a partial result as if it were complete.
- Mask secrets with `insight.redact` or `redact_value` in anything that shows parameters, configuration, logs or diffs.
- Keep output small: a limit, a count, and a word when something was cut.
- List a new tool in the README. A test checks that too.

## Facts about the ClearML server that are easy to get wrong

- The typed API of the SDK stops at version 2.23, so `api.call` sends raw requests.
- The SDK repeats failed requests without end: on 503, on a bad certificate, on a lost connection. `api.BoundedSession` stops that. Wrap SDK code, such as `Dataset`, in `with api.sdk():`, otherwise `Unreachable` escapes, which is not an `Exception`.
- `models.delete_many` deletes the files too unless `delete_external_artifacts` is false.
- `force` lifts every check of a delete at once, so we repeat each check ourselves before sending it.
- `projects.merge` stops half way when both sides have a subproject of the same name, and renames only two levels.
- An artifact can be a mere link. Only a file below `<name>.<experiment id>/` was written by that experiment.
- NaN is stored as 0, and `get_reported_scalars` gives averages. `last_metrics` has the exact values.
- `*_many` endpoints answer 200 even when some items failed. Read `failed`.
- An archived published task is deleted without `force`. Our own rules are the only safeguard.
- Unknown project and queue names are created silently, so a typo makes a new project. Resolve names first.
- Datasets and pipelines are tasks in hidden projects (`X/.datasets/...`). A project with no tasks is not necessarily empty.
- `tasks.delete_artifacts` refuses completed tasks, so we edit the artifact list with `force`.
- `projects.merge` leaves archived tasks behind, so we move those first.
- With `delete_external_artifacts` the server deletes the files of kept models as well.
- `models.create` publishes unless `ready` is false, and `models.publish_many` reads `publish_task`, not the documented `publish_tasks`.

## Checks

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run ty check
docker compose -f tests/integration/docker-compose.yml up -d
uv run pytest -m integration tests
```

The integration tests create and delete data. They refuse any server that is not on localhost; keep it that way.
