# ClearML MCP Server

![ClearML MCP](https://raw.githubusercontent.com/prassanna-ravishankar/clearml-mcp/main/docs/clearml.png)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An MCP server that lets an AI assistant work with [ClearML](https://clear.ml) from start to finish: prepare data, create and run experiments, follow training, compare results, keep a model registry, and tidy up what is no longer needed.

It started as [prassanna-ravishankar/clearml-mcp](https://github.com/prassanna-ravishankar/clearml-mcp), which reads experiments. This fork adds everything that changes something, with safeguards around deleting. The `clearml-mcp` package on PyPI is the original, so install this one from GitHub.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and ClearML credentials in `~/clearml.conf` (run `clearml-init`, or create them in the ClearML web app under Settings → Workspace). Another file works too: set `CLEARML_CONFIG_FILE`.

Claude Code:

```bash
claude mcp add clearml -- uvx --from git+https://github.com/agfianf/clearml-mcp clearml-mcp
```

Claude Desktop, Cursor and most other clients:

```json
{
  "mcpServers": {
    "clearml": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/agfianf/clearml-mcp",
        "clearml-mcp"
      ],
      "env": {
        "CLEARML_MCP_MODE": "write"
      }
    }
  }
}
```

To try a branch, add `@branch-name` to the GitHub address. From a checkout of this repository, use `uv` with `["run", "--project", "/path/to/clearml-mcp", "clearml-mcp"]`.

## What it may change

`CLEARML_MCP_MODE` decides which tools the assistant can see. A hidden tool cannot be called either.

| Mode | Tools | What it allows |
|------|-------|----------------|
| `read` | 32 | Looking only |
| `write` (default) | 52 | Also creating, editing, running, tagging, moving, archiving and publishing |
| `full` | 59 | Also deleting, resetting and merging projects |

Publishing is in `write` although ClearML cannot undo it. Running experiments uses real compute.

The mode limits the assistant, not the credentials. For a hard limit, give the server credentials of a ClearML user who may do less.

### How deleting works

1. A `plan_*` tool lists what would go, what is skipped and why. It changes nothing.
2. The assistant shows you the plan. The plan holds the exact ids, so a new experiment that happens to match the filter is not swept along.
3. `apply_destructive_plan` needs the plan id and its confirmation text, works once, and expires after 30 minutes. It checks every safeguard again before it deletes.

Finished experiments that are not archived, anything published and anything with a protected tag are skipped, unless you name the exact ids and ask to lift that safeguard. Running and queued experiments, dataset versions and pipeline runs are always skipped. Protected tags are `production`, `prod`, `protected`, `keep`, `deployed` and `template`; change them with `CLEARML_MCP_PROTECTED_TAGS` (comma separated).

The `files` option decides what happens to stored files: `server` lets the ClearML server delete them, `client` deletes them with the storage credentials in your `clearml.conf`, and `keep` leaves them. Whichever you choose, a file stays when a model that remains uses it, when it was only linked and not written by the experiment, or when it is on somebody's own disk (`file://`). Where the server cannot make that distinction, the experiment is skipped and the plan says so. One case it cannot see: when another experiment only links to a file of an experiment you delete, that link breaks, because ClearML has no search for artifact addresses. When more than 50 files stay behind, the answer shows 50 and the complete list is saved in `~/.clearml-mcp/`. Debug images follow their own rule: with `server` they all go, also ones that were only reported by address, and with `client` they all stay.

### Settings

| Variable | Default | Meaning |
|----------|---------|---------|
| `CLEARML_MCP_MODE` | `write` | `read`, `write` or `full` |
| `CLEARML_MCP_PROTECTED_TAGS` | `production,prod,protected,keep,deployed,template` | Tags that block deleting and resetting |
| `CLEARML_CONFIG_FILE` | `~/clearml.conf` | Which ClearML server and user to use |

## What to ask

- "Clone the best run of the detection project, try learning rates 0.001 and 0.0003, and queue both on the GPU queue."
- "Save this experiment as a template called detector-baseline."
- "Why did last night's run fail?"
- "What is different between these two runs, and which change explains the better mAP?"
- "Upload this folder as a new version of the defects dataset."
- "Tidy up the scratch project: show me what is stale, archive it, and tag what is worth keeping."
- "Delete experiments archived more than 90 days ago, but show me the list first."

## Tools

An experiment is what ClearML calls a task. A template is a draft experiment with the tag `template`, because ClearML has no template object of its own.

### Find and understand (`read`)

| Tool | Use |
|------|-----|
| `get_server_info` | Which server and user this is, and what the mode allows |
| `list_projects`, `find_project_by_pattern`, `get_project_stats` | Projects |
| `list_tasks`, `search_tasks`, `find_experiment_in_project`, `get_task_info` | Experiments |
| `get_task_setup` | Code, container, requirements and configuration of an experiment |
| `get_task_parameters`, `get_task_artifacts` | Hyperparameters and artifacts |
| `get_task_metrics`, `get_scalar_series`, `list_plots_and_images` | Metrics, curves, plots and debug images |
| `get_task_log` | Console log, or only its errors |
| `rank_experiments`, `compare_tasks`, `diff_experiments` | Best runs by a metric, metrics side by side, and what was set differently |
| `list_queues`, `list_workers` | What waits, and which agents are there to run it |
| `list_templates`, `list_pipelines` | Starting points |
| `list_datasets`, `get_dataset`, `download_dataset`, `download_artifact` | Data |
| `list_models`, `get_model`, `get_model_info`, `get_model_artifacts` | Models |
| `audit_project`, `audit_workspace` | What could be tidied up |

### Create, run and organise (`write`)

| Tool | Use |
|------|-----|
| `create_experiment` | New experiment from a git repository or an inline script |
| `clone_experiment`, `update_experiment` | Copy one with changes, or edit a draft |
| `create_template`, `create_from_template` | Save a starting point and use it |
| `create_sweep` | One copy per combination of parameter values |
| `run_experiments`, `stop_experiments`, `run_pipeline` | Queue and stop |
| `publish_experiments`, `publish_models` | Lock as final, which cannot be undone |
| `organize_experiments`, `organize_models` | Archive, unarchive, tag or move many at once |
| `apply_plan` | Carry out a previewed change that can be undone |
| `create_project`, `update_project` | Projects |
| `create_dataset`, `upload_artifact` | Data |
| `register_model`, `update_model` | Model registry |

### Remove (`full`)

| Tool | Use |
|------|-----|
| `plan_delete_experiments`, `plan_reset_experiments` | Preview deleting experiments, or wiping their results |
| `plan_delete_artifacts`, `plan_delete_models` | Preview deleting artifacts or models |
| `plan_delete_project`, `plan_merge_projects` | Preview deleting an empty project, or merging one into another |
| `apply_destructive_plan` | Carry out one of these plans |

## Security

- Logs, names, comments and parameters come from your ClearML server and go to the model behind your assistant. Values that look like passwords, tokens or keys are masked, but masking by pattern can miss one.
- Text on the ClearML server may try to instruct the assistant. The server tells it to treat such text as data, and the modes limit what a mistake can do.
- `upload_artifact` and `create_dataset` can read any file your user can read, so keep the approval prompt of your client on for them.

## Compatibility

Tested with ClearML server 2.4.0 and 2.6.0: the API, datasets, models, and files on the ClearML file server and in MinIO (S3), deletion included. Not tested: a ClearML agent running the queued experiments, deletion of S3 files by the ClearML server itself, and Google Cloud and Azure storage. For those two, install the extra `gs` or `azure`.

## Troubleshooting

| Problem | Answer |
|---------|--------|
| A tool is missing | The mode hides it. Ask for `get_server_info` |
| Cannot connect | Check `api_server` and the credentials in `clearml.conf`, and your VPN if the server needs one |
| An experiment stays queued | `list_queues` shows whether an agent serves that queue |
| Files are still there after deleting | The server needs storage credentials of its own. Use `files="client"` to delete with yours |

## Development

```bash
git clone https://github.com/agfianf/clearml-mcp.git
cd clearml-mcp
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run ty check
```

The integration tests need Docker and only ever talk to a server on localhost. [CONTRIBUTING.md](CONTRIBUTING.md) shows how to start it. The [examples](examples/README.md) connect the server to a small agent.

## License

MIT, see [LICENSE](LICENSE). Created by [Prass, The Nomadic Coder](https://github.com/prassanna-ravishankar).
