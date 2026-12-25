# ClearML MCP Examples

Small [smolagents](https://github.com/huggingface/smolagents) agents that use the ClearML MCP server from this checkout, with Gemini as the model through its OpenAI-compatible API.

## Quick start

1. Configure ClearML (`~/clearml.conf`, or `CLEARML_CONFIG_FILE`, or the `CLEARML_API_*` environment variables).
2. Set `GEMINI_API_KEY` in your environment or in a `.env` file (see `.env.example`).
3. Run an example from the repository root:

```bash
uv run examples/consolidated_debugger.py
```

Each example declares its own dependencies inline ([PEP 723](https://peps.python.org/pep-0723/)), so `uv run` installs them into a separate environment and there is nothing to sync first. They are kept apart from the project because smolagents' `mcp` extra needs `mcp<2` while the server needs `mcp>=2`.

## The examples

| File | What it does | Task runner |
|------|--------------|-------------|
| `01_simple_example.py` | Lists your ClearML projects | `uv run task example-simple` |
| `02_openai_compatible_example.py` | A series of analysis queries, with an interactive mode | `uv run task example` |
| `03_find_real_experiments.py` | Finds experiment IDs that exist on your server | `uv run task find-experiments` |
| `04_quick_scalar_demo.py` | Analyses a fixed set of training curves written into the script | `uv run task quick-scalar` |
| `consolidated_debugger.py` | Finds an experiment and analyses its scalar convergence | `uv run task consolidated-debug` |

`uv run task demo` runs `consolidated_debugger.py` with pauses for screen recording (`DEMO_MODE=1`).

## How they connect to the server

```python
clearml_server_params = StdioServerParameters(
    command="uv",
    args=["run", "--project", str(REPO_ROOT), "clearml-mcp"],
    env={**os.environ, "CLEARML_MCP_MODE": "read"},
)
```

The examples run the server with `CLEARML_MCP_MODE=read`, so the agent can look at experiments but cannot change or delete anything. The model sends whatever the tools return to the Gemini API, so do not point the examples at a server whose data must stay private.
