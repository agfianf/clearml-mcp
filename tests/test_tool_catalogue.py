"""Rules that every tool of the assembled server must follow, whoever adds it."""

from pathlib import Path

import pytest

from clearml_mcp.clearml_mcp import mcp
from clearml_mcp.server import DESTRUCTIVE, READ, WRITE


@pytest.fixture
async def tools():
    """All tools, whatever the mode."""
    return {t.name: t for t in await mcp.list_tools()}


async def test_every_tool_has_exactly_one_access_tag(tools):
    """A tool without a tag would stay visible in read mode."""
    untagged = {n for n, t in tools.items() if len(t.tags & {READ, WRITE, DESTRUCTIVE}) != 1}
    assert not untagged


async def test_only_apply_destructive_plan_destroys(tools):
    """The other tools of the destructive tier only preview."""
    destructive = {n: t for n, t in tools.items() if DESTRUCTIVE in t.tags}
    assert {n for n, t in destructive.items() if not t.annotations.read_only_hint} == {
        "apply_destructive_plan"
    }
    assert destructive["apply_destructive_plan"].annotations.destructive_hint is True
    assert all(n.startswith("plan_") for n in destructive.keys() - {"apply_destructive_plan"})


async def test_write_tools_do_not_claim_to_be_read_only(tools):
    """Clients may run read-only tools without asking."""
    assert not {n for n, t in tools.items() if WRITE in t.tags and t.annotations.read_only_hint}


async def test_original_tools_are_still_there(tools):
    """Setups written for 0.3.0 keep working."""
    assert {
        "get_task_info",
        "list_tasks",
        "get_task_parameters",
        "get_task_metrics",
        "get_task_artifacts",
        "get_model_info",
        "list_models",
        "get_model_artifacts",
        "find_project_by_pattern",
        "find_experiment_in_project",
        "list_projects",
        "get_project_stats",
        "compare_tasks",
        "search_tasks",
    } <= tools.keys()


async def test_every_parameter_of_the_new_tools_is_described(tools):
    """The agent only knows what the schema tells it."""
    old = {
        "get_task_info",
        "get_task_parameters",
        "get_task_metrics",
        "get_task_artifacts",
        "get_model_info",
        "list_models",
        "get_model_artifacts",
        "find_project_by_pattern",
        "find_experiment_in_project",
        "get_project_stats",
        "compare_tasks",
        "list_tasks",
    }
    missing = [
        f"{n}.{p}"
        for n, t in tools.items()
        if n not in old
        for p, s in t.parameters.get("properties", {}).items()
        if "description" not in s
    ]
    assert not missing


async def test_readme_lists_every_tool(tools):
    """The README is where people see what the assistant can do."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert not {n for n in tools if f"`{n}`" not in readme}
    by_tag = {tag: sum(tag in t.tags for t in tools.values()) for tag in (READ, WRITE, DESTRUCTIVE)}
    for mode, count in {
        "`read`": by_tag[READ],
        "`write` (default)": by_tag[READ] + by_tag[WRITE],
        "`full`": len(tools),
    }.items():
        assert f"| {mode} | {count} |" in readme
