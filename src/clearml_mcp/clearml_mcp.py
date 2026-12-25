"""Entry point of the server and the tools of version 0.3.0."""

import re
from datetime import UTC, datetime
from typing import Annotated, Any

from clearml.utilities.proxy_object import naive_nested_from_flat_dictionary
from pydantic import Field

# Importing a module registers its tools on the shared server.
from clearml_mcp import api, cleanup, data, experiments, insight, organize  # noqa: F401
from clearml_mcp.server import READ, READ_ONLY, apply_mode, get_mode, mcp

MAX_PROJECTS = 10_000
MAX_COUNTED = 50_000
TASK_FIELDS = ["id", "name", "status", "type", "comment", "created", "project.name", "tags"]

Limit = Annotated[int, Field(description="Most rows to return", ge=1, le=500)]
Offset = Annotated[int, Field(description="Rows to skip, to read the next page", ge=0)]
ProjectName = Annotated[str | None, Field(description="Exact project name or id")]
Archived = Annotated[bool, Field(description="Also show archived experiments")]


def _contains(text: str) -> str:
    """Regular expression for the literal text, ignoring case, because the server matches names as patterns."""
    return f"(?i){re.escape(text)}"


def _query(
    project: str | None,
    *,
    include_archived: bool,
    status: str | None = None,
    tags: list[str] | None = None,
    **conditions: Any,  # noqa: ANN401
) -> dict[str, Any]:
    query: dict[str, Any] = {
        "only_fields": TASK_FIELDS,
        "order_by": ["-created", "id"],
        **conditions,
    }
    if project:
        query |= {"project": [api.resolve_project(project)["id"]], "search_hidden": True}
    if status:
        query["status"] = [status]
    if tags:
        query["tags"] = tags
    if not include_archived:
        query["system_tags"] = ["-archived"]
    return query


def _window(query: dict[str, Any], limit: int, offset: int) -> list[dict[str, Any]]:
    """Fetch the rows from offset on. The server only knows whole pages, so an offset inside a page needs the page after it as well."""

    def page(number: int) -> list[dict[str, Any]]:
        return (
            api.call("tasks.get_all_ex", page=number, page_size=limit, **query).get("tasks") or []
        )

    number, skip = divmod(offset, limit)
    tasks = page(number)
    if skip and len(tasks) == limit:
        tasks += page(number + 1)
    return tasks[skip : skip + limit]


def _rows(tasks: list[dict[str, Any]], *fields: str) -> list[dict[str, Any]]:
    rows = [
        {
            "id": t["id"],
            "name": t.get("name"),
            "status": t.get("status"),
            "project": (t.get("project") or {}).get("name"),
            "created": t.get("created"),
            "tags": t.get("tags") or [],
            "comment": insight.redact(t.get("comment") or ""),
        }
        for t in tasks
    ]
    return [{field: row[field] for field in fields} for row in rows]


def _metrics(task: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Exact values that the server keeps for every scalar, as {metric: {variant: values}}."""
    found: dict[str, dict[str, dict[str, Any]]] = {}
    for (metric, variant), event in sorted(insight._known_metrics(task).items()):  # noqa: SLF001
        found.setdefault(metric, {})[variant] = {
            "last_value": event.get("value"),
            "min_value": event.get("min_value"),
            "max_value": event.get("max_value"),
            "iterations": event.get("count"),
        }
    return found


def _task_models(task_id: str) -> dict[str, list[dict[str, Any]]]:
    """Input and output models of an experiment."""
    models = api.get_task(task_id).get("models") or {}
    ids = {
        side: [i for m in models.get(side) or [] if (i := api.ref_id(m.get("model")))]
        for side in ("input", "output")
    }
    wanted = sorted({i for side in ids.values() for i in side})
    known = {
        m["id"]: {
            "id": m["id"],
            "name": m.get("name"),
            "url": insight.redact(m.get("uri") or "") or None,
            "framework": m.get("framework"),
        }
        for batch in api.chunks(wanted)
        for m in api.fetch_all(
            "models.get_all_ex",
            "models",
            len(batch),
            id=batch,
            only_fields=["id", "name", "uri", "framework"],
            search_hidden=True,
        )
    }
    return {side: [known[i] for i in found if i in known] for side, found in ids.items()}


def _projects(**conditions: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    found = api.fetch_all(
        "projects.get_all_ex",
        "projects",
        MAX_PROJECTS,
        only_fields=["id", "name"],
        order_by=["name"],
        **conditions,
    )
    return [{"id": p["id"], "name": p["name"]} for p in found]


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_task_info(task_id: str) -> dict[str, Any]:
    """Get the status, project, tags, type, comment and dates of an experiment. Use get_task_setup for its code and container, get_task_parameters for its hyperparameters."""
    task = api.get_task(task_id)
    project_id = api.ref_id(task.get("project"))
    return {
        "id": task["id"],
        "name": task["name"],
        "status": task["status"],
        "archived": "archived" in (task.get("system_tags") or []),
        "project": api.project_names([project_id]).get(project_id or ""),
        "created": task.get("created"),
        "last_update": task.get("last_update"),
        "tags": task.get("tags") or [],
        "type": task.get("type"),
        "comment": insight.redact(task.get("comment") or ""),
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def list_tasks(
    project_name: ProjectName = None,
    status: Annotated[
        str | None,
        Field(
            description="One of created (draft), queued, in_progress, stopped, failed, completed, published"
        ),
    ] = None,
    tags: Annotated[
        list[str] | None,
        Field(description="Experiments with any of these tags; prefix a tag with - to exclude it"),
    ] = None,
    limit: Limit = 100,
    offset: Offset = 0,
    include_archived: Archived = False,
) -> list[dict[str, Any]]:
    """List experiments, newest first, filtered by project, status and tags.

    Experiments of subprojects are not included. Exactly limit rows means there may be more: call again with offset increased by limit.
    """
    query = _query(project_name, include_archived=include_archived, status=status, tags=tags)
    return _rows(
        _window(query, limit, offset), "id", "name", "status", "project", "created", "tags"
    )


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_task_parameters(task_id: str) -> dict[str, Any]:
    """Get the hyperparameters of an experiment, grouped by section."""
    flat = {
        f"{section}/{name}": insight.redact_value(f"{section}/{name}", str(item.get("value") or ""))
        for section, items in (api.get_task(task_id).get("hyperparams") or {}).items()
        for name, item in items.items()
    }
    return naive_nested_from_flat_dictionary(flat)


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_task_metrics(task_id: str) -> dict[str, Any]:
    """Get the last, lowest and highest value of every scalar an experiment reported. Use get_scalar_series to see how one of them developed."""
    return _metrics(api.get_tasks([task_id], ["last_metrics"])[0])


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_task_artifacts(task_id: str) -> dict[str, Any]:
    """Get the artifacts of an experiment with their type, size, hash and download url."""
    artifacts = (api.get_task(task_id).get("execution") or {}).get("artifacts") or []
    return {
        a["key"]: {
            "type": a.get("type"),
            "mode": a.get("mode"),
            "url": insight.redact(a.get("uri") or "") or None,
            "size": a.get("content_size"),
            "hash": a.get("hash"),
            "timestamp": datetime.fromtimestamp(a["timestamp"], UTC).isoformat()
            if a.get("timestamp")
            else None,
        }
        for a in artifacts
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_model_info(task_id: str) -> dict[str, Any]:
    """Get the input and output models of an experiment."""
    return _task_models(task_id)


@mcp.tool(annotations=READ_ONLY, tags={READ})
def list_models(project_name: ProjectName = None, limit: Limit = 200) -> list[dict[str, Any]]:
    """List the registered models that are not archived, latest first, of one project or of all. Exactly limit rows means there may be more: name a project to narrow it down."""
    conditions: dict[str, Any] = (
        {"project": [api.resolve_project(project_name)["id"]], "search_hidden": True}
        if project_name
        else {}
    )
    models = api.fetch_all(
        "models.get_all_ex",
        "models",
        limit,
        only_fields=["id", "name", "project.name", "framework", "tags", "task"],
        system_tags=["-archived"],
        order_by=["-last_update"],
        **conditions,
    )
    return [
        {
            "id": m["id"],
            "name": m.get("name"),
            "project": (m.get("project") or {}).get("name"),
            "framework": m.get("framework"),
            "tags": m.get("tags") or [],
            "task_id": api.ref_id(m.get("task")),
        }
        for m in models
    ]


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_model_artifacts(task_id: str) -> dict[str, Any]:
    """Get the model files an experiment used and produced, with their download urls."""
    return {f"{side}_models": models for side, models in _task_models(task_id).items()}


@mcp.tool(annotations=READ_ONLY, tags={READ})
def find_project_by_pattern(pattern: str) -> list[dict[str, Any]]:
    """Find projects whose name contains the text, ignoring case."""
    return _projects(name=_contains(pattern))


@mcp.tool(annotations=READ_ONLY, tags={READ})
def find_experiment_in_project(
    project_name: str, experiment_pattern: str, include_archived: Archived = False
) -> list[dict[str, Any]]:
    """Find the experiments of a project whose name contains the text, ignoring case."""
    query = _query(
        project_name, include_archived=include_archived, name=_contains(experiment_pattern)
    )
    tasks = api.fetch_all("tasks.get_all_ex", "tasks", MAX_COUNTED, **query)
    return _rows(tasks, "id", "name", "status", "project", "created")


@mcp.tool(annotations=READ_ONLY, tags={READ})
def list_projects() -> list[dict[str, Any]]:
    """List all projects."""
    return _projects()


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_project_stats(project_name: str) -> dict[str, Any]:
    """Count the experiments of a project by status and list their types. Subprojects are not included, and archived experiments are only counted."""
    query = _query(project_name, include_archived=True) | {
        "only_fields": ["id", "status", "type", "system_tags"]
    }
    everything = api.fetch_all("tasks.get_all_ex", "tasks", MAX_COUNTED, **query)
    tasks = [t for t in everything if "archived" not in (t.get("system_tags") or [])]
    status_counts: dict[str, int] = {}
    for task in tasks:
        status_counts[task["status"]] = status_counts.get(task["status"], 0) + 1
    return {
        "project_name": project_name,
        "total_tasks": len(tasks),
        "status_breakdown": status_counts,
        "task_types": sorted({t["type"] for t in tasks if t.get("type")}),
        "archived_tasks": len(everything) - len(tasks),
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def compare_tasks(
    task_ids: list[str],
    metrics: Annotated[
        list[str] | None, Field(description="Metric names to compare, all when left out")
    ] = None,
) -> dict[str, Any]:
    """Compare the last, lowest and highest metric values of experiments. Use diff_experiments to see what was set differently."""
    return {
        task["id"]: {
            "name": task["name"],
            "status": task["status"],
            "metrics": {m: v for m, v in _metrics(task).items() if not metrics or m in metrics},
        }
        for task in api.get_tasks(task_ids, ["name", "status", "last_metrics"])
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def search_tasks(
    query: Annotated[
        str, Field(description="Text to find in the name, description or tags, ignoring case")
    ],
    project_name: ProjectName = None,
    limit: Limit = 100,
    offset: Offset = 0,
    include_archived: Archived = False,
) -> list[dict[str, Any]]:
    """Search experiments by name, description or tag, newest first.

    Exactly limit rows means there may be more: call again with offset increased by limit.
    """
    conditions = _query(
        project_name,
        include_archived=include_archived,
        _any_={"fields": ["name", "comment", "tags"], "pattern": _contains(query)},
    )
    return _rows(
        _window(conditions, limit, offset),
        "id",
        "name",
        "status",
        "project",
        "created",
        "tags",
        "comment",
    )


def main() -> None:
    """Entry point for uvx clearml-mcp."""
    try:
        apply_mode(mcp, get_mode())
    except ValueError as e:
        raise SystemExit(str(e)) from None
    # The first tool call opens the ClearML session. Connecting here would delay or prevent the start while a VPN is down.
    mcp.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
