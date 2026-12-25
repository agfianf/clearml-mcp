"""Choosing experiments by filter, and the rules on which ones may be removed."""

import re
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from clearml_mcp import api
from clearml_mcp.server import protected_tags

MAX_SELECTED = 1000
MAX_EXAMINED = 20_000
SAMPLE_SIZE = 20
NOTHING_FOUND_YET = f"Nothing in the {MAX_EXAMINED} least recently updated experiments matches, the newer ones were not examined. Narrow the filter to a project."

ACTIVE = {"in_progress", "queued"}
# Datasets, pipelines and reports are stored as tasks. Their versions and steps depend on each other, so a clean-up by filter must never pick them up.
SPECIAL = {"dataset": "a dataset version", "pipeline": "a pipeline run", "reports": "a report"}

TASK_FIELDS = [
    "name",
    "status",
    "type",
    "tags",
    "system_tags",
    "last_update",
    "last_iteration",
    "project.name",
    "parent.system_tags",
]

Status = Literal["created", "queued", "in_progress", "stopped", "failed", "completed", "published"]
Allow = Literal["unarchived", "published", "protected"]


class ExperimentFilter(BaseModel):
    """Which experiments to pick. All given conditions must hold."""

    model_config = ConfigDict(extra="forbid")

    project: str | None = Field(None, description="Exact project name or id.")
    include_subprojects: bool = Field(
        default=True, description="Also look in the projects below it."
    )
    status: list[Status] | None = Field(
        None, description="Any of these statuses. 'created' is a draft."
    )
    name_contains: str | None = Field(None, description="Literal text in the name, ignoring case.")
    tags: list[str] | None = Field(None, description="Must carry all of these tags.")
    exclude_tags: list[str] | None = Field(None, description="Must carry none of these tags.")
    older_than_days: int | None = Field(
        None, ge=0, description="Not updated for at least this many days."
    )
    no_results: bool = Field(
        default=False, description="Only experiments without any metric, artifact or output model."
    )
    archived: bool = Field(
        default=False, description="True looks at archived experiments, false at the others."
    )

    def is_empty(self) -> bool:
        """Whether nothing narrows the choice, which would select the whole server."""
        return not (
            self.project
            or self.status
            or self.name_contains
            or self.tags
            or self.older_than_days
            or self.no_results
        )


def _cutoff(days: int) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")


def _has_results(task: dict[str, Any]) -> bool:
    return bool(
        task.get("last_iteration")
        or task.get("last_metrics")
        or (task.get("execution") or {}).get("artifacts")
        or (task.get("models") or {}).get("output")
    )


def _part_of_pipeline_or_dataset(task: dict[str, Any]) -> bool:
    """Steps of a pipeline carry no mark of their own. They are in a hidden project, or have the pipeline run as parent."""
    project, parent = task.get("project"), task.get("parent")
    return bool(
        SPECIAL.keys() & set(task.get("system_tags") or [])
        or (isinstance(project, dict) and "/." in (project.get("name") or ""))
        or (isinstance(parent, dict) and "pipeline" in (parent.get("system_tags") or []))
    )


def select(
    criteria: ExperimentFilter, max_items: int = MAX_SELECTED
) -> tuple[list[dict[str, Any]], bool]:
    """Return the matching experiments, least recently updated first, and whether the list was cut."""
    if criteria.is_empty():
        raise ToolError(
            "The filter is empty and would match every experiment on the server. Give at least a project, status, name, tag or age"
        )
    fields = ["id", *TASK_FIELDS]
    query: dict[str, Any] = {
        "order_by": ["last_update"],
        "system_tags": ["archived"] if criteria.archived else ["-archived"],
    }
    if criteria.project:
        project = api.resolve_project(criteria.project)
        if "/." in project["name"]:
            raise ToolError(
                f"{project['name']!r} holds datasets, pipeline runs or reports, which a filter never picks. Name the exact experiments"
            )
        query["project"] = [project["id"]]
        query["include_subprojects"] = criteria.include_subprojects
    if criteria.status:
        query["status"] = list(criteria.status)
    if criteria.name_contains:
        query["name"] = f"(?i){re.escape(criteria.name_contains)}"
    if criteria.tags:
        query["tags"] = ["__$all", *criteria.tags]
    cutoff = _cutoff(criteria.older_than_days) if criteria.older_than_days is not None else None
    if cutoff:
        query["last_update"] = [f"<{cutoff}"]
    if criteria.no_results:
        fields += ["last_metrics", "execution.artifacts", "models.output"]

    excluded = {t.lower() for t in criteria.exclude_tags or []}

    def matches(task: dict[str, Any]) -> bool:
        # The conditions that decide over removal are checked again here instead of trusting the query alone.
        return (
            not _part_of_pipeline_or_dataset(task)
            and ("archived" in (task.get("system_tags") or [])) == criteria.archived
            and not excluded & {tag.lower() for tag in task.get("tags") or []}
            and (not cutoff or (task.get("last_update") or "")[:19] <= cutoff)
            and not (criteria.no_results and _has_results(task))
        )

    found: list[dict[str, Any]] = []
    for page in range(MAX_EXAMINED // api.PAGE_SIZE):
        batch = (
            api.call(
                "tasks.get_all_ex",
                page=page,
                page_size=api.PAGE_SIZE,
                only_fields=fields,
                **query,
            ).get("tasks")
            or []
        )
        found += [t for t in batch if matches(t)]
        if len(found) > max_items:
            return found[:max_items], True
        if len(batch) < api.PAGE_SIZE:
            return found, False
    return found, True


def pick(
    task_ids: list[str] | None, criteria: ExperimentFilter | None
) -> tuple[list[dict[str, Any]], bool]:
    """Resolve the usual pair of arguments, explicit ids or a filter, to experiments."""
    if bool(task_ids) == bool(criteria):
        raise ToolError("Give either task_ids or filter, not both and not neither")
    if task_ids:
        if len(task_ids) > MAX_SELECTED:
            raise ToolError(f"At most {MAX_SELECTED} experiments at a time")
        return api.get_tasks(task_ids, TASK_FIELDS), False
    assert criteria is not None  # noqa: S101 - narrowed by the check above
    return select(criteria)


def protected_by(item: dict[str, Any]) -> list[str]:
    """Tags of an experiment or model that protect it."""
    keep = protected_tags()
    return [t for t in item.get("tags") or [] if t.lower() in keep]


def removal_block(task: dict[str, Any], allow: Iterable[str]) -> str | None:
    """Reason why an experiment must not be deleted or reset, or None when it may be.

    The server would delete an archived experiment even when it is published, so these rules are the only safeguard.
    """
    allow = set(allow)
    system = set(task.get("system_tags") or [])
    for tag, label in SPECIAL.items():
        if tag in system:
            return f"is {label}, remove it in the ClearML web app or SDK"
    if task["status"] in ACTIVE:
        return "is queued or running, stop it first"
    if task["status"] == "published" and "published" not in allow:
        return "is published (needs allow=['published'])"
    if (tags := protected_by(task)) and "protected" not in allow:
        return f"has the protected tag {', '.join(tags)} (needs allow=['protected'])"
    return None


def group_skipped(skipped: list[tuple[dict[str, Any], str]]) -> list[dict[str, Any]]:
    """Summarise skipped items per reason, with a few examples each."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for item, reason in skipped:
        groups.setdefault(reason, []).append(item)
    return [
        {
            "reason": reason,
            "count": len(items),
            "examples": [{"id": i["id"], "name": i.get("name")} for i in items[:5]],
        }
        for reason, items in groups.items()
    ]


def brief(task: dict[str, Any]) -> dict[str, Any]:
    """Short description of an experiment for previews."""
    project = task.get("project")
    return {
        "id": task["id"],
        "name": task.get("name"),
        "status": task.get("status"),
        "project": project.get("name") if isinstance(project, dict) else project,
        "last_update": (task.get("last_update") or "")[:10],
        "tags": task.get("tags") or [],
    }
