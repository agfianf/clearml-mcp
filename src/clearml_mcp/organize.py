"""Tools that keep projects and experiments tidy. Everything here can be undone."""

import re
from typing import Annotated, Any, Literal

from fastmcp.exceptions import ToolError
from pydantic import Field

from clearml_mcp import api, plans
from clearml_mcp.selection import (
    ACTIVE,
    NOTHING_FOUND_YET,
    SAMPLE_SIZE,
    ExperimentFilter,
    brief,
    group_skipped,
    pick,
    protected_by,
    select,
)
from clearml_mcp.server import CREATES, READ, READ_ONLY, UPDATES, WRITE, mcp, protected_tags

Action = Literal["archive", "unarchive", "tag", "move"]
MAX_LISTED = 100
STALE_RUNNING_DAYS = 2


def _require_tags(add_tags: list[str] | None, remove_tags: list[str] | None) -> None:
    if not (add_tags or remove_tags):
        raise ToolError("The tag action needs add_tags or remove_tags")


def _archivable(
    tasks: list[dict[str, Any]], *, by_filter: bool
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    chosen, skipped = [], []
    for task in tasks:
        if task["status"] in ACTIVE:
            skipped.append((task, "is queued or running"))
        elif by_filter and (tags := protected_by(task)):
            skipped.append((task, f"has the protected tag {', '.join(tags)}"))
        else:
            chosen.append(task)
    return chosen, skipped


def _tag_change(
    add_tags: list[str] | None, remove_tags: list[str] | None
) -> tuple[dict[str, Any], str]:
    """Spell out a tag change for the preview and for the text the user confirms."""
    report: dict[str, Any] = {"add_tags": add_tags or [], "remove_tags": remove_tags or []}
    if unprotected := [t for t in remove_tags or [] if t.lower() in protected_tags()]:
        report["warning"] = (
            f"Without {', '.join(unprotected)} these experiments are no longer protected from deletion"
        )
    detail = "".join(
        f", {verb} {', '.join(tags)}"
        for verb, tags in (("add", add_tags), ("remove", remove_tags))
        if tags
    )
    return report, detail


def _change(
    entity: str,
    action: Action,
    ids: list[str],
    *,
    project_id: str | None,
    add_tags: list[str] | None,
    remove_tags: list[str] | None,
) -> dict[str, Any]:
    if action in ("archive", "unarchive"):
        succeeded, failed = api.batch_call(f"{entity}.{action}_many", ids)
        result: dict[str, Any] = {"changed": len(succeeded)}
    else:
        changed = 0
        failed = []
        for batch in api.chunks(ids):
            try:
                if action == "tag":
                    data = api.call(
                        f"{entity}.update_tags",
                        ids=batch,
                        add_tags=add_tags or [],
                        remove_tags=remove_tags or [],
                    )
                    changed += data.get("updated") or 0
                else:
                    api.call(f"{entity}.move", ids=batch, project=project_id)
                    changed += len(batch)
            except ToolError as e:
                failed.extend({"id": i, "error": str(e)} for i in batch)
        result = {"changed": changed}
    if failed:
        result["failed"] = failed
    return result


@mcp.tool(annotations=UPDATES, tags={WRITE})
def organize_experiments(
    action: Annotated[
        Action,
        Field(
            description="archive hides experiments and can be undone with unarchive; tag adds or removes tags; move puts them in another project."
        ),
    ],
    task_ids: Annotated[
        list[str] | None, Field(description="Exact experiments. The change is made at once.")
    ] = None,
    filter: Annotated[
        ExperimentFilter | None,
        Field(
            description="Pick experiments by condition. Returns a preview to apply with apply_plan."
        ),
    ] = None,
    add_tags: Annotated[list[str] | None, Field(description="For tag.")] = None,
    remove_tags: Annotated[list[str] | None, Field(description="For tag.")] = None,
    project: Annotated[
        str | None, Field(description="For move: name or id of the target project.")
    ] = None,
    create_project: Annotated[
        bool, Field(description="For move: create the target project when it does not exist.")
    ] = False,
) -> dict[str, Any]:
    """Archive, unarchive, tag or move many experiments.

    With task_ids the change happens now. With a filter nothing changes yet: you get the count, a sample and a plan_id for apply_plan. Queued and running experiments are never archived. A filter also leaves experiments with a protected tag alone when archiving.
    """
    target = None
    if action == "tag":
        _require_tags(add_tags, remove_tags)
    if action == "move":
        if not project:
            raise ToolError("The move action needs project")
        # A preview must not create the project yet.
        target = (
            None
            if create_project and filter
            else api.resolve_project(project, create=create_project)
        )

    tasks, truncated = pick(task_ids, filter)
    chosen, skipped = (
        _archivable(tasks, by_filter=filter is not None) if action == "archive" else (tasks, [])
    )
    ids = [t["id"] for t in chosen]

    def run() -> dict[str, Any]:
        if not ids:
            return {"changed": 0}
        now = ids
        if action == "archive" and filter:
            now = [t["id"] for t in api.get_tasks(ids, ["status"]) if t["status"] not in ACTIVE]
        destination = target or (
            api.resolve_project(project, create=create_project)
            if action == "move" and project
            else None
        )
        result = _change(
            "tasks",
            action,
            now,
            project_id=destination["id"] if destination else None,
            add_tags=add_tags,
            remove_tags=remove_tags,
        )
        if len(now) < len(ids):
            result["left_running"] = len(ids) - len(now)
        return result

    report: dict[str, Any] = {"action": action, "matched": len(chosen)}
    if skipped:
        report["skipped"] = group_skipped(skipped)
    if task_ids:
        return report | run()
    report["sample"] = [brief(t) for t in chosen[:SAMPLE_SIZE]]
    if truncated:
        report["note"] = (
            f"Only the {len(tasks)} least recently updated matches are in this plan. After applying it, run it again for the rest, and for tag narrow the filter with tags or exclude_tags so that it does not find the same ones."
        )
    if not chosen:
        return report | {"next": NOTHING_FOUND_YET if truncated else "Nothing to change."}
    detail = f" to {project}" if action == "move" else ""
    if action == "tag":
        change, detail = _tag_change(add_tags, remove_tags)
        report |= change
    return report | plans.add(f"{action} {len(chosen)} experiments{detail}", run, destructive=False)


@mcp.tool(annotations=UPDATES, tags={WRITE})
def organize_models(
    action: Annotated[Action, Field(description="archive, unarchive, tag or move.")],
    model_ids: Annotated[list[str], Field(description="Models from list_models.", min_length=1)],
    add_tags: Annotated[list[str] | None, Field(description="For tag.")] = None,
    remove_tags: Annotated[list[str] | None, Field(description="For tag.")] = None,
    project: Annotated[
        str | None, Field(description="For move: name or id of an existing project.")
    ] = None,
) -> dict[str, Any]:
    """Archive, unarchive, tag or move many models in the registry at once. Takes effect now and can be undone. For the name, comment or metadata of one model use update_model."""
    target = None
    if action == "tag":
        _require_tags(add_tags, remove_tags)
    if action == "move":
        if not project:
            raise ToolError("The move action needs project")
        target = api.resolve_project(project)["id"]
    return {"action": action} | _change(
        "models", action, model_ids, project_id=target, add_tags=add_tags, remove_tags=remove_tags
    )


@mcp.tool(annotations=UPDATES, tags={WRITE})
def apply_plan(
    plan_id: Annotated[str, Field(description="From the preview.")],
    confirm: Annotated[str, Field(description="The confirm text of the preview, word for word.")],
) -> dict[str, Any]:
    """Carry out a previewed change that can be undone, such as archiving by filter. Deletions need apply_destructive_plan."""
    return plans.apply(plan_id, confirm, destructive=False)


@mcp.tool(annotations=CREATES, tags={WRITE})
def create_project(
    name: Annotated[
        str,
        Field(
            description="Full path, for example 'Team/Detection'. Missing parents are created too."
        ),
    ],
    description: Annotated[str, Field(description="What the project is for.")] = "",
    tags: Annotated[list[str] | None, Field(description="Tags of the project.")] = None,
    output_destination: Annotated[
        str | None,
        Field(
            description="Default storage for models and artifacts, for example s3://host:9000/bucket."
        ),
    ] = None,
) -> dict[str, Any]:
    """Create a project. Fails when the name is taken."""
    if api.find_project(name):
        raise ToolError(f"Project {name!r} exists already")
    payload: dict[str, Any] = {"name": name, "description": description, "tags": tags or []}
    if output_destination:
        payload["default_output_destination"] = output_destination
    return {"id": api.call("projects.create", **payload)["id"], "name": name}


@mcp.tool(annotations=UPDATES, tags={WRITE})
def update_project(
    project: Annotated[str, Field(description="Name or id.")],
    new_name: Annotated[
        str | None, Field(description="New last part of the name, without '/'. Subprojects follow.")
    ] = None,
    move_under: Annotated[
        str | None, Field(description="Existing project to move it into, or '' for the top level.")
    ] = None,
    description: Annotated[str | None, Field(description="Replaces the description.")] = None,
    tags: Annotated[
        list[str] | None, Field(description="Replaces all tags of the project.")
    ] = None,
) -> dict[str, Any]:
    """Rename, move or describe a project. Experiments and subprojects stay in it."""
    found = api.resolve_project(project)
    parent, _, leaf = found["name"].rpartition("/")
    payload: dict[str, Any] = {}
    if new_name:
        if "/" in new_name:
            raise ToolError(
                "new_name is only the last part of the name, use move_under to change where the project is"
            )
        leaf = new_name
        payload["name"] = f"{parent}/{leaf}" if parent else leaf
    if description is not None:
        payload["description"] = description
    if tags is not None:
        payload["tags"] = tags
    if not payload and move_under is None:
        raise ToolError("Nothing to change")

    location = None
    if move_under is not None:
        location = api.resolve_project(move_under)["name"] if move_under else ""
        moved = f"{location}/{leaf}" if location else leaf
        if location != parent and api.find_project(moved):
            raise ToolError(f"Project {moved!r} exists already")
    if payload.get("name", found["name"]) != found["name"] and api.find_project(payload["name"]):
        raise ToolError(
            f"Project {payload['name']!r} exists already, use plan_merge_projects to join them"
        )

    if payload:
        api.call("projects.update", project=found["id"], **payload)
    if location is not None and location != parent:
        api.call("projects.move", project=found["id"], new_location=location)
        parent = location
    return {"id": found["id"], "name": f"{parent}/{leaf}" if parent else leaf, "was": found["name"]}


def _bucket(criteria: ExperimentFilter, why: str) -> dict[str, Any] | None:
    tasks, truncated = select(criteria)
    tasks = [t for t in tasks if not protected_by(t) and t["status"] not in ACTIVE]
    if not tasks:
        return None
    return {
        "why": why,
        "count": f"{len(tasks)}+" if truncated else len(tasks),
        "sample": [brief(t) for t in tasks[:5]],
        "filter": criteria.model_dump(exclude_defaults=True),
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def audit_project(
    project: Annotated[str, Field(description="Name or id. Subprojects are included.")],
    stale_days: Annotated[
        int, Field(ge=1, description="Untouched for this long counts as stale.")
    ] = 90,
) -> dict[str, Any]:
    """Find what could be tidied up in a project: abandoned drafts, runs without results, copies nobody renamed, runs that look stuck, and archived ones that could be deleted.

    Each finding carries the filter to pass to organize_experiments (action archive), or to plan_delete_experiments for the archived ones. Findings may overlap. They are suggestions: a failed run can still hold a lesson, so let the user decide.
    """
    name = api.resolve_project(project)["name"]
    findings = {
        "stale_drafts": _bucket(
            ExperimentFilter(project=name, status=["created"], older_than_days=stale_days),
            f"Drafts nobody touched for {stale_days} days",
        ),
        "without_results": _bucket(
            ExperimentFilter(project=name, status=["failed", "stopped"], no_results=True),
            "Failed or stopped before reporting any metric, artifact or model",
        ),
        "old_failures": _bucket(
            ExperimentFilter(project=name, status=["failed"], older_than_days=stale_days),
            f"Failed more than {stale_days} days ago",
        ),
        "copies_of_copies": _bucket(
            ExperimentFilter(project=name, name_contains="Clone Of Clone Of"),
            "Copies of copies that never got a name of their own",
        ),
        "archived": _bucket(
            ExperimentFilter(project=name, archived=True),
            "Archived already, the only ones to consider for deletion",
        ),
    }
    running, _ = select(
        ExperimentFilter(project=name, status=["in_progress"], older_than_days=STALE_RUNNING_DAYS)
    )
    everything, truncated = select(ExperimentFilter(project=name))
    names: dict[str, int] = {}
    for task in everything:
        names[task["name"]] = names.get(task["name"], 0) + 1
    duplicates = sorted(((n, c) for n, c in names.items() if c > 1), key=lambda item: -item[1])
    return {
        "project": name,
        "active_experiments": f"{len(everything)}+" if truncated else len(everything),
        "untagged": sum(1 for t in everything if not t.get("tags")),
        "findings": {k: v for k, v in findings.items() if v},
        "looks_stuck": [brief(t) for t in running[:SAMPLE_SIZE]],
        "same_name": [{"name": n, "count": c} for n, c in duplicates[:10]],
    }


def project_contents(project_id: str, name: str) -> dict[str, Any]:
    """Count everything a project and its subprojects hold.

    Datasets and pipelines sit in hidden subprojects, so a project that shows zero experiments can still hold them. The server's own counts leave out archived datasets, hence the separate look at the hidden projects.
    """
    counts = api.call("projects.validate_delete", project=project_id)
    kept = {k: v for k, v in counts.items() if v and not k.startswith("non_archived_")}
    below = (
        api.call(
            "projects.get_all_ex",
            name=f"^{re.escape(name)}/",
            only_fields=["id", "name"],
            search_hidden=True,
            page=0,
            page_size=api.PAGE_SIZE,
        ).get("projects")
        or []
    )
    hidden = [p["name"] for p in below if "/." in p["name"]]
    if hidden:
        kept["hidden_dataset_or_pipeline_projects"] = len(hidden)
    if not kept:
        # In a dataset or pipeline project the server counts only what is not archived.
        for entity in ("tasks", "models"):
            if api.call(
                f"{entity}.get_all_ex",
                project=[project_id],
                only_fields=["id"],
                search_hidden=True,
                page=0,
                page_size=1,
            ).get(entity):
                kept[f"archived_{entity}"] = "at least 1"
    return kept


@mcp.tool(annotations=READ_ONLY, tags={READ})
def audit_workspace(
    name_contains: Annotated[
        str | None, Field(description="Only look at projects with this text in the name.")
    ] = None,
) -> dict[str, Any]:
    """Look over all projects for ones that are truly empty and for names that differ only in case or punctuation.

    Only the topmost project of an empty tree is listed. A project counts as empty only when it and its subprojects hold no experiments, models, datasets, pipelines or reports, archived ones included. Remove empty ones with plan_delete_project and join doubles with plan_merge_projects.
    """
    query: dict[str, Any] = {"name": f"(?i){re.escape(name_contains)}"} if name_contains else {}
    projects = api.fetch_all(
        "projects.get_all_ex",
        "projects",
        2000,
        only_fields=["id", "name"],
        include_stats=True,
        order_by=["name"],
        **query,
    )
    # Hidden projects hold datasets and pipelines. Looking them up in one go saves two calls per project.
    hidden = [
        p["name"]
        for p in api.fetch_all(
            "projects.get_all_ex",
            "projects",
            10_000,
            name=r"/\.",
            only_fields=["id", "name"],
            search_hidden=True,
            order_by=["name"],
        )
    ]
    empty: list[dict[str, str]] = []
    look_empty_but_are_not: list[dict[str, Any]] = []
    for project in projects:
        name = project["name"]
        if any(name.startswith(f"{e['name']}/") for e in [*empty, *look_empty_but_are_not]):
            continue
        stats = project.get("stats") or {}
        if any((stats.get(state) or {}).get("total_tasks") for state in ("active", "archived")):
            continue
        inside = sum(1 for h in hidden if h.startswith(f"{name}/"))
        contents = (
            {"hidden_dataset_or_pipeline_projects": inside}
            if inside
            else project_contents(project["id"], name)
        )
        if contents:
            look_empty_but_are_not.append({"name": name, "holds": contents})
        else:
            empty.append({"id": project["id"], "name": name})

    similar: dict[str, list[str]] = {}
    for project in projects:
        similar.setdefault(re.sub(r"[^a-z0-9/]", "", project["name"].lower()), []).append(
            project["name"]
        )
    return {
        "projects": len(projects),
        "empty_count": len(empty),
        "empty": empty[:MAX_LISTED],
        "no_experiments_but_not_empty": look_empty_but_are_not[:MAX_LISTED],
        "similar_names": [names for names in similar.values() if len(names) > 1][:MAX_LISTED],
    }
