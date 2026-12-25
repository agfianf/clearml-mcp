"""Tools that delete. Each one previews first; apply_destructive_plan does the work."""

import json
import re
import time
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Annotated, Any, Literal

import requests
from clearml.storage.helper import StorageHelper
from fastmcp.exceptions import ToolError
from pydantic import Field

from clearml_mcp import api, plans
from clearml_mcp.organize import project_contents
from clearml_mcp.selection import (
    ACTIVE,
    NOTHING_FOUND_YET,
    SAMPLE_SIZE,
    TASK_FIELDS,
    Allow,
    ExperimentFilter,
    brief,
    group_skipped,
    pick,
    protected_by,
    removal_block,
)
from clearml_mcp.server import DESTROYS, DESTRUCTIVE, READ_ONLY, mcp

Files = Literal["server", "client", "keep"]

FILES_HELP = "What happens to the stored files. server: the ClearML server deletes them in the background, debug images included (also ones that were only reported by address), which for S3, MinIO, Azure or GCS works only when the server itself has credentials. client: this machine deletes artifacts and models with the credentials in clearml.conf, reports every file, and leaves debug images. keep: leave everything in storage."
ALLOW_HELP = "Safeguards to lift, only with explicit ids and only when the user asked for it: unarchived, published, protected."
MAX_ROWS = 100_000
SLOW_SECONDS = 4.0
MAX_REPORTED = 50
# Complete lists of files that stayed behind, kept because the experiments that knew the addresses are gone.
LISTS_FOLDER = Path.home() / ".clearml-mcp"
# Levels below the source that projects.merge renames. Deeper ones keep the name of the deleted project.
MERGE_LEVELS = 2
LINKED = "it was only linked, no experiment wrote it"
FORCING = {"unarchived", "published"}
# The SDK and upload_artifact store everything an experiment writes below "<name>.<experiment id>/".
EXPERIMENT_FOLDER = re.compile(r"\.([0-9a-f]{32})/")
REMOTE_STORAGE = ("http://", "https://", "s3://", "gs://", "azure://")

TaskIds = Annotated[list[str] | None, Field(description="Exact experiments.")]
Filter = Annotated[
    ExperimentFilter | None,
    Field(
        description="Pick by condition. Only drafts and archived experiments can be deleted this way, so set archived=true or status=['created']."
    ),
]


def _check_allow(allow: list[Allow] | None, ids: list[str] | None) -> list[Allow]:
    if allow and not ids:
        raise ToolError("Safeguards can be lifted only for explicit ids, not for a filter")
    return allow or []


def _location(uri: str) -> str:
    scheme, _, rest = uri.partition("://")
    return f"{scheme}://{rest.split('/', 1)[0]}" if rest else "other"


def _delete_http(uri: str) -> bool:
    """Delete from the ClearML file server. The SDK would do this without a time limit."""
    container = StorageHelper.get(uri)._container  # noqa: SLF001
    response = requests.delete(
        uri,
        # Holds the token only when the address is on the file server of clearml.conf.
        headers=container.get_headers(uri),
        timeout=(5, 30),
        # Also follows CLEARML_API_HOST_VERIFY_CERT.
        verify=container.session.verify,
    )
    return response.ok


def _listed(key: str, rows: Sequence[Any]) -> dict[str, Any]:
    """Show the first rows and their number. A list that has to be cut is saved whole on this machine."""
    result: dict[str, Any] = {key: rows[:MAX_REPORTED], f"{key}_count": len(rows)}
    if len(rows) <= MAX_REPORTED:
        return result
    target = LISTS_FOLDER / f"{key}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.json"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        # Long, but these addresses are recorded nowhere else.
        return result | {key: rows}
    return result | {f"{key}_complete_list": str(target)}


def delete_files(uris: list[str]) -> dict[str, Any]:
    """Delete files with the credentials on this machine and return every one that is still there."""
    left = []
    unreachable: set[str] = set()
    for uri in uris:
        # A file:// address belongs to the machine that ran the experiment. Here it could name an unrelated file.
        if not uri.startswith(REMOTE_STORAGE):
            problem = "not in shared storage, delete it on the machine it is on"
        elif _location(uri) in unreachable:
            problem = "the storage did not answer"
        else:
            problem = None
            began = time.monotonic()
            try:
                with api.sdk():
                    deleted = (
                        _delete_http(uri)
                        if uri.startswith("http")
                        else StorageHelper.get(uri).delete(uri, silent=True)
                    )
                if not deleted:
                    problem = "the storage did not delete it, it may be missing or not permitted"
            except Exception as e:
                problem = str(e)[:200]
            if problem and time.monotonic() - began > SLOW_SECONDS:
                # Otherwise every further file would cost the same wait.
                unreachable.add(_location(uri))
        if problem:
            left.append({"uri": uri, "error": problem})
    return {
        "files_deleted": len(uris) - len(left),
        "files_left": left,
    }


def _folder_owner(uri: str) -> str | None:
    """Id of the experiment that wrote a file, or None when the file was only linked from elsewhere."""
    found = EXPERIMENT_FOLDER.findall(uri)
    return found[-1] if found else None


def _listed_models(task: dict[str, Any]) -> set[str]:
    """Ids of the models in the output list of an experiment."""
    entries = (task.get("models") or {}).get("output") or []
    return {model_id for e in entries if (model_id := api.ref_id(e.get("model")))}


def _output_models(tasks: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Models the server treats as output of each experiment: the ones it created and the ones it lists as output.

    The two differ when a later experiment continued training a model.
    """
    query: dict[str, Any] = {
        "only_fields": ["id", "name", "uri", "ready", "tags", "task"],
        "search_hidden": True,
    }
    models: dict[str, dict[str, dict[str, Any]]] = {t["id"]: {} for t in tasks}
    for batch in api.chunks([t["id"] for t in tasks]):
        for model in api.fetch_all("models.get_all_ex", "models", MAX_ROWS, task=batch, **query):
            if (owner := api.ref_id(model.get("task"))) in models:
                models[owner][model["id"]] = model
    listed: dict[str, set[str]] = {}
    for task in tasks:
        for model_id in _listed_models(task):
            listed.setdefault(model_id, set()).add(task["id"])
    for batch in api.chunks(sorted(listed)):
        for model in api.fetch_all("models.get_all_ex", "models", MAX_ROWS, id=batch, **query):
            for owner in listed[model["id"]]:
                models[owner][model["id"]] = model
    return {task_id: list(found.values()) for task_id, found in models.items()}


def _model_users(model_ids: Iterable[str]) -> dict[str, dict[str, str]]:
    """Experiments that take each model as input, as {model id: {experiment id: name}}."""
    wanted = set(model_ids)
    users: dict[str, dict[str, str]] = {}
    for batch in api.chunks(sorted(wanted)):
        for task in api.fetch_all(
            "tasks.get_all_ex",
            "tasks",
            MAX_ROWS,
            **{"models.input.model": batch},
            only_fields=["id", "name", "models.input"],
            search_hidden=True,
        ):
            for entry in (task.get("models") or {}).get("input") or []:
                if (model_id := api.ref_id(entry.get("model"))) in wanted:
                    users.setdefault(model_id, {})[task["id"]] = task["name"]
    return users


def _models_at(uris: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """Registered models by the address of their file."""
    found: dict[str, list[dict[str, Any]]] = {}
    for batch in api.chunks(sorted(set(uris))):
        for model in api.fetch_all(
            "models.get_all_ex",
            "models",
            MAX_ROWS,
            uri=batch,
            only_fields=["id", "name", "uri"],
            search_hidden=True,
        ):
            found.setdefault(model["uri"], []).append(model)
    return found


def _published_children(task_ids: list[str]) -> dict[str, str]:
    """Experiments with a published child, with the name of that child."""
    children: dict[str, str] = {}
    for batch in api.chunks(task_ids):
        for child in api.fetch_all(
            "tasks.get_all_ex",
            "tasks",
            MAX_ROWS,
            parent=batch,
            status=["published"],
            only_fields=["id", "name", "parent"],
            search_hidden=True,
        ):
            if parent := api.ref_id(child.get("parent")):
                children[parent] = child["name"]
    return children


def _delete_unshared(uris: Iterable[str], staying: Iterable[str] = ()) -> dict[str, Any]:
    """Delete the files that nothing else needs, and say why the others stay.

    Call it after the entries are gone, so that every model still in the registry counts. staying holds files that the preview did not list as going.
    """
    wanted, shown_as_staying = set(uris), set(staying)
    every = sorted(wanted | shown_as_staying)
    try:
        models = _models_at(every)
    except ToolError as e:
        # The entries are gone already, so this answer is the only place where the addresses can still be found.
        return {
            "files_deleted": 0,
            "files_problem": f"Could not check which files are still in use, so none was deleted: {e}",
        } | _listed("files_left", [{"uri": u, "error": "not tried"} for u in every])
    spared = {}
    for uri in every:
        owner = _folder_owner(uri)
        if uri in models:
            spared[uri] = f"model {models[uri][0]['name']!r} uses it"
        elif not owner:
            spared[uri] = LINKED
        elif uri not in wanted:
            spared[uri] = f"not listed as going in the preview, experiment {owner} wrote it"
    result = delete_files([u for u in every if u not in spared])
    result |= _listed("files_left", result["files_left"])
    if spared:
        result |= _listed("files_spared", [{"uri": u, "why": why} for u, why in spared.items()])
    return result


def _settle(
    entity: Literal["tasks", "models"],
    failed: list[dict[str, str]],
    resetting: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Return the failures that are real: a server that answers too late has often done the work.

    resetting holds the experiments that were no drafts before a reset, so for them being one now means it worked.
    """
    ids = [f["id"] for f in failed]
    try:
        existing = {
            found["id"]: found.get("status")
            for batch in api.chunks(ids)
            for found in api.fetch_all(
                f"{entity}.get_all_ex",
                entity,
                len(batch),
                id=batch,
                only_fields=["id", *(["status"] if entity == "tasks" else [])],
                search_hidden=True,
            )
        }
    except ToolError as e:
        unknown = f"; could not check whether it happened anyway: {e}"
        return [f | {"error": f["error"] + unknown} for f in failed]
    reset = {i for i in resetting if existing.get(i) == "created"}
    return [f for f in failed if f["id"] in existing and f["id"] not in reset]


def _files_note(files: Files, uris: list[str]) -> dict[str, Any]:
    return {"files": files, "file_locations": dict(Counter(_location(u) for u in uris))}


def _files_result(files: Files, uris: list[str], staying: Iterable[str] = ()) -> dict[str, Any]:
    if files == "client":
        return _delete_unshared(uris, staying)
    if files == "server":
        return {
            "files_handed_to_server": len(uris),
            "note": "The server deletes the files in the background and does not report back. Files in S3, MinIO, Azure or GCS stay when the server has no credentials for them.",
        }
    return _listed("files_kept", sorted({*uris, *staying}))


def _artifact_size(tasks: list[dict[str, Any]]) -> int:
    return sum(
        a.get("content_size") or 0
        for t in tasks
        for a in (t.get("execution") or {}).get("artifacts") or []
        if a.get("mode") == "output"
    )


def _artifact_uris(task: dict[str, Any]) -> list[str]:
    return [
        a["uri"]
        for a in (task.get("execution") or {}).get("artifacts") or []
        if a.get("mode") == "output" and a.get("uri")
    ]


@dataclass
class _Removal:
    """What happens to the models and files of the experiments that can be removed."""

    tasks: list[dict[str, Any]] = field(default_factory=list)
    models: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    doomed: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    files: dict[str, list[str]] = field(default_factory=dict)
    linked_files: dict[str, list[str]] = field(default_factory=dict)

    def files_going(self, task_ids: Iterable[str]) -> set[str]:
        """Addresses of the files that go with these experiments."""
        return {u for i in task_ids for u in self.files[i]}

    def files_staying(self, task_ids: Iterable[str]) -> set[str]:
        """Addresses these experiments mention, of files that nothing in this plan removes."""
        ids = list(task_ids)
        return {u for i in ids for u in self.linked_files[i]} - self.files_going(ids)

    def model_names(self, *, deleted: bool) -> list[str]:
        """Names of the models that go, or of those that stay."""
        going = {m["id"]: m["name"] for group in self.doomed.values() for m in group}
        every = {m["id"]: m["name"] for t in self.tasks for m in self.models.get(t["id"], [])}
        return sorted(
            going.values() if deleted else [n for i, n in every.items() if i not in going]
        )


def _users_first(
    tasks: list[dict[str, Any]],
    models: dict[str, list[dict[str, Any]]],
    users: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Order experiments so that one that uses a model goes before the one that made it.

    The server removes them one by one, and keeps a model for as long as an experiment that uses it is there.
    """
    by_id = {t["id"]: t for t in tasks}
    before = {
        id_: {u for m in models[id_] for u in users.get(m["id"], {}) if u in by_id and u != id_}
        for id_ in by_id
    }
    try:
        return [by_id[i] for i in TopologicalSorter(before).static_order()]
    except CycleError:
        return tasks


def _blocked_by_models(
    task: dict[str, Any],
    models: list[dict[str, Any]],
    doomed: list[dict[str, Any]],
    leaving: Iterable[str],
    allow: list[Allow],
) -> str | None:
    """Reason why the models of an experiment do not let it go."""
    if "protected" not in allow and (guarded := [m["name"] for m in models if protected_by(m)]):
        return f"created the protected model {guarded[0]} (needs allow=['protected'])"
    if "published" not in allow and (ready := [m["name"] for m in models if m.get("ready")]):
        return f"created the published model {ready[0]} (needs allow=['published'])"
    for model in doomed:
        owner = api.ref_id(model.get("task"))
        if owner and api.is_id(owner) and owner != task["id"] and owner not in leaving:
            return f"would take along model {model['name']}, which belongs to experiment {owner} now (use keep_models=true)"
    return None


def _removable(
    tasks: list[dict[str, Any]], allow: list[Allow], *, resetting: bool
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Apply the rules that need nothing but the experiment itself."""
    candidates, skipped = [], []
    for task in tasks:
        reason = removal_block(task, allow)
        if (
            not reason
            and not resetting
            and task["status"] != "created"
            and "archived" not in (task.get("system_tags") or [])
            and "unarchived" not in allow
        ):
            reason = "is not archived, archive it first (or allow=['unarchived'])"
        if reason:
            skipped.append((task, reason))
        else:
            candidates.append(task)
    return candidates, skipped


def _sort_out(
    tasks: list[dict[str, Any]],
    allow: list[Allow],
    files: Files,
    *,
    keep_models: bool,
    resetting: bool = False,
    approved: dict[str, set[tuple[str, str]]] | None = None,
) -> tuple[_Removal, list[tuple[dict[str, Any], str]]]:
    """Split experiments into removable ones and ones to leave alone.

    approved holds the models, with the address of their file, that the user saw going with each experiment.
    """
    remaining, skipped = _removable(tasks, allow, resetting=resetting)
    models = _output_models(remaining)
    users = _model_users(m["id"] for group in models.values() for m in group)
    children = {} if "published" in allow else _published_children([t["id"] for t in remaining])
    registered = (
        {}
        if files == "keep"
        else _models_at(
            [u for t in remaining for u in _artifact_uris(t)]
            + [m["uri"] for group in models.values() for m in group if m.get("uri")]
        )
    )
    # Leaving one experiment out can make a model of another one stay, so this repeats until nothing changes.
    while True:
        remaining = _users_first(remaining, models, users)
        place = {t["id"]: n for n, t in enumerate(remaining)}
        result = _Removal(tasks=remaining, models=models)
        rejected: list[tuple[dict[str, Any], str]] = []
        ownerless: set[str] = set()
        for position, task in enumerate(remaining):
            listed = _listed_models(task)
            # The server keeps published models, and models that are an input of an experiment that is still there.
            # It takes the owner off a model it keeps, so after that only an output list can still lead to it.
            result.doomed[task["id"]] = [
                m
                for m in ([] if keep_models else models[task["id"]])
                if not m.get("ready")
                and (m["id"] in listed or m["id"] not in ownerless)
                and all(
                    not resetting and place.get(u, len(place)) < position
                    for u in users.get(m["id"], {})
                )
            ]
            ownerless |= {m["id"] for m in models[task["id"]]} - {
                m["id"] for m in result.doomed[task["id"]]
            }
        going = {m["id"] for group in result.doomed.values() for m in group}
        for task in remaining:
            id_ = task["id"]
            doomed = result.doomed[id_]
            uris = [*_artifact_uris(task), *(m["uri"] for m in doomed if m.get("uri"))]
            must_stay = [
                u
                for u in uris
                if _folder_owner(u) != id_
                or any(m["id"] not in going for m in registered.get(u, []))
            ]
            reason = _blocked_by_models(task, models[id_], doomed, place, allow)
            if not reason and id_ in children:
                reason = f"has the published child {children[id_]} (needs allow=['published'])"
            if (
                not reason
                and approved is not None
                and {(m["id"], m.get("uri") or "") for m in doomed} - approved.get(id_, set())
            ):
                reason = "has other models than in the preview"
            # The server leaves addresses alone that are not in shared storage.
            if (
                not reason
                and files == "server"
                and any(u.startswith(REMOTE_STORAGE) for u in must_stay)
            ):
                reason = "has files that must stay, because they were only linked or a model that stays uses them, and the server would delete them (use files='client', which leaves those, or 'keep')"
            if reason:
                rejected.append((task, reason))
                continue
            result.files[id_] = [u for u in uris if u not in must_stay]
            result.linked_files[id_] = must_stay
        if not rejected:
            return result, skipped
        skipped += rejected
        out = {t["id"] for t, _ in rejected}
        remaining = [t for t in remaining if t["id"] not in out]


def _models_left(model_ids: list[str]) -> list[str]:
    """Names of the models that are still in the registry."""
    return sorted(
        m["name"]
        for batch in api.chunks(model_ids)
        for m in api.fetch_all(
            "models.get_all_ex",
            "models",
            len(batch),
            id=batch,
            only_fields=["id", "name"],
            search_hidden=True,
        )
    )


def _removal(
    kind: Literal["delete", "reset"],
    task_ids: list[str] | None,
    criteria: ExperimentFilter | None,
    files: Files,
    allow: list[Allow],
    *,
    keep_models: bool,
) -> dict[str, Any]:
    fields = [*TASK_FIELDS, "execution.artifacts", "models.output"]
    picked, truncated = pick(task_ids, criteria)
    if not picked:
        return {"matched": 0, "next": NOTHING_FOUND_YET if truncated else "Nothing matches."}
    # The server also deletes the files of models it was told to keep, so then the artifact files are deleted from here.
    where: Files = "client" if keep_models and files == "server" else files
    resetting = kind == "reset"
    tasks = api.get_tasks([t["id"] for t in picked], fields)
    plan, skipped = _sort_out(tasks, allow, where, keep_models=keep_models, resetting=resetting)
    chosen = plan.tasks
    approved = {
        id_: {(m["id"], m.get("uri") or "") for m in group} for id_, group in plan.doomed.items()
    }
    ids = [t["id"] for t in chosen]
    files_going, files_staying = plan.files_going(ids), plan.files_staying(ids)
    seen = {t["id"]: (t["status"], t.get("last_update")) for t in chosen}

    def run() -> dict[str, Any]:
        existing = {
            t["id"]
            for t in api.fetch_all(
                "tasks.get_all_ex",
                "tasks",
                len(ids),
                id=ids,
                only_fields=["id"],
                search_hidden=True,
            )
        }
        current = api.get_tasks([i for i in ids if i in existing], fields) if existing else []
        unchanged = [t for t in current if (t["status"], t.get("last_update")) == seen[t["id"]]]
        changed = [(t, "changed since the preview") for t in current if t not in unchanged]
        now, blocked = _sort_out(
            unchanged,
            allow,
            where,
            keep_models=keep_models,
            resetting=resetting,
            approved=approved,
        )
        _, failed = api.batch_call(
            f"tasks.{kind}_many",
            [t["id"] for t in now.tasks],
            delete_output_models=not keep_models,
            delete_external_artifacts=where == "server",
            # force lifts every check of the server at once, so all of them are repeated in _sort_out.
            force=bool(FORCING & set(allow)),
        )
        failed = _settle("tasks", failed, [i for i in ids if resetting and seen[i][0] != "created"])
        not_done = {f["id"] for f in failed}
        done = [t["id"] for t in now.tasks if t["id"] not in not_done]
        # Only what the user saw going may go. A model that disappeared since then can make another file look unused.
        going_now = now.files_going(done) & files_going
        staying_now = (now.files_going(done) | now.files_staying(done)) - going_now
        result: dict[str, Any] = {f"{kind}_count": len(done)}
        try:
            left = _models_left([m["id"] for i in done for m in now.models[i]])
        except ToolError as e:
            left = [f"unknown, asking failed: {e}"]
        if left:
            result["models_kept"] = left
        if failed:
            result["failed"] = failed
        if changed or blocked:
            result["skipped"] = group_skipped(changed + blocked)
        if where == "client" and (at_risk := sorted(now.files_going(not_done))):
            # The server may still finish a call that timed out, and then nothing else knows these addresses.
            result |= _listed("files_of_failed", at_risk)
        return result | _files_result(where, sorted(going_now), staying_now)

    report: dict[str, Any] = {
        f"will_{kind}": len(chosen),
        "sample": [brief(t) for t in chosen[:SAMPLE_SIZE]],
        "artifact_bytes": _artifact_size(chosen),
        "models_deleted": len(going := plan.model_names(deleted=True)),
        "models_that_stay": len(plan.model_names(deleted=False)),
        "skipped": group_skipped(skipped),
    } | _files_note(where, sorted(files_going))
    if going:
        report["models_deleted_sample"] = going[:SAMPLE_SIZE]
    if files_staying and where != "keep":
        report["files_that_stay"] = {
            "count": len(files_staying),
            "why": "only linked, on the disk of one machine, or used by a model that stays",
            "sample": sorted(files_staying)[:SAMPLE_SIZE],
        }
    if truncated:
        report["note"] = (
            f"Only {len(picked)} of the matches are in this plan. Run it again for the rest."
        )
    if not chosen:
        return report | {"next": "Nothing can be removed, see skipped."}
    noun = "experiment" if len(chosen) == 1 else "experiments"
    subject = f'"{chosen[0]["name"]}"' if len(chosen) == 1 else f"{len(chosen)} {noun}"
    lifted = f" including {', '.join(allow)}" if allow else ""
    ending = "permanently" if kind == "delete" else "and lose their results"
    return report | plans.add(f"{kind} {subject}{lifted} {ending}", run, destructive=True)


@mcp.tool(annotations=READ_ONLY, tags={DESTRUCTIVE})
def plan_delete_experiments(
    task_ids: TaskIds = None,
    filter: Filter = None,
    files: Annotated[Files, Field(description=FILES_HELP)] = "server",
    keep_models: Annotated[
        bool, Field(description="Keep the models these experiments produced, with their files.")
    ] = False,
    allow: Annotated[list[Allow] | None, Field(description=ALLOW_HELP)] = None,
) -> dict[str, Any]:
    """Preview deleting experiments for good, with their metrics, logs, artifacts and unpublished models. Changes nothing.

    Left out and listed under skipped: running or queued ones, ones not archived yet, published ones or ones with a published model or child, ones with a protected tag or model, datasets and pipelines. Artifacts that were only linked, and files that a remaining model uses, always stay. With files=server the debug images go too, also ones that were only reported by address. Archiving with organize_experiments is the safer choice when in doubt.
    """
    return _removal(
        "delete", task_ids, filter, files, _check_allow(allow, task_ids), keep_models=keep_models
    )


@mcp.tool(annotations=READ_ONLY, tags={DESTRUCTIVE})
def plan_reset_experiments(
    task_ids: Annotated[list[str], Field(description="Exact experiments.", min_length=1)],
    files: Annotated[Files, Field(description=FILES_HELP)] = "server",
    allow: Annotated[
        list[Literal["protected"]] | None,
        Field(description="Lift the safeguard on protected tags, only when the user asked for it."),
    ] = None,
) -> dict[str, Any]:
    """Preview turning finished experiments back into drafts, which wipes their metrics, logs, artifacts and models. Changes nothing.

    Use it to run the same experiment again under the same id. clone_experiment does nearly the same and keeps the old results. Published experiments are always left out.
    """
    lifted: list[Allow] = ["protected"] if allow else []
    return _removal("reset", task_ids, None, files, lifted, keep_models=False)


@mcp.tool(annotations=READ_ONLY, tags={DESTRUCTIVE})
def plan_delete_artifacts(
    task_id: Annotated[str, Field(description="The experiment.")],
    names: Annotated[
        list[str], Field(description="Artifact names from get_task_artifacts.", min_length=1)
    ],
    files: Annotated[
        Literal["client", "keep"],
        Field(
            description="client: delete the stored files with the credentials in clearml.conf on this machine. keep: only remove the entries from the experiment."
        ),
    ] = "client",
    allow: Annotated[
        list[Literal["published", "protected"]] | None,
        Field(description="Safeguards to lift, only when the user asked for it."),
    ] = None,
) -> dict[str, Any]:
    """Preview deleting some artifacts of one experiment while keeping the experiment. Changes nothing.

    An artifact whose file cannot be deleted stays listed on the experiment, so that its address is not lost. A file that was only linked, or that a registered model uses, stays in storage while the artifact entry goes.
    """
    lifted: list[Allow] = list(allow or [])
    task = api.get_tasks([task_id], [*TASK_FIELDS, "execution.artifacts"])[0]
    if reason := removal_block(task, lifted):
        raise ToolError(f"Experiment {task['name']!r} {reason}")
    outputs = {
        a["key"]: a
        for a in (task.get("execution") or {}).get("artifacts") or []
        if a.get("mode") == "output"
    }
    if missing := [n for n in names if n not in outputs]:
        raise ToolError(
            f"No such artifact: {', '.join(missing)}. It has: {', '.join(outputs) or 'none'}"
        )
    chosen = {n: outputs[n] for n in names}

    def file_stays(uri: str, models: dict[str, list[dict[str, Any]]]) -> str | None:
        if uri in models:
            return f"model {models[uri][0]['name']!r} uses it"
        if (owner := _folder_owner(uri)) != task_id:
            return f"experiment {owner} wrote it" if owner else LINKED
        return None

    def run() -> dict[str, Any]:
        fresh = api.get_tasks([task_id], [*TASK_FIELDS, "execution.artifacts"])[0]
        if reason := removal_block(fresh, lifted):
            raise ToolError(f"Nothing was deleted: the experiment {reason}")
        entries = (fresh.get("execution") or {}).get("artifacts") or []
        # Uploading again under the same name keeps the address, so the content has to match too.
        same = {
            a["key"]
            for a in entries
            if a.get("mode") == "output"
            and a["key"] in chosen
            and all(a.get(k) == chosen[a["key"]].get(k) for k in ("uri", "hash", "timestamp"))
        }
        result: dict[str, Any] = {}
        if files == "client":
            uris = {n: chosen[n]["uri"] for n in same if chosen[n].get("uri")}
            still_used = {a.get("uri") for a in entries if a["key"] not in same}
            models = _models_at(uris.values())
            spared = {u: why for u in uris.values() if (why := file_stays(u, models))}
            result = delete_files(
                sorted({u for u in uris.values() if u not in still_used and u not in spared})
            )
            left = {item["uri"] for item in result["files_left"]}
            same -= {n for n, u in uris.items() if u in left}
            result |= _listed("files_left", result["files_left"])
            if spared:
                result["files_spared"] = [{"uri": u, "why": why} for u, why in spared.items()]
        # tasks.delete_artifacts refuses finished experiments, so the list is written back without the removed ones.
        remaining = [a for a in entries if not (a.get("mode") == "output" and a["key"] in same)]
        if same:
            try:
                api.call("tasks.edit", task=task_id, force=True, execution={"artifacts": remaining})
            except ToolError as e:
                raise ToolError(
                    f"{result.get('files_deleted', 0)} files were deleted, but {', '.join(sorted(same))} could not be taken off the experiment, make a new plan with files='keep': {e}"
                ) from e
        return {"removed": sorted(same), "not_removed": sorted(set(names) - same)} | result

    models = _models_at(a["uri"] for a in chosen.values() if a.get("uri"))
    will_remove = []
    for name, artifact in chosen.items():
        uri = artifact.get("uri")
        row = {
            "name": name,
            "type": artifact.get("type"),
            "bytes": artifact.get("content_size"),
            "uri": uri,
        }
        if files == "client" and uri and (why := file_stays(uri, models)):
            row["file_stays"] = why
        will_remove.append(row)
    report = {"experiment": brief(task), "will_remove": will_remove, "files": files}
    return report | plans.add(
        f'delete {len(chosen)} artifacts of "{task["name"]}" permanently', run, destructive=True
    )


def _creators(models: list[dict[str, Any]], uris: list[str]) -> dict[str, dict[str, Any]]:
    """Experiments that created the models or wrote their files, as far as they still exist."""
    wanted = {api.ref_id(m.get("task")) for m in models} | {_folder_owner(u) for u in uris}
    found: dict[str, dict[str, Any]] = {}
    for batch in api.chunks(sorted(i for i in wanted if i and api.is_id(i))):
        for task in api.fetch_all(
            "tasks.get_all_ex",
            "tasks",
            len(batch),
            id=batch,
            only_fields=["id", "name", "status", "execution.artifacts"],
            search_hidden=True,
        ):
            found[task["id"]] = task
    return found


def _sort_out_models(
    model_ids: list[str], lifted: Iterable[str], files: Files
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Split models into removable ones and ones to leave alone."""
    models = api.fetch_all(
        "models.get_all_ex",
        "models",
        len(model_ids),
        id=model_ids,
        only_fields=[
            "id",
            "name",
            "uri",
            "ready",
            "tags",
            "framework",
            "task",
            "last_update",
        ],
        search_hidden=True,
    )
    users = _model_users(m["id"] for m in models)
    uris = [m["uri"] for m in models if m.get("uri")]
    requested = set(model_ids)
    shared = {
        uri: others[0]["name"]
        for uri, found in _models_at(uris).items()
        if (others := [m for m in found if m["id"] not in requested])
    }
    creators = _creators(models, uris)
    artifacts = {u: t["name"] for t in creators.values() for u in _artifact_uris(t)}
    chosen, skipped = [], []
    for model in models:
        uri = model.get("uri")
        creator = creators.get(api.ref_id(model.get("task")) or "", {})
        if model.get("ready") and "published" not in lifted:
            reason = "is published (needs allow=['published'])"
        elif creator.get("status") == "published" and "published" not in lifted:
            reason = "belongs to a published experiment (needs allow=['published'])"
        elif (tags := protected_by(model)) and "protected" not in lifted:
            reason = f"has the protected tag {', '.join(tags)} (needs allow=['protected'])"
        elif creator.get("status") in ACTIVE:
            reason = f"belongs to experiment {creator['name']!r}, which is still queued or running"
        elif model["id"] in users:
            reason = f"is an input of experiment {next(iter(users[model['id']].values()))!r}"
        elif files == "client" and uri in shared:
            reason = f"shares its file with model {shared[uri]} (use files='keep')"
        elif files == "client" and uri in artifacts:
            reason = (
                f"its file is also an artifact of experiment {artifacts[uri]!r} (use files='keep')"
            )
        else:
            chosen.append(model)
            continue
        skipped.append((model, reason))
    return chosen, skipped


@mcp.tool(annotations=READ_ONLY, tags={DESTRUCTIVE})
def plan_delete_models(
    model_ids: Annotated[
        list[str], Field(description="Models from list_models.", min_length=1, max_length=500)
    ],
    files: Annotated[
        Literal["client", "keep"],
        Field(
            description="client: delete the weights with the credentials in clearml.conf on this machine. keep: only remove the registry entry."
        ),
    ] = "client",
    allow: Annotated[
        list[Literal["published", "protected"]] | None,
        Field(description="Safeguards to lift, only when the user asked for it."),
    ] = None,
) -> dict[str, Any]:
    """Preview deleting models from the registry. Changes nothing.

    Left out: published models and models of a published experiment, models with a protected tag, models that an experiment uses as input, and models whose file another model or an artifact also points at. A file that was only registered, not written by an experiment, stays in storage. ClearML does not know where a model is deployed, so ask before deleting one that may be in use.
    """
    lifted = allow or []

    chosen, skipped = _sort_out_models(model_ids, lifted, files)
    missing = sorted(set(model_ids) - {m["id"] for m in chosen} - {m["id"] for m, _ in skipped})
    seen = {m["id"]: (m.get("uri"), m.get("last_update")) for m in chosen}

    def run() -> dict[str, Any]:
        now, blocked = _sort_out_models(model_ids, lifted, files)
        same = [m for m in now if seen.get(m["id"]) == (m.get("uri"), m.get("last_update"))]
        changed = [
            (m, "changed since the preview") for m in now if m["id"] in seen and m not in same
        ]
        _, failed = api.batch_call(
            "models.delete_many",
            [m["id"] for m in same],
            # Lifts the server's check on models of published experiments. Inputs of other experiments were ruled out above.
            force="published" in lifted,
            # Left out, the server deletes the files too, whatever was asked for here.
            delete_external_artifacts=False,
        )
        failed = _settle("models", failed)
        not_done = {f["id"] for f in failed}
        done = [m for m in same if m["id"] not in not_done]
        result: dict[str, Any] = {
            "deleted": len(done),
            "not_deleted": len(seen) - len(done),
        }
        if left_out := changed + [(m, why) for m, why in blocked if m["id"] in seen]:
            result["skipped"] = group_skipped(left_out)
        if failed:
            result["failed"] = failed
        return result | _files_result(files, [m["uri"] for m in done if m.get("uri")])

    report: dict[str, Any] = {
        "will_delete": len(chosen),
        "sample": [
            {"id": m["id"], "name": m["name"], "framework": m.get("framework"), "uri": m.get("uri")}
            for m in chosen[:SAMPLE_SIZE]
        ],
        "skipped": group_skipped(skipped),
        "files": files,
    }
    linked = [m["uri"] for m in chosen if m.get("uri") and not _folder_owner(m["uri"])]
    if files == "client" and linked:
        report["files_that_stay"] = {
            "count": len(linked),
            "why": LINKED,
            "sample": linked[:SAMPLE_SIZE],
        }
    if missing:
        report["not_found"] = missing
    if not chosen:
        return report | {"next": "Nothing can be deleted, see skipped."}
    subject = f'model "{chosen[0]["name"]}"' if len(chosen) == 1 else f"{len(chosen)} models"
    lifted_text = f" including {', '.join(lifted)}" if lifted else ""
    return report | plans.add(f"delete {subject}{lifted_text} permanently", run, destructive=True)


@mcp.tool(annotations=READ_ONLY, tags={DESTRUCTIVE})
def plan_delete_project(
    project: Annotated[str, Field(description="Name or id.")],
) -> dict[str, Any]:
    """Preview deleting an empty project with its empty subprojects. Changes nothing.

    Refused while it still holds anything, archived experiments and datasets in hidden subprojects included. Move or delete the contents first.
    """
    found = api.resolve_project(project)
    name = found["name"]

    def require_empty() -> None:
        if contents := project_contents(found["id"], name):
            raise ToolError(
                f"Project {name!r} is not empty, it holds {contents}. Move the contents with organize_experiments or remove them first"
            )

    require_empty()

    def run() -> dict[str, Any]:
        require_empty()
        data = api.call("projects.delete", project=found["id"], force=False, delete_contents=False)
        return {"deleted_projects": data.get("deleted"), "name": name}

    return {"will_delete": name} | plans.add(
        f'delete empty project "{name}"', run, destructive=True
    )


def _names_below(name: str) -> list[str]:
    """Names of all subprojects, hidden ones too, relative to the project."""
    found = api.fetch_all(
        "projects.get_all_ex",
        "projects",
        MAX_ROWS,
        name=f"^{re.escape(name)}/",
        only_fields=["id", "name"],
        search_hidden=True,
        order_by=["name"],
    )
    return [p["name"][len(name) + 1 :] for p in found]


@mcp.tool(annotations=READ_ONLY, tags={DESTRUCTIVE})
def plan_merge_projects(
    source: Annotated[str, Field(description="Project to empty and remove, name or id.")],
    destination: Annotated[
        str, Field(description="Existing project that receives everything, name or id.")
    ],
) -> dict[str, Any]:
    """Preview moving everything from one project into another and removing the emptied one. Changes nothing.

    No experiment is lost, but afterwards nothing tells which project an experiment came from.
    """
    src, dst = api.resolve_project(source), api.resolve_project(destination)
    if src["id"] == dst["id"] or dst["name"].startswith(f"{src['name']}/"):
        raise ToolError("The destination must be another project, outside the source")

    def require_mergeable() -> None:
        below, taken = _names_below(src["name"]), _names_below(dst["name"])
        if both := sorted(set(below) & set(taken)):
            raise ToolError(
                f"Both projects have {', '.join(both[:5])} below them, and the server would stop half way. Rename or move the subprojects of one side with update_project first. Projects that both hold datasets or both hold pipelines (.datasets, .pipelines) cannot be merged, move the experiments with organize_experiments instead"
            )
        if deep := [n for n in below if n.count("/") >= MERGE_LEVELS]:
            raise ToolError(
                f"{src['name']}/{deep[0]} lies too deep: the server renames only {MERGE_LEVELS} levels and would leave it below a deleted project. Move the subprojects with update_project first"
            )

    require_mergeable()

    def run() -> dict[str, Any]:
        require_mergeable()
        # The server's merge leaves archived items behind, pointing at a project that no longer exists, so they go first.
        moved = 0
        try:
            for entity in ("tasks", "models"):
                archived = api.fetch_all(
                    f"{entity}.get_all_ex",
                    entity,
                    MAX_ROWS,
                    project=[src["id"]],
                    system_tags=["archived"],
                    only_fields=["id"],
                    search_hidden=True,
                )
                for batch in api.chunks([item["id"] for item in archived]):
                    api.call(f"{entity}.move", ids=batch, project=dst["id"])
                    moved += len(batch)
            data = api.call("projects.merge", project=src["id"], destination_project=dst["id"])
        except ToolError as e:
            raise ToolError(
                f"The merge stopped part way: {moved} archived items were moved to {dst['name']!r}, others may have been, and {src['name']!r} still exists. Compare both with get_project_stats before you go on. {e}"
            ) from e
        return {
            "moved_items": (data.get("moved_entities") or 0) + moved,
            "moved_subprojects": data.get("moved_projects"),
            "into": dst["name"],
            "removed_project": src["name"],
        }

    return {
        "source": src["name"],
        "destination": dst["name"],
        "source_holds": project_contents(src["id"], src["name"]),
    } | plans.add(f'merge project "{src["name"]}" into "{dst["name"]}"', run, destructive=True)


@mcp.tool(annotations=DESTROYS, tags={DESTRUCTIVE})
def apply_destructive_plan(
    plan_id: Annotated[str, Field(description="From the plan_* preview.")],
    confirm: Annotated[
        str,
        Field(
            description="The confirm text of the preview, word for word. The user sees it when asked to approve this call."
        ),
    ],
) -> dict[str, Any]:
    """Carry out a previewed deletion, reset or project merge. Cannot be undone.

    Call it only after the user has seen the preview and agreed to it. Items that changed since the preview are left alone and reported.
    """
    return plans.apply(plan_id, confirm, destructive=True)
