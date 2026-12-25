"""Datasets, artifacts and models: take data in, get results out, manage the model registry."""

import fnmatch
import hashlib
import json
import mimetypes
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any

from clearml import Dataset, StorageManager
from clearml.backend_api import Session
from clearml.storage.util import quote_url
from fastmcp.exceptions import ToolError
from pydantic import Field

from clearml_mcp import api
from clearml_mcp.insight import redact, redact_value
from clearml_mcp.server import CREATES, DESTROYS, READ, READ_ONLY, UPDATES, WRITE, mcp

MIN_NAME = 3
MAX_SCAN = 5000
PREVIEW_CHARS = 4000
STORED_PREVIEW_CHARS = 65536
MAX_LABELS = 50
MAX_USERS = 20
MAX_NAMED = 10
HASH_BLOCK = 1 << 20

HIDDEN = "/.datasets/"
REMOTE = ("http://", "https://", "s3://", "gs://", "azure://")
# The SDK stores what an experiment writes below "<name>.<experiment id>/".
EXPERIMENT_FOLDER = re.compile(r"\.[0-9a-f]{32}/")
EDITABLE = ("created", "queued", "in_progress")
FINISHED = ("completed", "stopped", "failed")
FINAL = ("completed", "published")

SECRET_NAMES = (
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.ppk",
    "*.kdbx",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*clearml*.conf",
    "credentials",
    "credentials.*",
    ".secrets.*",
    "secrets.*",
    ".netrc",
    ".pgpass",
    ".git-credentials",
    ".htpasswd",
    "service-account*.json",
    "service_account*.json",
)
SECRET_FOLDERS = {".ssh", ".aws", ".gnupg", ".kube"}
NOT_SECRET = ("*.pub", "*.py", "*.md", ".env.example", ".env.sample", ".env.template")
TEXT_SUFFIXES = {
    ".txt",
    ".md",
    ".log",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".csv",
    ".tsv",
    ".xml",
    ".html",
    ".toml",
    ".ini",
    ".cfg",
    ".py",
}

Id = Annotated[str, Field(min_length=1)]


# --- local files ---


def _is_secret(path: Path) -> bool:
    # The target is checked too, because a link with a harmless name can point at a key.
    for candidate in (path, path.resolve()):
        name = candidate.name.lower()
        if any(fnmatch.fnmatch(name, pattern) for pattern in NOT_SECRET):
            continue
        if any(fnmatch.fnmatch(name, pattern) for pattern in SECRET_NAMES) or SECRET_FOLDERS & set(
            candidate.parts
        ):
            return True
    return False


def _require_harmless(name: str, uri: str) -> None:
    """Refuse an artifact address on this machine, unless an experiment wrote the file.

    Whoever writes an artifact chooses its address, so it could name any private file here.
    """
    if uri.lower().startswith(REMOTE):
        return
    path = Path(uri.removeprefix("file://"))
    if _is_secret(path):
        raise ToolError(
            f"Refused: artifact {name!r} points at a local file that looks like a secret: {uri}"
        )
    if not EXPERIMENT_FOLDER.search(path.resolve().as_posix()):
        raise ToolError(
            f"Refused: artifact {name!r} points at a file on this machine outside the folder of an experiment: {uri}. The user can open it there if they trust it"
        )


def _some(values: Iterable[str]) -> str:
    listed = list(values)
    more = f" and {len(listed) - MAX_NAMED} more" if len(listed) > MAX_NAMED else ""
    return ", ".join(listed[:MAX_NAMED]) + more


def _local_files(raw: str) -> tuple[Path, list[tuple[Path, str]]]:
    """Return the absolute path and its files as (file, path inside the upload), refusing missing, empty and secret ones."""
    path = Path(raw).expanduser().absolute()
    if path.is_file():
        files = [(path, path.name)]
    elif path.is_dir():
        files = [
            (f, f.relative_to(path).as_posix()) for f in sorted(path.rglob("*")) if f.is_file()
        ]
    else:
        raise ToolError(f"No such file or folder on the machine that runs this MCP server: {path}")
    if not files:
        raise ToolError(f"The folder is empty: {path}")
    secrets = [str(f) for f, _ in files if _is_secret(f)]
    if secrets:
        raise ToolError(
            f"Refused, nothing was uploaded: these look like secrets: {_some(secrets)}. Move them out of the folder, or give the paths to upload without them"
        )
    return path, files


def _size(files: Iterable[tuple[Path, str]]) -> int:
    return sum(f.stat().st_size for f, _ in files)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


# --- storage ---


def _files_server() -> str:
    return Session.get_files_server_host()


def _web_url(path: str) -> str | None:
    try:
        return f"{Session.get_app_server_host().rstrip('/')}/{path}"
    except Exception:
        return None


def _store(local: Path, url: str) -> None:
    """Upload one file and wait for it."""
    try:
        with api.sdk():
            stored = StorageManager.upload_file(local.as_posix(), url, wait_for_upload=True)
    except Exception as e:
        raise ToolError(f"Upload to {url} failed: {e}") from e
    if not stored:
        raise ToolError(
            f"Upload to {url} failed. Check that clearml.conf has access to this storage"
        )


def _local_copy(url: str, name: str, *, extract: bool = False, force: bool = False) -> Path:
    """Return a local copy from the ClearML cache, downloading it when needed."""
    try:
        with api.sdk():
            copy = StorageManager.get_local_copy(
                url, name=name, extract_archive=extract, force_download=force
            )
    except Exception as e:
        raise ToolError(f"Download of {url} failed: {e}") from e
    if not copy:
        raise ToolError(
            f"Download of {url} failed: the file is gone, or this machine has no access to its storage"
        )
    return Path(copy)


def _fetch(artifact: dict[str, Any], *, extract: bool = False) -> tuple[Path, bool]:
    """Return a local copy of an artifact and whether its content matches the recorded hash.

    The cache is keyed by address, so an artifact that was uploaded again under the same name would come back in its old version.
    """
    url, name, expected = artifact.get("uri"), artifact["key"], artifact.get("hash")
    if not url:
        raise ToolError(f"Artifact {name!r} has no file")
    local = _local_copy(url, name)
    matches = not expected or _sha256(local) == expected
    refreshed = False
    if not matches:
        local = _local_copy(url, name, force=True)
        matches, refreshed = _sha256(local) == expected, True
    if not extract:
        return local, matches
    folder = _local_copy(url, name, extract=True)
    if refreshed and folder != local and folder.is_dir():
        shutil.rmtree(folder)
        folder = _local_copy(url, name, extract=True)
    return folder, matches


# --- datasets ---


def _require_final_datasets(ids: Iterable[str]) -> list[dict[str, Any]]:
    """Return dataset versions, refusing any that the SDK would change just by opening it.

    ``Dataset.get`` restarts an aborted version, drops files of an unfinished one, and moves an experiment that is not in a dataset project.
    """
    tasks = api.get_tasks(ids, ["name", "status", "system_tags", "project.name", "runtime"])
    for task in tasks:
        if "dataset" not in (task.get("system_tags") or []):
            raise ToolError(f"{task['id']} is not a dataset. Find dataset ids with list_datasets")
        if task["status"] not in FINAL:
            raise ToolError(
                f"Dataset version {task['id']} is {task['status']}, only a finalized version can be used"
            )
        if HIDDEN not in _project_name(task):
            raise ToolError(
                f"Dataset version {task['id']} is not in a dataset project (old format or moved by hand), open it with the ClearML SDK"
            )
    return tasks


def _project_name(task: dict[str, Any]) -> str:
    return (task.get("project") or {}).get("name") or ""


def _dataset_state(task: dict[str, Any]) -> dict[str, Any] | None:
    """Read the file list and lineage that the SDK stores with every dataset version."""
    artifacts = (task.get("execution") or {}).get("artifacts") or []
    state = next((a for a in artifacts if a["key"] == "state"), None)
    if not state:
        return None
    try:
        return json.loads(_fetch(state)[0].read_text(encoding="utf-8"))
    except ValueError as e:
        raise ToolError(f"The file list of dataset {task['id']} is not readable: {e}") from e


def _direct_parents(task: dict[str, Any]) -> set[str]:
    """Parents of a version according to the structure that the SDK keeps on it."""
    try:
        struct = json.loads(task["configuration"]["Dataset Struct"]["value"])
    except (KeyError, TypeError, ValueError):
        return set()
    own = next((node for node in struct.values() if node.get("job_id") == task["id"]), {})
    return {struct[index]["job_id"] for index in own.get("parents") or [] if index in struct}


def _children(dataset_id: str) -> list[dict[str, Any]]:
    # The server has no lineage query and the SDK's own search looks for a marker that is never stored, so match the id in the structure of every dataset.
    found = api.fetch_all(
        "tasks.get_all_ex",
        "tasks",
        MAX_SCAN,
        system_tags=["dataset"],
        _any_={"pattern": dataset_id, "fields": ["configuration.Dataset Struct.value"]},
        only_fields=["id", "name", "status", "runtime", "configuration"],
        search_hidden=True,
    )
    return [t for t in found if dataset_id in _direct_parents(t)]


def _version(task: dict[str, Any]) -> str | None:
    return (task.get("runtime") or {}).get("version")


def _dataset_row(task: dict[str, Any]) -> dict[str, Any]:
    runtime = task.get("runtime") or {}
    project = task.get("project") or {}
    return {
        "id": task["id"],
        "name": task["name"],
        "project": _project_name(task).partition(HIDDEN)[0],
        "version": runtime.get("version"),
        "status": task["status"],
        "tags": task.get("tags") or [],
        "files": (runtime.get("ds_file_count") or 0) + (runtime.get("ds_link_count") or 0),
        "size_bytes": runtime.get("ds_total_size"),
        "created": task.get("created"),
        "url": _web_url(f"datasets/simple/{project.get('id') or '*'}/experiments/{task['id']}"),
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def list_datasets(
    project: Annotated[
        str | None,
        Field(
            description="Project name or id, its subprojects are included. Leave out for all projects"
        ),
    ] = None,
    name: Annotated[
        str | None, Field(description="Part of the dataset name, upper and lower case are the same")
    ] = None,
    tags: Annotated[
        list[str] | None, Field(description="Only versions that have all of these tags")
    ] = None,
    limit: Annotated[int, Field(ge=1, le=200, description="Most datasets to return")] = 50,
) -> dict[str, Any]:
    """List datasets, one row per dataset with its newest version, newest first.

    The id in a row is a dataset version: give it to get_dataset, download_dataset, or create_dataset as a parent. With `tags` the row is the newest version that has the tags, and newer_versions says how many came after it. Archived versions are left out. Status completed or published means finalized, in_progress means still being filled or abandoned half way.
    """
    query: dict[str, Any] = {}
    if project:
        query |= {"project": [api.resolve_project(project)["id"]], "include_subprojects": True}
    if name:
        query["name"] = f"(?i){re.escape(name)}"
    versions = api.fetch_all(
        "tasks.get_all_ex",
        "tasks",
        MAX_SCAN,
        type=["data_processing"],
        system_tags=["dataset", "-archived"],
        only_fields=["id", "name", "status", "tags", "created", "runtime", "project.name"],
        order_by=["-created"],
        search_hidden=True,
        **query,
    )
    groups: dict[tuple[str | None, str], list[dict[str, Any]]] = {}
    for task in versions:
        groups.setdefault((api.ref_id(task.get("project")), task["name"]), []).append(task)
    wanted = set(tags or [])
    rows = []
    for group in groups.values():
        position = next(
            (i for i, t in enumerate(group) if wanted <= set(t.get("tags") or [])), None
        )
        if position is not None:
            rows.append(
                _dataset_row(group[position]) | {"versions": len(group), "newer_versions": position}
            )
    result: dict[str, Any] = {"datasets": rows[:limit], "total": len(rows)}
    if len(rows) > limit or len(versions) == MAX_SCAN:
        result["cut"] = (
            f"Showing {min(limit, len(rows))} of {len(rows)} datasets from the newest {len(versions)} versions. Narrow with project or name"
        )
    return result


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_dataset(
    dataset_id: Annotated[Id, Field(description="Id of a dataset version, from list_datasets")],
    files_limit: Annotated[int, Field(ge=0, le=1000, description="Most files to list")] = 50,
) -> dict[str, Any]:
    """Describe one dataset version: metadata, parent and child versions, what changed against the parents, and its files.

    A file with changed_here true was added or modified in this version, the others come from a parent. Use it before download_dataset to see the size, and before creating a new version to pick the parent. Child versions need this one: they break when it is deleted.
    """
    task = api.get_task(dataset_id)
    if "dataset" not in (task.get("system_tags") or []):
        raise ToolError(f"{dataset_id} is not a dataset. Find dataset ids with list_datasets")
    project_id = api.ref_id(task.get("project"))
    task["project"] = {
        "id": project_id,
        "name": api.project_names([project_id]).get(project_id or "", ""),
    }
    runtime = task.get("runtime") or {}
    children = _children(dataset_id)
    result = _dataset_row(task) | {
        "description": task.get("comment") or "",
        "compressed_bytes": runtime.get("ds_total_size_compressed"),
        "changes": {
            "added": runtime.get("ds_change_add") or 0,
            "modified": runtime.get("ds_change_modify") or 0,
            "removed": runtime.get("ds_change_remove") or 0,
            "size_bytes": runtime.get("ds_change_size") or 0,
        },
        "children": [
            {"id": t["id"], "name": t["name"], "version": _version(t), "status": t["status"]}
            for t in children[:MAX_USERS]
        ],
        "children_total": len(children),
    }
    state = _dataset_state(task)
    if state is None:
        return result | {
            "parents": [],
            "note": "This version has no file list, it was never filled",
        }
    entries = [
        *(state.get("dataset_file_entries") or []),
        *(state.get("dataset_link_entries") or []),
    ]
    entries.sort(key=lambda e: e["relative_path"])
    listing = [
        {
            "path": e["relative_path"],
            "size_bytes": e.get("size"),
            "changed_here": e.get("parent_dataset_id") == dataset_id,
        }
        for e in entries[:files_limit]
    ]
    result |= {
        "parents": (state.get("dependency_graph") or {}).get(dataset_id) or [],
        "file_list": listing,
    }
    if len(entries) > len(listing):
        result["cut"] = f"Listed {len(listing)} of {len(entries)} files. Raise files_limit for more"
    return result


def _new_dataset(made: list[Dataset], **kwargs: Any) -> Dataset:  # noqa: ANN401
    """Create a dataset, putting it in `made` as soon as it starts, so that a failure half way can still be cleaned up."""

    class _Tracked(Dataset):
        def __init__(self, *args: Any, **init: Any) -> None:  # noqa: ANN401
            # The SDK also builds an instance, with a task, for every parent it reads. Those must never be cleaned up.
            if init.get("task") is None:
                made.append(self)
            super().__init__(*args, **init)

    return _Tracked.create(**kwargs)


def _stop_reporting(dataset: Dataset) -> None:
    """Stop the threads that keep a dataset marked as running for as long as this server lives."""
    pinger = getattr(dataset, "_task_pinger", None)
    if pinger:
        pinger.unregister()
    task = getattr(dataset, "_task", None)
    if task:
        with api.sdk():
            task.close()


def _discard(made: list[Dataset], hidden_project: str, *, project_existed: bool) -> str:
    """Remove a dataset that could not be finished and say what is left."""
    for dataset in made:
        pinger = getattr(dataset, "_task_pinger", None)
        task = getattr(dataset, "_task", None) or getattr(pinger, "_task", None)
        if not task:
            return f"An empty draft may be left in project {hidden_project}, look for it with list_datasets"
        try:
            _stop_reporting(dataset)
            api.call("tasks.delete", task=task.id, force=True)
            project = None if project_existed else api.find_project(hidden_project)
            if project:
                api.call("projects.delete", project=project["id"])
        except Exception as e:
            return f"The half-made version {task.id} could not be removed ({e}), delete it before you try again"
    return "Nothing is left on the server"


@mcp.tool(annotations=CREATES, tags={WRITE})
def create_dataset(
    name: Annotated[
        str,
        Field(
            min_length=MIN_NAME,
            description="Dataset name. The same name in the same project makes a new version of that dataset",
        ),
    ],
    project: Annotated[Id, Field(description="Project name or id")],
    paths: Annotated[
        list[str],
        Field(
            description="Files and folders on the machine that runs this MCP server. ~ works. The files of a folder land at the root of the dataset, without the folder name. May be empty only when merging parents"
        ),
    ],
    parent_ids: Annotated[
        list[str] | None,
        Field(
            description="Dataset versions to start from. Their files are kept, a file with the same path replaces theirs"
        ),
    ] = None,
    version: Annotated[
        str | None, Field(description="Such as 1.2.0. Left out, the newest version is counted up")
    ] = None,
    tags: Annotated[list[str] | None, Field(description="Tags for this version")] = None,
    description: Annotated[
        str | None, Field(description="What the data is and where it came from")
    ] = None,
    output_url: Annotated[
        str | None,
        Field(description="Storage such as s3://bucket/folder. Left out, the ClearML file server"),
    ] = None,
    finalize: Annotated[
        bool,
        Field(
            description="Close the version after the upload. An open version cannot be downloaded or used as a parent, no tool here can finish it, and the server marks it as stopped after a while"
        ),
    ] = True,
    create_project: Annotated[
        bool, Field(description="Create the project when it does not exist")
    ] = False,
) -> dict[str, Any]:
    """Upload local files as a new dataset version and return its id.

    To extend an existing dataset, give its newest version in parent_ids: without a parent the new version holds only the files in `paths`. A finalized version cannot be changed, make a new one instead. Files that look like secrets (.env, keys, clearml.conf, credentials) stop the upload. If the upload fails, the half-made version is removed. Large data takes as long as the upload does.
    """
    if "/" in name:
        raise ToolError("A dataset name cannot contain /, put the folders in `project`")
    parents = list(dict.fromkeys(parent_ids or []))
    if not paths and not parents:
        raise ToolError("Give at least one path to upload")
    sources = [_local_files(raw) for raw in paths]
    files = [entry for _, found in sources for entry in found]
    doubles = [inside for inside, times in Counter(i for _, i in files).items() if times > 1]
    if doubles:
        raise ToolError(
            f"Several files would get the same path in the dataset: {_some(sorted(doubles))}. Give their common parent folder instead"
        )
    if parents:
        _require_final_datasets(parents)
    base = api.resolve_project(project, create=create_project)["name"].partition(HIDDEN)[0]
    hidden = f"{base}{HIDDEN}{name}"
    existing = api.find_project(hidden)
    if existing and version:
        same = api.fetch_all(
            "tasks.get_all_ex",
            "tasks",
            MAX_SCAN,
            project=[existing["id"]],
            system_tags=["dataset"],
            only_fields=["id", "runtime"],
            search_hidden=True,
        )
        taken = next((t["id"] for t in same if _version(t) == version), None)
        if taken:
            raise ToolError(
                f"Version {version} of {name} already exists: {taken}. Choose another version or leave it out"
            )

    made: list[Dataset] = []
    try:
        with api.sdk():
            dataset = _new_dataset(
                made,
                dataset_name=name,
                dataset_project=base,
                dataset_tags=tags,
                parent_datasets=parents,
                dataset_version=version,
                output_uri=output_url,
                description=description,
            )
            for path, _ in sources:
                dataset.add_files(path.as_posix())
            dataset.upload(show_progress=False)
            if finalize:
                dataset.finalize()
    except Exception as e:
        left = _discard(made, hidden, project_existed=bool(existing))
        raise ToolError(f"The dataset was not created: {e}. {left}") from e
    if not finalize:
        _stop_reporting(dataset)

    try:
        task = api.get_tasks(
            [dataset.id], ["name", "status", "tags", "created", "runtime", "project.name"]
        )[0]
    except ToolError as e:
        return {
            "id": dataset.id,
            "name": name,
            "warning": f"The upload is complete, do not repeat it. Only reading the result back failed: {e}",
        }
    runtime = task.get("runtime") or {}
    # Files that a parent already has with the same content are not uploaded again.
    uploaded = [entry for entry in dataset.file_entries if entry.parent_dataset_id == dataset.id]
    result = _dataset_row(task) | {
        "uploaded_files": len(uploaded),
        "uploaded_bytes": sum(entry.size or 0 for entry in uploaded),
        "changes": {
            "added": runtime.get("ds_change_add") or 0,
            "modified": runtime.get("ds_change_modify") or 0,
        },
        "parents": parents,
    }
    if finalize:
        return result | {
            "next": f"In training code: Dataset.get(dataset_id='{dataset.id}').get_local_copy()"
        }
    return result | {
        "next": f"Still open. Finish it in a script: Dataset.get(dataset_id='{dataset.id}').finalize()"
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def download_dataset(
    dataset_id: Annotated[Id, Field(description="Id of a finalized dataset version")],
    files: Annotated[
        list[str] | None,
        Field(
            description="Only these paths, spelled as get_dataset lists them. Neighbours from the same archive may come along"
        ),
    ] = None,
) -> dict[str, Any]:
    """Download a dataset version, with the files of its parents, and return the local folder.

    The folder is in the ClearML cache of the machine that runs this MCP server. Treat it as read only and copy the files before you change them, because the cache is shared and cleaned automatically. Check the size with get_dataset first. Nothing changes on the server.
    """
    _require_final_datasets([dataset_id])
    state = _dataset_state(api.get_task(dataset_id))
    if state is None:
        raise ToolError(f"Dataset {dataset_id} has no file list, there is nothing to download")
    entries = {
        e["relative_path"]: e.get("size") or 0
        for key in ("dataset_file_entries", "dataset_link_entries")
        for e in state.get(key) or []
    }
    unknown = [f for f in files or [] if f not in entries]
    if unknown:
        raise ToolError(f"Not in this dataset: {_some(unknown)}. See the paths with get_dataset")
    _require_final_datasets({dataset_id, *(state.get("dependency_graph") or {})})
    try:
        with api.sdk():
            folder = Dataset.get(dataset_id=dataset_id).get_local_copy(files=files or None)
    except Exception as e:
        raise ToolError(f"Download of dataset {dataset_id} failed: {e}") from e
    wanted = files or list(entries)
    missing = [f for f in wanted if not (Path(folder) / f).exists()]
    if missing:
        raise ToolError(
            f"The download is incomplete, {len(missing)} files are missing in {folder}: {_some(missing)}"
        )
    return {
        "id": dataset_id,
        "path": str(folder),
        "files": len(wanted),
        "size_bytes": sum(entries[f] for f in wanted),
    }


# --- artifacts ---


def _artifact_url(task: dict[str, Any], project: str, name: str, filename: str) -> str:
    """Address of an artifact file, in the folder layout of the SDK so that the experiment keeps its files together."""

    def safe(text: str) -> str:
        return re.sub(r"[^\w.\- ]", "_", text, flags=re.ASCII)

    base = (task.get("output") or {}).get("destination") or _files_server()
    folders = "/".join(safe(part) for part in project.split("/"))[:220]
    folder = safe(name)
    if folder != name:
        # Different names can look the same after cleaning, and would then overwrite each other's file.
        folder = f"{folder}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"
    return f"{base.rstrip('/')}/{folders}/{safe(task['name'])[:90]}.{task['id']}/artifacts/{folder}/{safe(filename)}"


def _require_free_address(task: dict[str, Any], name: str, uri: str) -> None:
    """Refuse to write over a file that another artifact or a registered model points at."""
    for artifact in (task.get("execution") or {}).get("artifacts") or []:
        if artifact.get("uri") == uri and artifact["key"] != name:
            raise ToolError(
                f"The file of artifact {artifact['key']!r} is at the same address. Choose another name"
            )
    models = api.call(
        "models.get_all_ex",
        uri=[uri],
        only_fields=["id", "name"],
        search_hidden=True,
        page=0,
        page_size=1,
    ).get("models")
    if models:
        raise ToolError(
            f"Model {models[0]['name']!r} uses the current file of this artifact, so it cannot be replaced. Choose another name"
        )


def _save_artifact(task: dict[str, Any], artifact: dict[str, Any]) -> None:
    if task["status"] in EDITABLE:
        api.call("tasks.add_or_update_artifacts", task=task["id"], artifacts=[artifact], force=True)
        return
    # A finished experiment only accepts an edit, and that replaces the whole list, so the list is read again just before.
    current = (api.get_task(task["id"]).get("execution") or {}).get("artifacts") or []
    kept = [a for a in current if a["key"] != artifact["key"]]
    api.call("tasks.edit", task=task["id"], execution={"artifacts": [*kept, artifact]}, force=True)


def _inline_file(
    folder: Path, name: str, content: dict[str, Any] | list[Any] | str
) -> tuple[Path, str, str]:
    """Write inline content to a file and return it with the artifact type that lets the SDK read it back as an object."""
    stem = re.sub(r"[^\w.\- ]", "_", name)
    if isinstance(content, str):
        local, kind, text = folder / f"{stem}.txt", "string", content
    else:
        local, kind, text = (
            folder / f"{stem}.json",
            "dict" if isinstance(content, dict) else "JSON",
            json.dumps(content, indent=2, ensure_ascii=False),
        )
    local.write_text(text, encoding="utf-8")
    return local, kind, text


@mcp.tool(annotations=CREATES, tags={WRITE})
def upload_artifact(
    task_id: Annotated[Id, Field(description="Experiment id")],
    name: Annotated[Id, Field(description="Artifact name inside the experiment")],
    path: Annotated[
        str | None,
        Field(
            description="File or folder on the machine that runs this MCP server. ~ works. A folder is uploaded as one zip"
        ),
    ] = None,
    content: Annotated[
        dict[str, Any] | list[Any] | str | None,
        Field(
            description="Instead of a path: JSON or text to store, such as an evaluation summary"
        ),
    ] = None,
    overwrite: Annotated[
        bool, Field(description="Replace an artifact that already has this name")
    ] = False,
) -> dict[str, Any]:
    """Attach a file, a folder, JSON or text to an experiment. Give either `path` or `content`.

    Works on draft, queued, running, completed, stopped and failed experiments, and the status stays the same. A published experiment is frozen and is refused. A dataset is refused too, use create_dataset. Resetting or deleting the experiment also deletes its artifacts. Files that look like secrets (.env, keys, clearml.conf, credentials) are refused. The url in the answer can go to register_model.
    """
    if (path is None) == (content is None):
        raise ToolError("Give either path or content, not both and not neither")
    found = _local_files(path) if path is not None else None
    if content == "" or (found and _size(found[1]) == 0):
        raise ToolError("There is nothing in it: ClearML cannot give an empty file back")
    task = api.get_task(task_id)
    if "dataset" in (task.get("system_tags") or []):
        raise ToolError(
            "This is a dataset, its files cannot be changed like this. Make a new version with create_dataset"
        )
    if task["status"] not in EDITABLE + FINISHED:
        raise ToolError(
            f"The experiment is {task['status']} and cannot be changed. Attach the artifact to another experiment, or clone this one"
        )
    replaced = [a for a in (task.get("execution") or {}).get("artifacts") or [] if a["key"] == name]
    if replaced and not overwrite:
        raise ToolError(
            f"The experiment already has an artifact named {name!r}. Choose another name, or set overwrite=true to replace it"
        )
    project_id = api.ref_id(task.get("project"))
    project = api.project_names([project_id]).get(project_id or "", "unknown")

    with tempfile.TemporaryDirectory() as temp:
        if found is None:
            local, kind, preview = _inline_file(
                Path(temp), name, content if content is not None else ""
            )
            count, total = 1, local.stat().st_size
        else:
            source, files = found
            count, total = len(files), _size(files)
            if source.is_file():
                local, kind, preview = source, "custom", f"{source.name} - {total} bytes"
            else:
                local, kind = Path(temp) / f"{source.name or 'folder'}.zip", "archive"
                with zipfile.ZipFile(
                    local, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False
                ) as archive:
                    for file, inside in files:
                        archive.write(file, inside)
                preview = "\n".join(
                    f"{inside} - {file.stat().st_size} bytes" for file, inside in files
                )
        url = _artifact_url(task, project, name, local.name)
        _require_free_address(task, name, quote_url(url))
        _store(local, url)
        artifact = {
            "key": name,
            "type": kind,
            "mode": "output",
            "uri": quote_url(url),
            "content_size": local.stat().st_size,
            "hash": _sha256(local),
            "timestamp": int(local.stat().st_mtime),
            "type_data": {
                "preview": preview[:STORED_PREVIEW_CHARS],
                "content_type": mimetypes.guess_type(local.name)[0] or "application/octet-stream",
            },
        }
        try:
            _save_artifact(task, artifact)
        except ToolError as e:
            raise ToolError(
                f"The file was uploaded to {artifact['uri']} but the experiment did not accept it: {e}"
            ) from e
    result: dict[str, Any] = {
        "task_id": task_id,
        "name": name,
        "url": artifact["uri"],
        "files": count,
        "size_bytes": total,
        "stored_bytes": artifact["content_size"],
        "status": task["status"],
        "task_url": api.task_url(task_id, project_id),
    }
    if old := [a["uri"] for a in replaced if a.get("uri") and a["uri"] != artifact["uri"]]:
        result["previous_file"] = redact(old[0])
        result["note"] = (
            "The previous file has another address and stays in storage. This experiment no longer points at it"
        )
    return result


def _preview(path: Path, content_type: str) -> str | None:
    """Return the start of a text file, or None when it is not text."""
    textual = content_type.startswith("text/") or content_type in (
        "application/json",
        "application/yaml",
    )
    if path.suffix.lower() == ".gz" or not (textual or path.suffix.lower() in TEXT_SUFFIXES):
        return None
    with path.open("rb") as stream:
        head = stream.read(PREVIEW_CHARS * 4 + 1)
    text = head.decode("utf-8", errors="replace")
    if "\x00" in text:
        return None
    cut = len(text) > PREVIEW_CHARS or path.stat().st_size > len(head)
    return text[:PREVIEW_CHARS] + (f"\n... cut, read the whole file at {path}" if cut else "")


@mcp.tool(annotations=READ_ONLY, tags={READ})
def download_artifact(
    task_id: Annotated[Id, Field(description="Experiment id")],
    name: Annotated[Id, Field(description="Artifact name, from get_task_artifacts")],
) -> dict[str, Any]:
    """Download an artifact and return its local path, with the text itself when it is small JSON or text.

    The file is in the ClearML cache of the machine that runs this MCP server: copy it before you change it. An uploaded folder comes back unzipped. Pickle files are only downloaded, never opened, because loading one runs the code inside it. Nothing changes on the server.
    """
    artifacts = {
        a["key"]: a for a in (api.get_task(task_id).get("execution") or {}).get("artifacts") or []
    }
    artifact = artifacts.get(name)
    if not artifact:
        raise ToolError(
            f"No artifact named {name!r}. This experiment has: {_some(sorted(artifacts)) or 'none'}"
        )
    _require_harmless(name, artifact.get("uri") or "")
    path, matches = _fetch(artifact, extract=artifact.get("type") == "archive")
    result: dict[str, Any] = {
        "task_id": task_id,
        "name": name,
        "type": artifact.get("type"),
        "path": str(path),
        "size_bytes": artifact.get("content_size"),
    }
    if not matches:
        result["warning"] = (
            "The file is not the one that was recorded: it was changed in storage after the upload"
        )
    if path.is_dir():
        inside = sorted(f.relative_to(path).as_posix() for f in path.rglob("*") if f.is_file())
        return result | {"files": len(inside), "file_list": inside[:MAX_LABELS]}
    preview = _preview(path, (artifact.get("type_data") or {}).get("content_type") or "")
    return result | ({"preview": redact(preview)} if preview is not None else {})


# --- models ---


def _get_model(model_id: str) -> dict[str, Any]:
    if not api.is_id(model_id):
        raise ToolError(f"Not a model id: {model_id}. Find ids with list_models")
    return api.call("models.get_by_id", model=model_id)["model"]


def _metadata_items(values: dict[str, str | int | float | bool]) -> dict[str, dict[str, str]]:
    return {
        key: {"key": key, "type": type(value).__name__, "value": str(value)}
        for key, value in values.items()
    }


def _model_view(model: dict[str, Any]) -> dict[str, Any]:
    project_id = api.ref_id(model.get("project"))
    return {
        "id": model["id"],
        "name": model["name"],
        "project": api.project_names([project_id]).get(project_id or ""),
        "framework": model.get("framework") or None,
        "uri": redact(model.get("uri") or "") or None,
        "published": bool(model.get("ready")),
        "archived": "archived" in (model.get("system_tags") or []),
        "tags": model.get("tags") or [],
        "comment": redact(model.get("comment") or ""),
        "metadata": {
            key: redact_value(key, str(item.get("value")))
            for key, item in (model.get("metadata") or {}).items()
        },
        "url": _web_url(f"projects/{project_id or '*'}/models/{model['id']}/general"),
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def get_model(
    model_id: Annotated[Id, Field(description="Model id, from list_models or get_model_info")],
) -> dict[str, Any]:
    """Describe one model of the registry: file address, project, framework, labels, tags, metadata, the experiment that made it and the experiments that use it as input.

    Check used_by before you change or remove a model. Published means final: it cannot be unpublished.
    """
    model = _get_model(model_id)
    creator_id = api.ref_id(model.get("task"))
    creator = None
    if creator_id:
        found = (
            api.call(
                "tasks.get_all_ex",
                id=[creator_id],
                only_fields=["id", "name", "status", "project"],
                search_hidden=True,
            ).get("tasks")
            or []
        )
        # The experiment can be deleted while its model stays.
        creator = (
            {
                "id": creator_id,
                "name": found[0]["name"],
                "status": found[0]["status"],
                "url": api.task_url(creator_id, api.ref_id(found[0].get("project"))),
            }
            if found
            else {"id": creator_id, "deleted": True}
        )
    users = api.fetch_all(
        "tasks.get_all_ex",
        "tasks",
        MAX_SCAN,
        only_fields=["id", "name", "status"],
        search_hidden=True,
        **{"models.input.model": [model_id]},
    )
    labels = model.get("labels") or {}
    return _model_view(model) | {
        "created": model.get("created"),
        "labels": dict(list(labels.items())[:MAX_LABELS]),
        "labels_total": len(labels),
        "created_by": creator,
        "used_by": [
            {"id": t["id"], "name": t["name"], "status": t["status"]} for t in users[:MAX_USERS]
        ],
        "used_by_total": len(users),
    }


def _link_output(task: dict[str, Any], model_id: str, name: str) -> None:
    if task["status"] in EDITABLE:
        api.call(
            "tasks.add_or_update_model", task=task["id"], model=model_id, name=name, type="output"
        )
        return
    # A finished experiment only accepts an edit, and that replaces both lists.
    models = api.get_task(task["id"]).get("models") or {}
    api.call(
        "tasks.edit",
        task=task["id"],
        models={
            "input": models.get("input") or [],
            "output": [*(models.get("output") or []), {"name": name, "model": model_id}],
        },
        force=True,
    )


@mcp.tool(annotations=CREATES, tags={WRITE})
def register_model(
    name: Annotated[str, Field(min_length=MIN_NAME, description="Model name")],
    uri: Annotated[
        Id,
        Field(
            description="Address of the weights, such as s3://bucket/best.pt or the url from upload_artifact. Not a local path"
        ),
    ],
    project: Annotated[
        str | None, Field(description="Project name or id. Left out, the project of task_id")
    ] = None,
    task_id: Annotated[
        str | None,
        Field(description="Experiment that made the model. The model shows up as its output"),
    ] = None,
    framework: Annotated[str | None, Field(description="Such as PyTorch, TensorFlow, ONNX")] = None,
    tags: Annotated[list[str] | None, Field(description="Tags")] = None,
    comment: Annotated[
        str | None, Field(description="What the model is and how good it is")
    ] = None,
    labels: Annotated[
        dict[str, int] | None, Field(description="Class name to class number")
    ] = None,
    metadata: Annotated[
        dict[str, str | int | float | bool] | None,
        Field(description="Facts to keep with the model, such as its score"),
    ] = None,
) -> dict[str, Any]:
    """Add a model file that is already in storage to the model registry. The file itself is not uploaded, moved or checked.

    For weights on this machine: upload them first with upload_artifact and give the url it returns. That file belongs to the experiment, so it is gone when the experiment is reset or deleted. The model starts unpublished, publish_models makes it final. An address that is already in the registry is refused here, so that two models never share one file.
    """
    if not re.match(r"^[a-z][a-z0-9+.\-]*://", uri, flags=re.IGNORECASE):
        raise ToolError(
            "uri must be an address such as s3://, gs://, azure:// or http://. Upload a local file with upload_artifact first and give the url it returns"
        )
    if not project and not task_id:
        raise ToolError("Give a project, or the task_id of the experiment that made the model")
    task = api.get_task(task_id) if task_id else None
    if task and task["status"] not in EDITABLE + FINISHED:
        raise ToolError(
            f"The experiment is {task['status']} and cannot get a new model. Leave task_id out and name it in the comment"
        )
    if task and any(m.get("name") == name for m in (task.get("models") or {}).get("output") or []):
        raise ToolError(
            f"The experiment already has an output model named {name!r}. Choose another name"
        )
    known = api.call("models.get_all_ex", uri=[uri], only_fields=["id", "name"]).get("models") or []
    if known:
        raise ToolError(
            f"This address is already registered as {known[0]['name']!r} ({known[0]['id']}). Change that one with update_model"
        )
    project_id = (
        api.resolve_project(project)["id"]
        if project
        else api.ref_id(task.get("project"))
        if task
        else None
    )

    # ready: the server publishes a new model unless it is told not to.
    optional = {
        "project": project_id,
        "task": task_id,
        "framework": framework,
        "tags": tags,
        "comment": comment,
        "labels": labels,
        "metadata": _metadata_items(metadata or {}),
    }
    model_id = api.call(
        "models.create", name=name, uri=uri, ready=False, **{k: v for k, v in optional.items() if v}
    )["id"]
    if task:
        try:
            _link_output(task, model_id, name)
        except ToolError as e:
            raise ToolError(
                f"Model {model_id} is registered, but the experiment does not list it as output: {e}"
            ) from e
    return _model_view(_get_model(model_id)) | {"task_id": task_id}


@mcp.tool(annotations=UPDATES, tags={WRITE})
def update_model(
    model_id: Annotated[Id, Field(description="Model id")],
    name: Annotated[str | None, Field(min_length=MIN_NAME, description="New name")] = None,
    comment: Annotated[str | None, Field(description="New comment, replaces the old one")] = None,
    add_tags: Annotated[list[str] | None, Field(description="Tags to add")] = None,
    remove_tags: Annotated[list[str] | None, Field(description="Tags to remove")] = None,
    set_metadata: Annotated[
        dict[str, str | int | float | bool] | None,
        Field(description="Metadata to add or change, the other keys stay"),
    ] = None,
    remove_metadata: Annotated[
        list[str] | None, Field(description="Metadata keys to remove")
    ] = None,
) -> dict[str, Any]:
    """Rename a model, change its comment, or add and remove tags and metadata. Works on published models too.

    Only what you give changes. Tags such as production protect a model from deletion here, and code can look a model up by tag, so removing one can have effects elsewhere. To mark one model as the current one, add the tag here and remove it from the previous model.
    """
    fields = {
        key: value for key, value in (("name", name), ("comment", comment)) if value is not None
    }
    if not (fields or add_tags or remove_tags or set_metadata or remove_metadata):
        raise ToolError("Nothing to change: give a name, comment, tags or metadata")
    for label, first, second in (
        ("tag", add_tags, remove_tags),
        ("metadata key", set_metadata, remove_metadata),
    ):
        both = set(first or ()) & set(second or ())
        if both:
            raise ToolError(f"The same {label} is both set and removed: {_some(sorted(both))}")
    model = _get_model(model_id)
    unknown = set(remove_metadata or []) - set(model.get("metadata") or {})
    if unknown:
        raise ToolError(
            f"The model has no metadata named {_some(sorted(unknown))}. It has: {_some(sorted(model.get('metadata') or {})) or 'none'}"
        )
    if fields:
        api.call("models.edit", model=model_id, **fields)
    if add_tags or remove_tags:
        api.call(
            "models.update_tags",
            ids=[model_id],
            add_tags=add_tags or [],
            remove_tags=remove_tags or [],
        )
    if set_metadata:
        api.call(
            "models.add_or_update_metadata",
            model=model_id,
            metadata=list(_metadata_items(set_metadata).values()),
        )
    if remove_metadata:
        api.call("models.delete_metadata", model=model_id, keys=remove_metadata)
    return _model_view(_get_model(model_id))


@mcp.tool(annotations=DESTROYS, tags={WRITE})
def publish_models(
    model_ids: Annotated[list[str], Field(min_length=1, description="Model ids")],
    publish_creating_tasks: Annotated[
        bool,
        Field(description="Also publish the experiments that made the models, which freezes them"),
    ] = False,
) -> dict[str, Any]:
    """Mark models as final. This cannot be undone, so do it only when the user asked for it.

    By default only the models change. With publish_creating_tasks=true the experiments that made them are published too: a published experiment cannot be edited, reset or run again. That fails for an experiment that is still a draft, queued or running, and then its model is not published either.
    """
    ids = list(dict.fromkeys(model_ids))
    malformed = [i for i in ids if not api.is_id(i)]
    if malformed:
        raise ToolError(f"Not a model id: {_some(malformed)}. Find ids with list_models")
    # The API document calls this field publish_tasks, but the server reads publish_task and publishes the experiment when it is missing.
    succeeded, failed = api.batch_call(
        "models.publish_many", ids, publish_task=publish_creating_tasks
    )
    if not succeeded:
        raise ToolError(
            "No model was published. "
            + "; ".join(f"{f['id']}: {f['error']}" for f in failed[:MAX_NAMED])
        )
    return {
        "published": [s["id"] for s in succeeded],
        "published_tasks": [
            s["published_task"]["id"] for s in succeeded if s.get("published_task")
        ],
        "failed": failed,
    }
