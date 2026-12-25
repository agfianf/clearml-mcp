"""Tools that create, change, launch and stop experiments, templates, sweeps and pipelines."""

import ast
import difflib
import itertools
import json
import math
import re
import uuid
from collections.abc import Iterable, Mapping
from typing import Annotated, Any, Literal

from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from clearml_mcp import api
from clearml_mcp.insight import MASK, redact_value
from clearml_mcp.server import (
    CREATES,
    DESTROYS,
    READ,
    READ_ONLY,
    UPDATES,
    WRITE,
    mcp,
    protected_tags,
)

TEMPLATE_TAG = "template"
SWEEP_PREFIX = "sweep:"
DRAFT = "created"
QUEUED = "queued"
RUNNING = "in_progress"
LAUNCHABLE = (DRAFT, "stopped", "failed")
PUBLISHABLE = ("stopped", "failed", "completed", "closed")
MIN_NAME = 3
MAX_SWEEP = 50
MAX_LISTED = 50
MAX_PARAMETERS_SHOWN = 20
MAX_VALUE_SHOWN = 60
MAX_SUGGESTIONS = 5

TaskType = Literal[
    "training",
    "testing",
    "inference",
    "data_processing",
    "application",
    "monitor",
    "controller",
    "optimizer",
    "service",
    "qc",
    "custom",
]
HyperParams = dict[str, dict[str, dict[str, Any]]]

SourceId = Annotated[str, Field(description="Id of the experiment to copy.")]
Name = Annotated[str, Field(description="Name of the new experiment, at least 3 characters.")]
Project = Annotated[
    str | None,
    Field(
        description="Name or id of an existing project. Default: the project of the experiment it is copied from."
    ),
]
Parameters = Annotated[
    dict[str, Any] | None,
    Field(
        description='Hyperparameters to change, as {"Section/name": value}, for example {"Args/lr": 0.01}. A bare name works when only one section has it. The rest keep their value.'
    ),
]
AllowNew = Annotated[
    bool,
    Field(
        description="Accept parameters that the experiment does not have yet. Leave false to catch typos."
    ),
]
Tags = Annotated[
    list[str] | None, Field(description="Tags to add to those copied from the source.")
]
Comment = Annotated[
    str | None, Field(description="Description: why this experiment exists or what differs.")
]
Queue = Annotated[
    str | None,
    Field(
        description="Name or id of the queue to run it in at once. Leave empty to get a draft. Queueing uses real compute."
    ),
]
Branch = Annotated[
    str | None,
    Field(
        description="Git branch. Without commit, the pinned commit is cleared and the latest commit of the branch runs."
    ),
]
Commit = Annotated[str | None, Field(description="Git commit id to pin.")]
DropChanges = Annotated[
    bool | None,
    Field(
        description="What to do with the uncommitted changes (git diff) stored with the source: true leaves them out, false applies them on top. Needed when you choose another branch or commit and there are any."
    ),
]
DockerImage = Annotated[str | None, Field(description="Docker image to run in.")]
DockerArguments = Annotated[
    str | None, Field(description="Arguments for docker run, for example --ipc=host.")
]
DockerSetup = Annotated[
    str | None, Field(description="Shell script to run in the container before the experiment.")
]
Requirements = Annotated[
    list[str] | None,
    Field(
        description="Python packages as in requirements.txt, one per item. Replaces the whole list. clearml is added when missing."
    ),
]
TaskIds = Annotated[list[str], Field(description="Ids of the experiments.", min_length=1)]


# --- hyperparameters ---

_CUT_MARK = re.compile(r"\.\.\. cut, \d+ more characters")
# The mask where a value stands, not a banner such as "*** WARNING ***".
_MASKED = re.compile(
    r"[:=][ \t]*[\"'\[]?\*\*\*(?!\*)|--[\w\-]+ [\"']?\*\*\*(?!\*)|://\*\*\*@|(?:bearer|basic|token) \*\*\*",
    re.IGNORECASE,
)


def _text(value: Any) -> str:  # noqa: ANN401
    """Store a value the way the SDK does, so that the experiment reads it back with the right type."""
    if value is None:
        return ""
    return json.dumps(value) if isinstance(value, (list, tuple, dict)) else str(value)


def _refuse_shortened(name: str, new: str, old: str = "") -> None:
    """Refuse text that was copied from the output of a tool, where secrets are masked and long text is cut."""
    # Line by line, because the real text may have a *** of its own somewhere else.
    known = set(old.splitlines())
    added = [line for line in new.splitlines() if MASK in line and line not in known]
    masked = bool(added) and (
        new == MASK or any(map(_MASKED.search, added)) or redact_value(name, old) != old
    )
    if masked or (_CUT_MARK.search(new) and not _CUT_MARK.search(old)):
        raise ToolError(
            f"The new value of {name!r} contains {MASK} or a 'cut' mark, which stand for something these tools left out. Storing it would destroy the real value. Leave it out to keep what is there, or for a configuration object change one part with configuration_edits"
        )


def _check_type(key: str, item: dict[str, Any], text: str) -> None:
    """Refuse a value that the code would ignore: the SDK keeps the default when it cannot convert a value."""
    # In Args the type says little: argparse converts lists and numbers by its own rules, and fails with a clear message.
    if item.get("type") != "int" or not text or key.startswith("Args/"):
        return
    try:
        int(text)
    except ValueError:
        raise ToolError(
            f"{key} is a whole number in the code, so {text!r} would be ignored or stop the run. If it should take fractions, change its default in the code first, for example from 0 to 0.0"
        ) from None


def _bare(key: str) -> str:
    return key.split("/", 1)[-1]


def _short(value: Any) -> str:  # noqa: ANN401
    text = _text(value)
    missing = len(text) - MAX_VALUE_SHOWN
    return f"{text[:MAX_VALUE_SHOWN]}... cut, {missing} more characters" if missing > 0 else text


def _keys(params: HyperParams) -> list[str]:
    return [f"{section}/{name}" for section, items in params.items() for name in items]


def _suggest(key: str, known: list[str]) -> str:
    """Say which known parameters look like the unknown one."""
    if not known:
        return "The experiment has no parameters."
    names = difflib.get_close_matches(_bare(key), {_bare(k) for k in known})
    close = [*(k for k in known if _bare(k) in names), *difflib.get_close_matches(key, known)]
    if close:
        return f"Did you mean: {', '.join(list(dict.fromkeys(close))[:MAX_SUGGESTIONS])}?"
    more = (
        f" and {len(known) - MAX_PARAMETERS_SHOWN} more"
        if len(known) > MAX_PARAMETERS_SHOWN
        else ""
    )
    return f"It has: {', '.join(known[:MAX_PARAMETERS_SHOWN])}{more}."


def _resolve_key(key: str, known: list[str], *, allow_new: bool) -> str:
    """Return the full "Section/name" of a parameter, refusing one that does not exist."""
    if key in known:
        return key
    same_name = [k for k in known if _bare(k) == key]
    if len(same_name) == 1:
        return same_name[0]
    if same_name:
        raise ToolError(
            f"Parameter {key!r} is in several sections, use one of: {', '.join(same_name)}"
        )
    section, _, name = key.partition("/")
    if not allow_new:
        raise ToolError(
            f"No parameter {key!r}. {_suggest(key, known)} If it is really new, add it with allow_new_parameters=true in clone_experiment or update_experiment."
        )
    if not (section and name):
        raise ToolError(
            f"Write the new parameter {key!r} as Section/name: Args for argparse, General for task.connect of a dict"
        )
    return key


def _merge(
    params: HyperParams, changes: Mapping[str, Any] | None, *, allow_new: bool
) -> HyperParams:
    """Return a copy with new values, keeping the type and description of the existing parameters."""
    merged = {section: dict(items) for section, items in params.items()}
    known = _keys(params)
    seen: set[str] = set()
    for key, value in (changes or {}).items():
        full = _resolve_key(key, known, allow_new=allow_new)
        if full in seen:
            raise ToolError(f"Parameter {full!r} is given twice")
        seen.add(full)
        section, name = full.split("/", 1)
        items = merged.setdefault(section, {})
        new = {} if name in items or value is None else {"type": type(value).__name__}
        text, before = _text(value), items.get(name, {})
        _refuse_shortened(full, text, str(before.get("value") or ""))
        _check_type(full, before, text)
        items[name] = {
            **new,
            **items.get(name, {}),
            "section": section,
            "name": name,
            "value": text,
        }
    return merged


def _preview(params: HyperParams, sections: Iterable[str] | None = None) -> dict[str, Any]:
    """Show the parameters briefly, saying how many were left out."""
    shown = {s: params.get(s) or {} for s in sections} if sections else params
    values = [
        (f"{s}/{n}", _short(redact_value(f"{s}/{n}", str(item.get("value") or ""))))
        for s, items in shown.items()
        for n, item in items.items()
    ]
    result: dict[str, Any] = {"parameters": dict(values[:MAX_PARAMETERS_SHOWN])}
    if len(values) > MAX_PARAMETERS_SHOWN:
        result["parameters_not_shown"] = len(values) - MAX_PARAMETERS_SHOWN
    return result


# --- code and container ---


def _pip(requirements: list[str]) -> dict[str, str]:
    """Build script.requirements, adding clearml because the agent cannot report without it."""
    lines = [line.strip() for line in requirements if line.strip()]
    if not any(
        re.split(r"[#;@=~<>!\[\s]", line, maxsplit=1)[0].lower() == "clearml" for line in lines
    ):
        lines.append("clearml")
    return {"pip": "\n".join(lines)}


def _with_task_init(script: str) -> tuple[str, bool]:
    """Add the Task.init call when the script has none, after its docstring and __future__ imports."""
    try:
        body = ast.parse(script).body
    except SyntaxError as e:
        raise ToolError(f"The script is not valid Python, line {e.lineno}: {e.msg}") from e
    if not body:
        raise ToolError("The script is empty")
    if "Task.init" in script:
        return script, False
    line = 0
    for index, node in enumerate(body):
        docstring = (
            index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        )
        if not docstring and not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            break
        line = node.end_lineno or line
    lines = script.splitlines()
    init = ["from clearml import Task", '(__name__ != "__main__") or Task.init()', ""]
    return "\n".join([*lines[:line], *init, *lines[line:], ""]), True


def _code(
    script: dict[str, Any],
    *,
    branch: str | None = None,
    commit: str | None = None,
    requirements: list[str] | None = None,
    drop_changes: bool | None = None,
) -> dict[str, Any]:
    """Return the script fields to change."""
    changes: dict[str, Any] = {}
    in_git = bool(script.get("repository"))
    if (branch or commit or drop_changes) and not in_git:
        raise ToolError(
            "This experiment runs an inline script, not a git repository, so it has no branch, commit or uncommitted changes. Create one with create_experiment to use other code."
        )
    if branch or commit:
        # The agent uses the tag before the branch or commit, so an old tag would win over the change.
        changes |= {"version_num": commit or "", "tag": ""}
        if branch:
            changes["branch"] = branch
    if drop_changes:
        changes["diff"] = ""
    elif drop_changes is None and (branch or commit) and script.get("diff"):
        raise ToolError(
            "The source has uncommitted changes (see get_task_setup with include_diff=true), made on its old commit. Say what to do with them: drop_uncommitted_changes=true runs the new code as it is in git, false applies them on top of it"
        )
    if requirements is not None:
        changes["requirements"] = _pip(requirements)
    return changes


def _container(
    current: dict[str, Any] | None,
    image: str | None,
    arguments: str | None = None,
    setup: str | None = None,
) -> dict[str, Any] | None:
    """Merge container changes into the current one, because the server replaces it whole. None means no change."""
    given = {"image": image, "arguments": arguments, "setup_shell_script": setup}
    changes = {k: v for k, v in given.items() if v is not None}
    for field, value in changes.items():
        _refuse_shortened(field, value, str((current or {}).get(field) or ""))
    return {**(current or {}), **changes} if changes else None


# --- creating and queueing ---


def _check_name(name: str) -> str:
    if len(name.strip()) < MIN_NAME:
        raise ToolError(f"The name {name!r} is too short, use at least {MIN_NAME} characters")
    return name.strip()


def _inherited_tags(source: dict[str, Any], extra: Iterable[str] = ()) -> list[str]:
    """Tags for a copy: a protected, template or sweep tag tells something about the source only."""
    dropped = protected_tags() | {TEMPLATE_TAG}
    kept = [
        t
        for t in source.get("tags") or []
        if t.lower() not in dropped and not t.startswith(SWEEP_PREFIX)
    ]
    return list(dict.fromkeys([*kept, *extra]))


def _is_template(task: dict[str, Any]) -> bool:
    return TEMPLATE_TAG in [t.lower() for t in task.get("tags") or []]


def _get_source(task_id: str) -> dict[str, Any]:
    """Fetch the experiment to copy, refusing objects that only look like experiments."""
    source = api.get_task(task_id)
    system_tags = source.get("system_tags") or []
    if "pipeline" in system_tags:
        raise ToolError(f"{task_id} is a pipeline run, start it again with run_pipeline")
    if "dataset" in system_tags:
        raise ToolError(f"{task_id} is a dataset version, not an experiment")
    return source


def _target_project(name_or_id: str | None, source: dict[str, Any]) -> str | None:
    """Return the id of the given project, by default that of the source."""
    return (
        api.resolve_project(name_or_id)["id"] if name_or_id else api.ref_id(source.get("project"))
    )


def _clone(source: dict[str, Any], *, name: str, tags: list[str], **changes: Any) -> str:  # noqa: ANN401
    """Clone on the server and return the new id. Changes that are None are taken from the source."""
    given = {f"new_task_{k}" if k != "script_overrides" else k: v for k, v in changes.items() if v}
    # The parent is set because the server otherwise copies it, which would make the copy of a pipeline step a step of that pipeline.
    new_id = api.call(
        "tasks.clone",
        task=source["id"],
        new_task_name=name,
        new_task_parent=source["id"],
        new_task_tags=tags,
        **given,
    )["id"]
    if source.get("tags") and not tags:
        # The server takes an empty list as "copy the tags of the source".
        try:
            api.call("tasks.update", task=new_id, tags=[])
        except ToolError as e:
            raise ToolError(f"Created {new_id} but it still has the tags of the source: {e}") from e
    return new_id


def _enqueue(ids: list[str], queue: dict[str, Any], *, created: bool = False) -> dict[str, Any]:
    """Queue experiments, failing when none could be queued and warning when no worker will pick them up."""
    queued, failed = api.batch_call("tasks.enqueue_many", ids, queue=queue["id"])
    if not queued:
        reasons = "; ".join(sorted({f["error"] for f in failed})) or "no reason given"
        prefix = (
            f"Created as draft but not queued: {', '.join(ids)}. "
            if created
            else "Nothing was queued. "
        )
        raise ToolError(f"{prefix}The server said: {reasons}")
    result: dict[str, Any] = {
        "queue": queue["name"],
        "queued": len(queued),
        "queue_watched": bool(queue.get("workers")),
    }
    if not queue.get("workers"):
        result["warning"] = (
            f"NO WORKER LISTENS to the queue {queue['name']!r}: nothing will run until an agent or autoscaler does. Tell the user, or take it back with stop_experiments."
        )
    if failed:
        result["failed"] = failed
    return result


def _created(
    task_id: str,
    name: str,
    project_id: str | None,
    *,
    queue: dict[str, Any] | None,
    warnings: list[str] | None = None,
    **details: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Queue the new experiment when asked and describe it."""
    launch = _enqueue([task_id], queue, created=True) if queue else None
    result: dict[str, Any] = {
        "id": task_id,
        "name": name,
        "status": QUEUED if launch else DRAFT,
        "url": api.task_url(task_id, project_id),
        **details,
    }
    if warnings:
        result["warnings"] = warnings
    if launch:
        result["launch"] = launch
    else:
        result["next_step"] = (
            "This is a draft. Start it with run_experiments, change it with update_experiment."
        )
    return result


@mcp.tool(annotations=CREATES, tags={WRITE})
def create_experiment(
    name: Name,
    project: Annotated[str, Field(description="Name or id of the project.")],
    repository: Annotated[
        str | None, Field(description="Git URL. Needs entry_point. Not together with script.")
    ] = None,
    entry_point: Annotated[
        str | None,
        Field(description="File to run, relative to working_dir, or '-m package.module'."),
    ] = None,
    branch: Annotated[str | None, Field(description="Default: the default branch.")] = None,
    commit: Commit = None,
    working_dir: Annotated[str, Field(description="Folder in the repository to run from.")] = ".",
    script: Annotated[
        str | None, Field(description="Complete Python source to run, instead of a repository.")
    ] = None,
    requirements: Requirements = None,
    docker_image: DockerImage = None,
    docker_arguments: DockerArguments = None,
    docker_setup_script: DockerSetup = None,
    parameters: Annotated[
        dict[str, Any] | None,
        Field(
            description='Hyperparameters as {"Section/name": value}. The section must be the one the code uses: Args for argparse, General for task.connect of a dict.'
        ),
    ] = None,
    configuration: Annotated[
        dict[str, str] | None, Field(description="Configuration objects as {name: text}.")
    ] = None,
    task_type: Annotated[TaskType, Field(description="Kind of work.")] = "training",
    tags: Annotated[list[str] | None, Field(description="Tags.")] = None,
    comment: Comment = None,
    queue: Queue = None,
    create_missing_project: Annotated[
        bool, Field(description="Create the project when it does not exist.")
    ] = False,
) -> dict[str, Any]:
    """Create an experiment from a git repository or from an inline Python script.

    To vary something that already ran, use clone_experiment: it keeps the code, packages and container that are known to work.

    With repository, give entry_point too. The agent installs the requirements.txt of the repository unless you give requirements, and the code must call Task.init itself or nothing is reported. Only pushed commits can run.

    With script, list every package it imports in requirements: the agent installs only those. A Task.init call is added when the script has none. The script cannot import other local files.

    The result is a draft unless you name a queue.
    """
    if bool(repository) == bool(script):
        raise ToolError("Give either repository with entry_point, or script")
    if repository and not entry_point:
        raise ToolError("repository needs entry_point, the file to run")
    if script and (entry_point or branch or commit or working_dir != "."):
        raise ToolError(
            "entry_point, working_dir, branch and commit belong to a repository, not to an inline script"
        )
    name = _check_name(name)
    for key, text in (configuration or {}).items():
        _refuse_shortened(key, text)
    warnings: list[str] = []
    if script:
        code, added = _with_task_init(script)
        if added:
            warnings.append(
                "Added a Task.init call at the top of the script, so that it reports to ClearML"
            )
        source: dict[str, Any] = {
            "repository": "",
            "entry_point": "script.py",
            "working_dir": ".",
            "diff": code,
        }
        source["requirements"] = _pip(requirements or [])
    else:
        source = {
            "repository": repository,
            "entry_point": entry_point,
            "working_dir": working_dir,
            "diff": "",
        }
        source.update({k: v for k, v in {"branch": branch, "version_num": commit}.items() if v})
        if requirements:
            source["requirements"] = _pip(requirements)
        if (entry_point or "").lower().endswith(".sh"):
            source["binary"] = "/bin/bash"
    payload: dict[str, Any] = {
        "hyperparams": _merge({}, parameters, allow_new=True),
        "configuration": {k: {"name": k, "value": v} for k, v in (configuration or {}).items()},
        "container": _container(None, docker_image, docker_arguments, docker_setup_script),
        "tags": tags,
        "comment": comment,
    }
    target_queue = api.resolve_queue(queue) if queue else None
    target = api.resolve_project(project, create=create_missing_project)
    task_id = api.call(
        "tasks.create",
        name=name,
        type=task_type,
        project=target["id"],
        script=source,
        **{k: v for k, v in payload.items() if v},
    )["id"]
    return _created(
        task_id, name, target["id"], queue=target_queue, warnings=warnings, project=target["name"]
    )


@mcp.tool(annotations=CREATES, tags={WRITE})
def clone_experiment(
    source_task_id: SourceId,
    name: Name,
    project: Project = None,
    parameters: Parameters = None,
    allow_new_parameters: AllowNew = False,
    tags: Tags = None,
    comment: Comment = None,
    branch: Branch = None,
    commit: Commit = None,
    drop_uncommitted_changes: DropChanges = None,
    docker_image: DockerImage = None,
    requirements: Requirements = None,
    queue: Queue = None,
) -> dict[str, Any]:
    """Copy an experiment with some changes: the normal way to try a variation or to run something again.

    Copies the code, packages, container, configuration, input models and parameters, not the results. The source stays as it is. The copy is a draft unless you name a queue.

    Tags of the source are copied, except protected tags such as production, the template tag and sweep tags. For many values at once use create_sweep. To change the configuration text or docker arguments, clone to a draft and use update_experiment.
    """
    name = _check_name(name)
    source = _get_source(source_task_id)
    script = _code(
        source.get("script") or {},
        branch=branch,
        commit=commit,
        requirements=requirements,
        drop_changes=drop_uncommitted_changes,
    )
    hyperparams = _merge(
        source.get("hyperparams") or {}, parameters, allow_new=allow_new_parameters
    )
    target_queue = api.resolve_queue(queue) if queue else None
    project_id = _target_project(project, source)
    new_id = _clone(
        source,
        name=name,
        tags=_inherited_tags(source, tags or []),
        project=project_id,
        comment=comment,
        hyperparams=hyperparams if parameters else None,
        container=_container(source.get("container"), docker_image),
        script_overrides=script,
    )
    return _created(new_id, name, project_id, queue=target_queue, source=source["id"])


class TextEdit(BaseModel):
    """One replacement in a configuration object."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Name of the configuration object.")
    old: str = Field(
        min_length=1, description="Text to replace, which must be in there exactly once."
    )
    new: str = Field(description="Text to put there instead.")


def _draft_changes(
    task: dict[str, Any],
    *,
    parameters: dict[str, Any] | None,
    allow_new: bool,
    remove_parameters: list[str] | None,
    configuration: dict[str, str] | None,
    configuration_edits: list[TextEdit] | None,
) -> dict[str, Any]:
    """Build the complete parameters and configuration, because tasks.edit replaces both whole."""
    changes: dict[str, Any] = {}
    if parameters or remove_parameters:
        current: HyperParams = task.get("hyperparams") or {}
        merged = _merge(current, parameters, allow_new=allow_new)
        for key in dict.fromkeys(
            _resolve_key(k, _keys(current), allow_new=False) for k in remove_parameters or []
        ):
            section, name = key.split("/", 1)
            del merged[section][name]
        changes["hyperparams"] = {section: items for section, items in merged.items() if items}
    if configuration or configuration_edits:
        existing = task.get("configuration") or {}
        texts = {k: str(item.get("value") or "") for k, item in existing.items()}
        for name, text in (configuration or {}).items():
            _refuse_shortened(name, text, texts.get(name, ""))
            texts[name] = text
        for change in configuration_edits or []:
            if (times := texts.get(change.name, "").count(change.old)) != 1:
                raise ToolError(
                    f"The text to replace is {times} times in configuration {change.name!r}, it must be there exactly once. The experiment has: {', '.join(texts) or 'no configuration'}"
                )
            _refuse_shortened(change.name, change.new, change.old)
            texts[change.name] = texts[change.name].replace(change.old, change.new)
        changes["configuration"] = {
            k: {**existing.get(k, {}), "name": k, "value": v} for k, v in texts.items()
        }
    return changes


@mcp.tool(annotations=UPDATES, tags={WRITE})
def update_experiment(
    task_id: Annotated[str, Field(description="Id of the experiment to change.")],
    name: Annotated[str | None, Field(description="New name. Works on any status.")] = None,
    comment: Annotated[
        str | None, Field(description="New description, empty to clear it. Works on any status.")
    ] = None,
    parameters: Parameters = None,
    allow_new_parameters: AllowNew = False,
    remove_parameters: Annotated[
        list[str] | None, Field(description="Parameters to remove, as Section/name.")
    ] = None,
    configuration: Annotated[
        dict[str, str] | None,
        Field(description="Configuration objects to set as {name: text}. Others stay."),
    ] = None,
    configuration_edits: Annotated[
        list[TextEdit] | None,
        Field(
            description="Replace one part of a configuration object and leave the rest, which also works when it holds secrets that these tools show masked."
        ),
    ] = None,
    branch: Branch = None,
    commit: Commit = None,
    drop_uncommitted_changes: DropChanges = None,
    docker_image: DockerImage = None,
    docker_arguments: DockerArguments = None,
    docker_setup_script: DockerSetup = None,
    requirements: Requirements = None,
) -> dict[str, Any]:
    """Change an experiment in place.

    The name and comment can change on any status. Everything else can change only on a draft: for an experiment that already ran, use clone_experiment. Templates are drafts, so this also edits a template. Tags and moving to another project are done with organize_experiments.
    """
    task = api.get_task(task_id)
    script = _code(
        task.get("script") or {},
        branch=branch,
        commit=commit,
        requirements=requirements,
        drop_changes=drop_uncommitted_changes,
    )
    changes = _draft_changes(
        task,
        parameters=parameters,
        allow_new=allow_new_parameters,
        remove_parameters=remove_parameters,
        configuration=configuration,
        configuration_edits=configuration_edits,
    )
    container = _container(
        task.get("container"), docker_image, docker_arguments, docker_setup_script
    )
    changes |= {k: v for k, v in {"script": script, "container": container}.items() if v}
    status = task["status"]
    if changes and status != DRAFT:
        advice = (
            "Take it back to a draft with stop_experiments first."
            if status == QUEUED
            else "Make an editable copy with clone_experiment."
        )
        raise ToolError(
            f"Only the name and comment can change, because this experiment is {status}, not a draft. {advice}"
        )
    labels = {"name": _check_name(name) if name is not None else None, "comment": comment}
    labels = {k: v for k, v in labels.items() if v is not None}
    if not (changes or labels):
        raise ToolError("Nothing to change: give at least one field")
    api.call("tasks.edit" if changes else "tasks.update", task=task_id, **labels, **changes)
    return {
        "id": task_id,
        "name": labels.get("name", task["name"]),
        "updated": [*labels, *changes],
        "url": api.task_url(task_id, api.ref_id(task.get("project"))),
    }


# --- templates ---


def _drafts(project: str | None, **query: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Newest drafts, one more than is shown so that the caller can tell when there are more."""
    if project:
        query |= {"project": [api.resolve_project(project)["id"]], "include_subprojects": True}
    data = api.call(
        "tasks.get_all_ex",
        status=[DRAFT],
        system_tags=["-archived"],
        only_fields=["id", "name", "comment", "project.name", "tags", "created", "hyperparams"],
        order_by=["-created"],
        page=0,
        page_size=MAX_LISTED + 1,
        **query,
    )
    return data.get("tasks") or []


def _template_row(task: dict[str, Any], include_parameters: bool) -> dict[str, Any]:
    project = task.get("project") or {}
    return {
        "id": task["id"],
        "name": task["name"],
        "project": project.get("name"),
        "comment": task.get("comment") or "",
        "tags": task.get("tags") or [],
        "url": api.task_url(task["id"], project.get("id")),
        **(_preview(task.get("hyperparams") or {}) if include_parameters else {}),
    }


def _get_template(id_or_name: str) -> dict[str, Any]:
    """Return a template by id or exact name."""
    if api.is_id(id_or_name):
        task = _get_source(id_or_name)
        if not _is_template(task):
            raise ToolError(
                f"{id_or_name} is not a template. Copy it with clone_experiment, or make it one with create_template"
            )
        return task
    exact = f"^{re.escape(id_or_name)}$"
    matches = _drafts(None, tags=[TEMPLATE_TAG], name=exact)
    if len(matches) == 1:
        return _get_source(matches[0]["id"])
    if matches:
        found = ", ".join(f"{t['id']} in {(t.get('project') or {}).get('name')}" for t in matches)
        raise ToolError(f"Several templates are named {id_or_name!r}, use the id: {found}")
    names = [t["name"] for t in _drafts(None, tags=[TEMPLATE_TAG])]
    close = difflib.get_close_matches(id_or_name, names) or names[:MAX_SUGGESTIONS]
    raise ToolError(
        f"No template named {id_or_name!r}. Templates: {', '.join(close) or 'none, make one with create_template'}"
    )


@mcp.tool(annotations=CREATES, tags={WRITE})
def create_template(
    source_task_id: SourceId,
    name: Annotated[str, Field(description="Name of the template. Keep it unique.")],
    project: Project = None,
    comment: Annotated[
        str | None, Field(description="When to use this template and which parameters to set.")
    ] = None,
    parameters: Parameters = None,
) -> dict[str, Any]:
    """Save an experiment as a reusable template.

    ClearML has no template object: here a template is a draft copy with the tag "template". Make it from an experiment that ran well, and explain its use in comment, because list_templates shows that. Start experiments from it with create_from_template. The source stays as it is.
    """
    name = _check_name(name)
    source = _get_source(source_task_id)
    hyperparams = _merge(source.get("hyperparams") or {}, parameters, allow_new=False)
    project_id = _target_project(project, source)
    new_id = _clone(
        source,
        name=name,
        tags=_inherited_tags(source, [TEMPLATE_TAG]),
        project=project_id,
        comment=comment,
        hyperparams=hyperparams if parameters else None,
    )
    return {
        "id": new_id,
        "name": name,
        "source": source["id"],
        "url": api.task_url(new_id, project_id),
        **_preview(hyperparams),
        "next_step": "Use it with create_from_template, edit it with update_experiment.",
    }


@mcp.tool(annotations=READ_ONLY, tags={READ})
def list_templates(
    project: Annotated[
        str | None, Field(description="Only this project and its subprojects. Default: all.")
    ] = None,
    include_candidates: Annotated[
        bool,
        Field(
            description='Also list drafts without the tag whose name contains "template": people often keep those as templates by hand.'
        ),
    ] = False,
    include_parameters: Annotated[
        bool,
        Field(description="Also show the parameters of each, which is long on a busy server."),
    ] = False,
) -> dict[str, Any]:
    """List the experiment templates, newest first. A template is a draft with the tag "template". Pass its id or name to create_from_template, and see its parameters with include_parameters or get_task_parameters."""
    found = _drafts(project, tags=[TEMPLATE_TAG])
    result: dict[str, Any] = {
        "templates": [_template_row(t, include_parameters) for t in found[:MAX_LISTED]]
    }
    more = len(found) > MAX_LISTED
    if include_candidates:
        candidates = _drafts(project, tags=[f"-{TEMPLATE_TAG}"], name="(?i)template")
        result["candidates"] = [
            _template_row(t, include_parameters) for t in candidates[:MAX_LISTED]
        ]
        result["next_step"] = (
            'Make a candidate a template by adding the tag "template" with organize_experiments.'
        )
        more = more or len(candidates) > MAX_LISTED
    if more:
        result["note"] = (
            f"Only the newest {MAX_LISTED} of a list are shown, give a project to see others"
        )
    return result


@mcp.tool(annotations=CREATES, tags={WRITE})
def create_from_template(
    template: Annotated[str, Field(description="Id or exact name of the template.")],
    name: Name,
    project: Project = None,
    parameters: Parameters = None,
    tags: Tags = None,
    queue: Queue = None,
) -> dict[str, Any]:
    """Create an experiment from a template, setting its parameters. The template stays as it is and the new experiment does not get the template tag. The result is a draft unless you name a queue. Find templates and their parameters with list_templates."""
    name = _check_name(name)
    source = _get_template(template)
    hyperparams = _merge(source.get("hyperparams") or {}, parameters, allow_new=False)
    target_queue = api.resolve_queue(queue) if queue else None
    project_id = _target_project(project, source)
    new_id = _clone(
        source,
        name=name,
        tags=_inherited_tags(source, tags or []),
        project=project_id,
        comment=f"Created from template {source['name']} ({source['id']})",
        hyperparams=hyperparams if parameters else None,
    )
    return _created(new_id, name, project_id, queue=target_queue, template=source["id"])


# --- sweeps ---


def _combinations(params: HyperParams, grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand the grid, checking its size before building it."""
    empty = [key for key, values in grid.items() if not values]
    if empty or not grid:
        raise ToolError(
            f"Give at least one value for: {', '.join(empty) or 'one parameter in grid'}"
        )
    known = _keys(params)
    axes: dict[str, list[Any]] = {}
    for key, values in grid.items():
        full = _resolve_key(key, known, allow_new=False)
        if full in axes:
            raise ToolError(f"Parameter {full!r} is given twice")
        axes[full] = list({_text(v): v for v in values}.values())
    total = math.prod(len(values) for values in axes.values())
    if total > MAX_SWEEP:
        raise ToolError(
            f"The grid has {total} combinations, the limit is {MAX_SWEEP}. Use fewer values or split it up."
        )
    return [dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())]


def _sweep_name(prefix: str, combination: dict[str, Any], varying: list[str]) -> str:
    bare = [_bare(k) for k in varying]
    labels = [b if bare.count(b) == 1 else k for k, b in zip(varying, bare, strict=True)]
    return " ".join(
        [
            prefix,
            *(
                f"{label}={_text(combination[k])[:MAX_VALUE_SHOWN]}"
                for k, label in zip(varying, labels, strict=True)
            ),
        ]
    )


@mcp.tool(annotations=CREATES, tags={WRITE})
def create_sweep(
    source_task_id: SourceId,
    grid: Annotated[
        dict[str, list[Any]],
        Field(
            description='Values to combine per parameter, for example {"Args/lr": [0.1, 0.01], "Args/batch": [16, 32]} makes 4 experiments. At most 50.'
        ),
    ],
    name_prefix: Annotated[
        str, Field(description="Start of each name. The varied values are added to it.")
    ],
    queue: Queue = None,
) -> dict[str, Any]:
    """Create one copy of an experiment for every combination of parameter values (a grid search).

    All copies get one shared tag "sweep:<id>", to find, compare or clean them up together. They are drafts unless you name a queue: queueing runs every combination, so tell the user how many there are first. The parameter names are checked before anything is created.
    """
    prefix = _check_name(name_prefix)
    source = _get_source(source_task_id)
    params: HyperParams = source.get("hyperparams") or {}
    combinations = _combinations(params, grid)
    varying = [k for k in combinations[0] if len({_text(c[k]) for c in combinations}) > 1]
    target_queue = api.resolve_queue(queue) if queue else None
    project_id = api.ref_id(source.get("project"))
    tag = f"{SWEEP_PREFIX}{uuid.uuid4().hex[:8]}"
    tags = _inherited_tags(source, [tag])
    made: list[dict[str, Any]] = []
    # Checked for all of them first, so that a value that cannot be used stops the sweep before anything exists.
    prepared = [(c, _merge(params, c, allow_new=False)) for c in combinations]
    for combination, hyperparams in prepared:
        name = _sweep_name(prefix, combination, varying)
        try:
            new_id = _clone(
                source, name=name, tags=tags, project=project_id, hyperparams=hyperparams
            )
        except ToolError as e:
            ids = ", ".join(m["id"] for m in made) or "none"
            raise ToolError(
                f"Stopped after {len(made)} of {len(combinations)} experiments: {e}. Nothing was queued. Drafts that exist, with the tag {tag}: {ids}"
            ) from e
        made.append({"id": new_id, "name": name, "parameters": combination})
    result: dict[str, Any] = {
        "sweep_tag": tag,
        "count": len(made),
        "source": source["id"],
        "experiments": made,
    }
    if target_queue:
        result["launch"] = _enqueue([m["id"] for m in made], target_queue, created=True)
    else:
        result["next_step"] = "These are drafts. Start them with run_experiments."
    return result


# --- running, stopping, publishing ---


def _refuse(problems: list[str], action: str) -> None:
    if problems:
        raise ToolError(f"Nothing was {action}. Leave these out or fix them: {'; '.join(problems)}")


def _launch_problem(task: dict[str, Any]) -> str | None:
    if _is_template(task):
        return "is a template, use create_from_template"
    status = task["status"]
    if status in LAUNCHABLE:
        return None
    if status in (QUEUED, RUNNING):
        return f"is already {status}"
    return f"is {status}, make a new one with clone_experiment"


@mcp.tool(annotations=CREATES, tags={WRITE})
def run_experiments(
    task_ids: TaskIds,
    queue: Annotated[str, Field(description="Name or id of the queue.")],
) -> dict[str, Any]:
    """Put experiments in a queue, where an agent picks them up and runs them. This uses real compute: run only what the user asked for.

    Works on drafts and on stopped or failed experiments. A completed one must be cloned, a template is used with create_from_template. A stopped or failed one keeps its earlier log and metrics when it is queued again, use clone_experiment for a clean run. If one cannot run, nothing is queued. Look at queue_watched in the result: when it is false no worker listens to the queue and nothing will start.
    """
    tasks = api.get_tasks(task_ids, ["name", "status", "tags"])
    problems = [f"{t['id']} ({t['name']}) {why}" for t in tasks if (why := _launch_problem(t))]
    _refuse(problems, "queued")
    return _enqueue([t["id"] for t in tasks], api.resolve_queue(queue))


def _active_steps(controllers: list[str]) -> list[dict[str, Any]]:
    """Queued and running steps of pipelines.

    The server can stop the steps itself, but it then also marks the completed ones as stopped, and it takes later runs of the pipeline for steps because they have the same parent.
    """
    if not controllers:
        return []
    fields = ["id", "name", "status", "type"]
    steps = api.fetch_all(
        "tasks.get_all_ex",
        "tasks",
        1000,
        parent=controllers,
        status=[QUEUED, RUNNING],
        only_fields=fields,
        search_hidden=True,
    )
    return [s for s in steps if s.get("type") != "controller"]


@mcp.tool(annotations=DESTROYS, tags={WRITE})
def stop_experiments(task_ids: TaskIds) -> dict[str, Any]:
    """Stop running experiments and take queued ones out of their queue.

    A queued experiment goes back to what it was before, normally a draft. A running one is stopped and keeps the results it reported so far. When an agent runs it, the agent has to end the work first: until then the status stays in_progress with stopping=true, so check again later. For a pipeline its active steps are stopped too. Experiments that are not queued or running are left alone.
    """
    tasks = api.get_tasks(task_ids, ["name", "status", "type"])
    running_controllers = [
        t["id"] for t in tasks if t["status"] == RUNNING and t.get("type") == "controller"
    ]
    named = {t["id"] for t in tasks}
    steps = [s for s in _active_steps(running_controllers) if s["id"] not in named]
    before = {t["id"]: t for t in [*tasks, *steps]}
    running = [i for i, t in before.items() if t["status"] == RUNNING]
    waiting = [i for i, t in before.items() if t["status"] == QUEUED]
    # Pipelines first, so that they do not start new steps while the old ones stop.
    failed = api.batch_call("tasks.stop_many", running)[1]
    failed += api.batch_call("tasks.dequeue_many", waiting, remove_from_all_queues=True)[1]
    after = {t["id"]: t for t in api.get_tasks(before, ["status", "status_message"])}
    rows = []
    for id_, task in before.items():
        status = after[id_]["status"]
        row = {"id": id_, "name": task["name"], "was": task["status"], "status": status}
        if status == RUNNING and id_ in running:
            row["stopping"] = after[id_].get("status_message") == "stopping"
        rows.append(row)
    result: dict[str, Any] = {
        "stopped_or_dequeued": len(running) + len(waiting) - len(failed),
        "experiments": rows,
    }
    if failed:
        result["failed"] = failed
    return result


@mcp.tool(annotations=DESTROYS, tags={WRITE})
def publish_experiments(task_ids: TaskIds) -> dict[str, Any]:
    """Publish finished experiments, which locks them for good. Do this only when the user asks for it.

    A published experiment is a permanent record: it cannot be changed, reset or run again, and there is no unpublish. Its last output model is published too. Works on completed, stopped and failed experiments.
    """
    tasks = api.get_tasks(task_ids, ["name", "status"])
    done = [t["id"] for t in tasks if t["status"] == "published"]
    todo = [t for t in tasks if t["status"] != "published"]
    _refuse(
        [
            f"{t['id']} ({t['name']}) is {t['status']}, not finished"
            for t in todo
            if t["status"] not in PUBLISHABLE
        ],
        "published",
    )
    succeeded, failed = api.batch_call("tasks.publish_many", [t["id"] for t in todo])
    result: dict[str, Any] = {"published": [s["id"] for s in succeeded]}
    if done:
        result["already_published"] = done
    if failed:
        result["failed"] = failed
    return result


# --- pipelines ---


@mcp.tool(annotations=READ_ONLY, tags={READ})
def list_pipelines(
    project: Annotated[
        str | None, Field(description="Only this project and its subprojects. Default: all.")
    ] = None,
    include_parameters: Annotated[
        bool, Field(description="Also show the parameters that run_pipeline can change.")
    ] = False,
) -> dict[str, Any]:
    """List pipeline runs, latest first. Runs of the same pipeline are in the same project. The steps of a run are experiments that have the run as parent."""
    query: dict[str, Any] = {}
    if project:
        query = {"project": [api.resolve_project(project)["id"]], "include_subprojects": True}
    runs = (
        api.call(
            "tasks.get_all_ex",
            type=["controller"],
            system_tags=["pipeline", "-archived"],
            search_hidden=True,
            only_fields=[
                "id",
                "name",
                "status",
                "project.name",
                "started",
                "completed",
                "hyperparams",
            ],
            order_by=["-last_update"],
            page=0,
            page_size=MAX_LISTED + 1,
            **query,
        ).get("tasks")
        or []
    )
    rows = []
    for run in runs[:MAX_LISTED]:
        params: HyperParams = run.get("hyperparams") or {}
        where = run.get("project") or {}
        rows.append(
            {
                "id": run["id"],
                "name": run["name"],
                "status": run["status"],
                "version": ((params.get("properties") or {}).get("version") or {}).get("value"),
                "project": where.get("name"),
                "started": run.get("started"),
                "completed": run.get("completed"),
                "url": api.task_url(run["id"], where.get("id")),
                **(_preview(params, ["Args"]) if include_parameters else {}),
            }
        )
    result: dict[str, Any] = {"pipelines": rows}
    if len(runs) > MAX_LISTED:
        result["note"] = f"Only the latest {MAX_LISTED} are shown, give a project to see others"
    return result


def _pipeline_queue(source: dict[str, Any], queue: str | None) -> dict[str, Any]:
    """Pick the queue for the controller: the given one, else that of the source run, else the default of the server."""
    if queue:
        return api.resolve_queue(queue)
    previous = (source.get("execution") or {}).get("queue")
    if previous:
        try:
            return api.resolve_queue(previous)
        except ToolError:
            pass  # That queue was deleted since, the default is the next best.
    try:
        return api.resolve_queue(api.call("queues.get_default")["id"])
    except ToolError as e:
        raise ToolError(
            f"Give a queue for the pipeline, the server has no usable default: {e}"
        ) from e


@mcp.tool(annotations=CREATES, tags={WRITE})
def run_pipeline(
    task_id: Annotated[
        str, Field(description="Id of an earlier run of the pipeline, from list_pipelines.")
    ],
    parameters: Annotated[
        dict[str, Any] | None,
        Field(
            description='Pipeline arguments to change, as {"Args/name": value} or {"name": value}. The rest keep their value.'
        ),
    ] = None,
    queue: Annotated[
        str | None,
        Field(
            description="Queue for the pipeline controller. Default: the queue of the earlier run, else the default queue of the server."
        ),
    ] = None,
) -> dict[str, Any]:
    """Start a new run of a pipeline, copied from an earlier run. It is queued at once and its steps use real compute, so do this only when the user asked for it.

    Only the pipeline arguments (section Args) can change. The server names the new run. The controller holds a worker while the steps run in the queues the pipeline sets: with a single worker on one shared queue the steps never start, so use another queue for the controller when there is one.
    """
    source = api.get_task(task_id)
    if source.get("type") != "controller" or "pipeline" not in (source.get("system_tags") or []):
        raise ToolError(
            f"{task_id} is not a pipeline run. Find those with list_pipelines, copy an experiment with clone_experiment"
        )
    current = (source.get("hyperparams") or {}).get("Args") or {}
    values: dict[str, str] = {}
    for key, value in (parameters or {}).items():
        full = _resolve_key(key, [f"Args/{name}" for name in current], allow_new=False)
        name, text = _bare(full), _text(value)
        _refuse_shortened(full, text, str(current[name].get("value") or ""))
        values[name] = text
    target = _pipeline_queue(source, queue)
    data = api.call(
        "pipelines.start_pipeline",
        task=task_id,
        queue=target["id"],
        args=[{"name": n, "value": v} for n, v in values.items()],
    )
    new = api.get_task(data["pipeline"])
    result: dict[str, Any] = {
        "id": new["id"],
        "name": new["name"],
        "status": new["status"],
        "queue": target["name"],
        "queue_watched": bool(target.get("workers")),
        "url": api.task_url(new["id"], api.ref_id(new.get("project"))),
    }
    if not data.get("enqueued"):
        result["warning"] = "The run was created but not queued, start it with run_experiments"
    elif not target.get("workers"):
        result["warning"] = (
            f"NO WORKER LISTENS to the queue {target['name']!r}: the pipeline will not start until an agent does. Tell the user."
        )
    return result
