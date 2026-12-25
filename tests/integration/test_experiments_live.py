"""The experiment tools against the local ClearML server."""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastmcp.exceptions import ToolError

from clearml_mcp import api
from clearml_mcp import experiments as ex

pytestmark = pytest.mark.integration

SCRIPT = "import argparse\nprint('hello')\n"


@pytest.fixture
def queue() -> Iterator[str]:
    """A queue of our own, without a worker."""
    name = f"itest-{uuid.uuid4().hex[:8]}"
    queue_id = api.call("queues.create", name=name)["id"]
    yield name
    api.call("queues.delete", queue=queue_id, force=True)


@pytest.fixture
def worker(queue: str) -> Iterator[str]:
    """A worker that listens to the queue but never runs anything."""
    name = f"itest-worker-{uuid.uuid4().hex[:8]}"
    api.call("workers.register", worker=name, queues=[api.resolve_queue(queue)["id"]], timeout=120)
    yield name
    api.call("workers.unregister", worker=name)


@pytest.fixture
def source(project_name: str) -> str:
    """A completed experiment with parameters, configuration, container and tags."""
    task_id = ex.create_experiment(
        "baseline",
        project_name,
        script=SCRIPT,
        requirements=["torch"],
        docker_image="torch:2",
        docker_arguments="--ipc=host",
        docker_setup_script="echo hi",
        parameters={"Args/lr": 0.1, "Args/epochs": 10, "General/a.b/c": True},
        configuration={"model.yaml": "a: 1"},
        tags=["vision", "production"],
        comment="first",
        create_missing_project=True,
    )["id"]
    finish(task_id)
    return task_id


def finish(task_id: str) -> None:
    """Bring a draft to the completed status without a worker."""
    api.call("tasks.started", task=task_id)
    api.call("tasks.completed", task=task_id)


def values(task_id: str) -> dict[str, str]:
    """Parameters of an experiment as {"Section/name": value}."""
    params = api.get_task(task_id)["hyperparams"]
    return {f"{s}/{n}": item["value"] for s, items in params.items() for n, item in items.items()}


def make_git_task(project_name: str) -> str:
    """A draft that runs from git with a pinned commit, a tag and uncommitted changes."""
    project = api.resolve_project(project_name, create=True)["id"]
    script = {
        "repository": "https://example.com/x.git",
        "entry_point": "train.py",
        "branch": "main",
        "version_num": "abc123",
        "tag": "v1",
        "diff": "+local change",
        "requirements": {"pip": "torch", "conda": "x"},
    }
    return api.call(
        "tasks.create", name="git task", type="training", project=project, script=script
    )["id"]


def test_created_script_experiment_is_stored_completely(source: str):
    """Every given field reaches the server, also names with a dot or slash."""
    task = api.get_task(source)
    assert task["script"]["requirements"] == {"pip": "torch\nclearml"}
    assert task["script"]["diff"].endswith(SCRIPT)
    assert task["container"]["arguments"] == "--ipc=host"
    assert task["configuration"]["model.yaml"]["value"] == "a: 1"
    assert values(source) == {"Args/lr": "0.1", "Args/epochs": "10", "General/a.b/c": "True"}


def test_unknown_project_is_not_created(project_name: str):
    """The server would create it by itself when given a name."""
    with pytest.raises(ToolError, match="No project named"):
        ex.create_experiment("name", project_name, script=SCRIPT)
    assert api.find_project(project_name) is None


def test_clone_changes_only_what_was_asked(source: str):
    """Everything else equals the source."""
    new = ex.clone_experiment(source, "variant", parameters={"lr": 0.5}, docker_image="torch:3")
    task = api.get_task(new["id"])
    assert values(new["id"]) == {**values(source), "Args/lr": "0.5"}
    assert task["hyperparams"]["Args"]["lr"]["type"] == "float"
    assert task["container"] == {
        "image": "torch:3",
        "arguments": "--ipc=host",
        "setup_shell_script": "echo hi",
    }
    assert task["configuration"]["model.yaml"]["value"] == "a: 1"
    assert task["script"] == api.get_task(source)["script"]
    assert task["tags"] == ["vision"]
    assert (task["status"], task["parent"], task["comment"]) == ("created", source, "first")


def test_clone_on_another_branch(project_name: str):
    """Pins and the diff are handled, and the other code fields stay."""
    git_task = make_git_task(project_name)
    new = ex.clone_experiment(
        git_task, "variant", branch="dev", requirements=["numpy"], drop_uncommitted_changes=False
    )
    script = api.get_task(new["id"])["script"]
    assert (script["branch"], script["version_num"], script["tag"]) == ("dev", "", "")
    assert script["requirements"] == {"pip": "numpy\nclearml"}
    assert script["diff"] == "+local change"

    clean = ex.clone_experiment(git_task, "clean", commit="def", drop_uncommitted_changes=True)
    script = api.get_task(clean["id"])["script"]
    assert (script["branch"], script["version_num"], script["diff"]) == ("main", "def", "")
    assert script["entry_point"] == "train.py"


def test_update_draft_and_finished(source: str):
    """A draft changes in every field, a finished experiment only in its labels."""
    draft = ex.clone_experiment(source, "draft")["id"]
    ex.update_experiment(
        draft,
        name="edited",
        parameters={"lr": 7, "Args/new": 1},
        allow_new_parameters=True,
        remove_parameters=["General/a.b/c"],
        configuration={"other": "x"},
        docker_setup_script="",
        requirements=["numpy"],
    )
    task = api.get_task(draft)
    assert values(draft) == {"Args/lr": "7", "Args/epochs": "10", "Args/new": "1"}
    assert set(task["configuration"]) == {"model.yaml", "other"}
    assert task["container"]["image"] == "torch:2"
    assert not task["container"]["setup_shell_script"]
    assert task["script"]["diff"].endswith(SCRIPT)
    assert task["name"] == "edited"

    ex.update_experiment(source, name="final name", comment="")
    task = api.get_task(source)
    assert (task["name"], task.get("comment") or "", task["status"]) == (
        "final name",
        "",
        "completed",
    )
    with pytest.raises(ToolError, match="clone_experiment"):
        ex.update_experiment(source, parameters={"lr": 1})


def test_removing_the_last_parameters(project_name: str):
    """An empty set of parameters must really be stored."""
    created = ex.create_experiment(
        "one", project_name, script=SCRIPT, parameters={"Args/x": 1}, create_missing_project=True
    )
    ex.update_experiment(created["id"], remove_parameters=["x"])
    assert not api.get_task(created["id"]).get("hyperparams")


def test_template_life(source: str, project_name: str, queue: str):
    """Make, list, refuse to run, use and run."""
    name = f"tpl (v1.0) {uuid.uuid4().hex[:6]}"
    template = ex.create_template(source, name, comment="set lr", parameters={"lr": 3})
    ex.clone_experiment(source, "old template by hand")
    listed = ex.list_templates(project_name, include_candidates=True, include_parameters=True)
    assert [t["id"] for t in listed["templates"]] == [template["id"]]
    assert listed["templates"][0]["comment"] == "set lr"
    assert [t["name"] for t in listed["candidates"]] == ["old template by hand"]

    with pytest.raises(ToolError, match="is a template"):
        ex.run_experiments([template["id"]], queue)

    made = ex.create_from_template(name, "from template", parameters={"epochs": 2})
    task = api.get_task(made["id"])
    assert task["tags"] == ["vision"]
    assert name in task["comment"]
    assert values(made["id"])["Args/lr"] == "3"
    assert "template" in api.get_task(template["id"])["tags"]
    ex.run_experiments([made["id"]], queue)


def test_template_with_no_other_tag_does_not_pass_it_on(project_name: str):
    """The server copies all tags when it gets an empty list."""
    bare = ex.create_experiment("bare", project_name, script=SCRIPT, create_missing_project=True)
    template = ex.create_template(bare["id"], "bare template")
    made = ex.create_from_template(template["id"], "from bare")
    assert api.get_task(made["id"])["tags"] == []


def test_sweep_and_run(source: str, queue: str, worker: str):
    """All combinations are queued and found by the shared tag."""
    sweep = ex.create_sweep(source, {"lr": [0.1, 0.2], "epochs": [1, 2]}, "grid", queue=queue)
    assert sweep["launch"] == {"queue": queue, "queued": 4, "queue_watched": True}
    tasks = api.call("tasks.get_all_ex", tags=[sweep["sweep_tag"]], only_fields=["name", "status"])
    assert sorted(t["name"] for t in tasks["tasks"]) == [
        "grid lr=0.1 epochs=1",
        "grid lr=0.1 epochs=2",
        "grid lr=0.2 epochs=1",
        "grid lr=0.2 epochs=2",
    ]
    assert {t["status"] for t in tasks["tasks"]} == {"queued"}


def test_run_without_worker_then_take_it_back(source: str, queue: str):
    """The warning is given, and stopping empties the queue again."""
    draft = ex.clone_experiment(source, "draft")["id"]
    result = ex.run_experiments([draft], queue)
    assert result["queue_watched"] is False
    assert "NO WORKER" in result["warning"]
    with pytest.raises(ToolError, match="already queued"):
        ex.run_experiments([draft], queue)
    stopped = ex.stop_experiments([draft, source])
    assert [e["status"] for e in stopped["experiments"]] == ["created", "completed"]
    assert (
        api.call("queues.get_by_id", queue=api.resolve_queue(queue)["id"])["queue"]["entries"] == []
    )


def test_completed_experiment_cannot_run_again(source: str, queue: str):
    """The server refuses this too, but without saying what to do."""
    with pytest.raises(ToolError, match="clone_experiment"):
        ex.run_experiments([source], queue)


def test_stop_running(source: str, queue: str, worker: str):
    """Without a worker it stops at once, with one the worker is told to stop. A re-queued one goes back to stopped, not to draft."""
    idle = ex.clone_experiment(source, "without a worker")["id"]
    api.call("tasks.started", task=idle)
    busy = ex.clone_experiment(source, "run by a worker")["id"]
    ex.run_experiments([busy], queue)
    api.call("tasks.started", task=busy)
    queue_id = api.resolve_queue(queue)["id"]
    api.call("workers.status_report", worker=worker, task=busy, queues=[queue_id], timestamp=1)
    rows = {e["id"]: e for e in ex.stop_experiments([idle, busy])["experiments"]}
    assert rows[idle]["status"] == "stopped"
    assert (rows[busy]["status"], rows[busy]["stopping"]) == ("in_progress", True)

    ex.run_experiments([idle], queue)
    assert ex.stop_experiments([idle])["experiments"][0]["status"] == "stopped"


def test_publish_locks(source: str):
    """One unfinished experiment holds back all of them."""
    draft = ex.clone_experiment(source, "draft")["id"]
    with pytest.raises(ToolError, match="not finished"):
        ex.publish_experiments([source, draft])
    assert ex.publish_experiments([source]) == {"published": [source]}
    assert api.get_task(source)["status"] == "published"
    assert ex.publish_experiments([source]) == {"published": [], "already_published": [source]}


def make_pipeline(project_name: str) -> str:
    """A pipeline controller as the SDK stores it."""
    project = api.call(
        "projects.create",
        name=f"{project_name}/.pipelines/demo pipe",
        description="",
        system_tags=["hidden", "pipeline"],
    )["id"]
    args = {"lr": {"section": "Args", "name": "lr", "value": "0.1", "type": "float"}}
    return api.call(
        "tasks.create",
        name="demo pipe",
        type="controller",
        project=project,
        system_tags=["pipeline"],
        hyperparams={
            "Args": args,
            "pipeline": {"q": {"section": "pipeline", "name": "q", "value": "1"}},
        },
        script={"diff": SCRIPT, "entry_point": "script.py", "working_dir": "."},
    )["id"]


def child(parent: str, name: str) -> str:
    """A draft step of a pipeline."""
    task: dict[str, Any] = {"name": name, "type": "training", "parent": parent}
    return api.call("tasks.create", project=api.get_task(parent)["project"], **task)["id"]


def test_pipeline_list_and_run(project_name: str, queue: str):
    """A new run gets the changed arguments and the queue of the earlier run."""
    first = make_pipeline(project_name)
    listed = ex.list_pipelines(project_name, include_parameters=True)["pipelines"]
    assert [p["id"] for p in listed] == [first]
    assert listed[0]["parameters"] == {"Args/lr": "0.1"}
    run = ex.run_pipeline(first, parameters={"lr": 0.9}, queue=queue)
    assert (run["status"], run["queue_watched"]) == ("queued", False)
    assert run["name"].startswith("demo pipe #")
    assert values(run["id"]) == {"Args/lr": "0.9", "pipeline/q": "1"}
    # The earlier queue is taken when none is given.
    assert ex.run_pipeline(run["id"])["queue"] == queue
    with pytest.raises(ToolError, match="run_pipeline"):
        ex.clone_experiment(first, "copy")
    ids = [p["id"] for p in ex.list_pipelines(project_name)["pipelines"]]
    ex.stop_experiments(ids)


def test_stopping_a_pipeline_leaves_finished_steps_and_later_runs_alone(
    project_name: str, queue: str
):
    """The stop of the server itself would change both."""
    first = make_pipeline(project_name)
    api.call("tasks.started", task=first)
    done, active = child(first, "done step"), child(first, "active step")
    finish(done)
    api.call("tasks.started", task=active)
    later = ex.run_pipeline(first, queue=queue)["id"]
    result = ex.stop_experiments([first])
    assert {e["id"] for e in result["experiments"]} == {first, active}
    status = {t["id"]: t["status"] for t in api.get_tasks([first, done, active, later], ["status"])}
    assert status == {first: "stopped", done: "completed", active: "stopped", later: "queued"}
    ex.stop_experiments([later])


def test_partial_failure_is_reported(source: str, queue: str, monkeypatch: pytest.MonkeyPatch):
    """The server answers 200 even when it refused an id."""
    draft = ex.clone_experiment(source, "draft")["id"]
    monkeypatch.setattr(ex, "_launch_problem", lambda _task: None)
    result = ex.run_experiments([draft, source], queue)
    assert result["queued"] == 1
    assert result["failed"][0]["id"] == source
    ex.stop_experiments([draft])
