"""Datasets, artifacts and models against the local ClearML server."""

import json
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from clearml import Dataset, Task
from fastmcp.exceptions import ToolError

from clearml_mcp import api, data

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def own_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the downloads out of the ClearML cache of the person who runs the tests."""
    monkeypatch.setenv("CLEARML_CACHE_DIR", str(tmp_path_factory.mktemp("clearml-cache")))


@pytest.fixture
def project_id(project_name: str) -> str:
    """Create the project of the test."""
    return api.resolve_project(project_name, create=True)["id"]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Build a small folder with a subfolder."""
    root = tmp_path / "raw data"
    (root / "labels").mkdir(parents=True)
    (root / "a.txt").write_text("first")
    (root / "labels" / "b.csv").write_text("x,y\n1,2\n")
    return root


def experiment(project_id: str, status: str = "created", name: str = "trainer") -> str:
    """Create an experiment and bring it to a status."""
    task = api.call("tasks.create", name=name, type="training", project=project_id)["id"]
    if status != "created":
        api.call("tasks.started", task=task)
    if status in ("completed", "published"):
        api.call("tasks.completed", task=task)
    if status in ("stopped", "failed"):
        api.call(f"tasks.{status}", task=task)
    if status == "published":
        api.call("tasks.publish", task=task)
    return task


def reporting_threads() -> set[str]:
    """Names of the SDK threads that keep an experiment marked as running."""
    owners = ("DevWorker", "BackgroundMonitor", "BackgroundReportService")
    return {
        t.name
        for t in threading.enumerate()
        if any(o in str(getattr(t, "_target", "")) for o in owners)
    }


def test_dataset_versions_round_trip(project_name: str, project_id: str, folder: Path):
    """Create, extend, describe, list and download a dataset without leaving threads or changing it by reading."""
    before = reporting_threads()
    first = data.create_dataset(
        "site photos", project_name, [str(folder)], tags=["raw"], description="from the camera"
    )
    assert first["status"] == "completed"
    assert (first["version"], first["files"], first["uploaded_files"]) == ("1.0.0", 2, 2)
    assert first["project"] == project_name
    assert Task.current_task() is None

    (folder / "a.txt").write_text("changed")
    (folder / "new.txt").write_text("new")
    second = data.create_dataset(
        "site photos",
        project_name,
        [str(folder / "a.txt"), str(folder / "new.txt")],
        parent_ids=[first["id"]],
    )
    assert second["version"] == "1.0.1"
    assert second["changes"] == {"added": 1, "modified": 1}
    assert (second["uploaded_files"], second["uploaded_bytes"]) == (2, 10)

    assert "warning" not in data.download_artifact(second["id"], "state")

    seen = data.get_dataset(second["id"])
    assert seen["parents"] == [first["id"]]
    assert {f["path"]: f["changed_here"] for f in seen["file_list"]} == {
        "a.txt": True,
        "labels/b.csv": False,
        "new.txt": True,
    }
    assert "cut" in data.get_dataset(second["id"], files_limit=1)
    origin = data.get_dataset(first["id"])
    assert [c["id"] for c in origin["children"]] == [second["id"]]
    assert origin["description"] == "from the camera"

    listed = data.list_datasets(project_name)
    assert [(d["id"], d["versions"], d["newer_versions"]) for d in listed["datasets"]] == [
        (second["id"], 2, 0)
    ]
    tagged = data.list_datasets(project_name, tags=["raw"])["datasets"]
    assert [(d["id"], d["newer_versions"]) for d in tagged] == [(first["id"], 1)]
    assert data.list_datasets(project_name, name="SITE")["total"] == 1
    assert data.list_datasets(project_name, name="nothing")["total"] == 0

    changed = {i: api.get_task(i)["last_change"] for i in (first["id"], second["id"])}
    got = data.download_dataset(second["id"])
    root = Path(got["path"])
    assert (root / "a.txt").read_text() == "changed"
    assert (root / "labels" / "b.csv").read_text() == "x,y\n1,2\n"
    assert got["files"] == 3
    part = data.download_dataset(second["id"], files=["new.txt"])
    assert (Path(part["path"]) / "new.txt").read_text() == "new"
    assert part["files"] == 1
    assert {i: api.get_task(i)["last_change"] for i in changed} == changed

    time.sleep(1)
    assert reporting_threads() == before


def test_same_version_is_refused(project_name: str, project_id: str, folder: Path):
    """A version number is used once per dataset."""
    data.create_dataset("set", project_name, [str(folder)], version="2.0.0")
    with pytest.raises(ToolError, match="already exists"):
        data.create_dataset("set", project_name, [str(folder)], version="2.0.0")


def test_open_dataset_stays_open_and_is_not_touched(
    project_name: str, project_id: str, folder: Path
):
    """An open version is refused as input before the SDK can restart or change it."""
    before = reporting_threads()
    made = data.create_dataset("draft set", project_name, [str(folder)], finalize=False)
    assert made["status"] not in data.FINAL
    time.sleep(1)
    assert reporting_threads() == before
    state = api.get_task(made["id"])
    for use in (
        lambda: data.download_dataset(made["id"]),
        lambda: data.create_dataset("child", project_name, [], parent_ids=[made["id"]]),
    ):
        with pytest.raises(ToolError, match="only a finalized version"):
            use()
    assert api.get_task(made["id"])["last_change"] == state["last_change"]
    assert data.get_dataset(made["id"])["files"] == 2
    # The hint in the answer works.
    Dataset.get(dataset_id=made["id"]).finalize()
    assert api.get_task(made["id"])["status"] == "completed"


@pytest.mark.parametrize("stage", ["storage", "upload"])
def test_failed_dataset_leaves_nothing(
    project_name: str, project_id: str, folder: Path, monkeypatch: pytest.MonkeyPatch, stage: str
):
    """A failure before or during the upload removes the draft, its hidden project and its threads."""
    before = reporting_threads()

    def broken(*_args: object, **_kwargs: object):
        raise OSError("disk on fire")

    if stage == "upload":
        monkeypatch.setattr(Dataset, "upload", broken)
    output_url = "s3://no-such-bucket/x" if stage == "storage" else None
    with pytest.raises(ToolError, match="Nothing is left on the server"):
        data.create_dataset("broken", project_name, [str(folder)], output_url=output_url)
    left = api.call(
        "tasks.get_all_ex",
        project=[project_id],
        include_subprojects=True,
        search_hidden=True,
        only_fields=["id", "status"],
    )["tasks"]
    assert left == []
    assert api.find_project(f"{project_name}/.datasets/broken") is None
    time.sleep(1)
    assert reporting_threads() == before


def test_failed_child_keeps_its_parent(
    project_name: str, project_id: str, folder: Path, monkeypatch: pytest.MonkeyPatch
):
    """Cleaning up a failed version must never reach its parent."""
    parent = data.create_dataset("kept", project_name, [str(folder)])
    (folder / "a.txt").write_text("other")

    def broken(*_args: object, **_kwargs: object):
        raise OSError("disk on fire")

    monkeypatch.setattr(Dataset, "finalize", broken)
    with pytest.raises(ToolError, match="Nothing is left on the server"):
        data.create_dataset("kept", project_name, [str(folder)], parent_ids=[parent["id"]])
    assert [d["id"] for d in data.list_datasets(project_name)["datasets"]] == [parent["id"]]
    assert data.get_dataset(parent["id"])["children"] == []


def test_unknown_project_is_not_created(project_name: str, folder: Path):
    """A typo in the project name creates nothing."""
    with pytest.raises(ToolError, match="No project named"):
        data.create_dataset("set", project_name, [str(folder)])
    assert api.find_project(project_name) is None


@pytest.mark.parametrize("status", ["created", "in_progress", "completed", "stopped", "failed"])
def test_artifacts_on_every_open_status(project_id: str, folder: Path, status: str):
    """Uploads keep the status and the other artifacts, and read back here and in the SDK."""
    task = experiment(project_id, status)
    data.upload_artifact(task, "summary", content={"map": 0.91, "note": "résumé"})
    data.upload_artifact(task, "notes", content="plain text")
    data.upload_artifact(task, "rows", content=[1, 2])
    sent = data.upload_artifact(task, "the folder", path=str(folder))
    data.upload_artifact(task, "one file", path=str(folder / "labels" / "b.csv"))
    assert (sent["files"], sent["size_bytes"], sent["status"]) == (2, 13, status)

    stored = api.get_task(task)
    assert stored["status"] == status
    assert {a["key"] for a in stored["execution"]["artifacts"]} == {
        "summary",
        "notes",
        "rows",
        "the folder",
        "one file",
    }
    assert json.loads(data.download_artifact(task, "summary")["preview"]) == {
        "map": 0.91,
        "note": "résumé",
    }
    assert data.download_artifact(task, "notes")["preview"] == "plain text"
    assert data.download_artifact(task, "one file")["preview"] == "x,y\n1,2\n"
    got = data.download_artifact(task, "the folder")
    assert got["file_list"] == ["a.txt", "labels/b.csv"]
    assert (Path(got["path"]) / "a.txt").read_text() == "first"
    # The SDK reads them back as objects.
    artifacts = Task.get_task(task_id=task).artifacts
    assert artifacts["summary"].get() == {"map": 0.91, "note": "résumé"}
    assert artifacts["rows"].get() == [1, 2]
    assert artifacts["notes"].get() == "plain text"


def test_overwritten_artifact_is_not_served_from_the_cache(project_id: str, folder: Path):
    """A replaced artifact comes back in its new version."""
    task = experiment(project_id, "completed")
    data.upload_artifact(task, "result", content="old")
    data.upload_artifact(task, "folder", path=str(folder))
    assert data.download_artifact(task, "result")["preview"] == "old"
    data.download_artifact(task, "folder")
    with pytest.raises(ToolError, match="already has an artifact"):
        data.upload_artifact(task, "result", content="new")
    data.upload_artifact(task, "result", content="new", overwrite=True)
    shutil.rmtree(folder / "labels")
    (folder / "a.txt").write_text("second")
    data.upload_artifact(task, "folder", path=str(folder), overwrite=True)
    fresh = data.download_artifact(task, "result")
    assert fresh["preview"] == "new"
    assert "warning" not in fresh
    got = data.download_artifact(task, "folder")
    assert got["file_list"] == ["a.txt"]
    assert (Path(got["path"]) / "a.txt").read_text() == "second"


def test_frozen_experiment_refuses_artifacts(project_id: str):
    """A published experiment does not change."""
    task = experiment(project_id, "published")
    with pytest.raises(ToolError, match="published"):
        data.upload_artifact(task, "late", content="x")


@pytest.mark.parametrize("status", ["created", "completed"])
def test_model_from_an_experiment(project_name: str, project_id: str, folder: Path, status: str):
    """A registered model is unpublished and linked to its experiment, finished or not."""
    task = experiment(project_id, status)
    url = data.upload_artifact(task, "weights", path=str(folder / "a.txt"))["url"]
    made = data.register_model(
        "detector",
        url,
        task_id=task,
        framework="PyTorch",
        tags=["new"],
        comment="good",
        labels={"cat": 0},
        metadata={"map": 0.91},
    )
    assert (made["published"], made["project"], made["metadata"]) == (
        False,
        project_name,
        {"map": "0.91"},
    )
    other = data.register_model("detector small", f"s3://bucket/{task}/small.pt", task_id=task)
    outputs = api.get_task(task)["models"]["output"]
    assert {m["model"] for m in outputs} == {made["id"], other["id"]}
    assert api.get_task(task)["status"] == status
    with pytest.raises(ToolError, match="already registered"):
        data.register_model("again", url, project=project_name)

    user = experiment(project_id, name="uses it")
    api.call("tasks.add_or_update_model", task=user, model=made["id"], name="start", type="input")
    seen = data.get_model(made["id"])
    assert seen["created_by"]["id"] == task
    assert [u["id"] for u in seen["used_by"]] == [user]
    assert seen["labels"] == {"cat": 0}


def test_update_model(project_name: str, project_id: str):
    """Tags and metadata change one by one, on published models too."""
    model = data.register_model(
        "first name",
        f"s3://bucket/{project_id}/m.pt",
        project=project_name,
        tags=["a", "b"],
        metadata={"keep": 1, "drop": 2},
    )["id"]
    changed = data.update_model(
        model,
        name="second name",
        comment="why",
        add_tags=["c"],
        remove_tags=["a"],
        set_metadata={"score.top 1": 0.5},
        remove_metadata=["drop"],
    )
    assert (changed["name"], changed["comment"], changed["tags"]) == (
        "second name",
        "why",
        ["b", "c"],
    )
    assert changed["metadata"] == {"keep": "1", "score.top 1": "0.5"}
    data.publish_models([model])
    assert data.update_model(model, add_tags=["live"])["tags"] == ["b", "c", "live"]


def test_publishing_a_model_leaves_its_experiment_alone(project_id: str):
    """The experiment is published only when asked."""
    task = experiment(project_id, "completed")
    first = data.register_model("one", f"s3://bucket/{task}/1.pt", task_id=task)["id"]
    second = data.register_model("two", f"s3://bucket/{task}/2.pt", task_id=task)["id"]
    done = data.publish_models([first])
    assert (done["published"], done["published_tasks"], done["failed"]) == ([first], [], [])
    assert api.get_task(task)["status"] == "completed"

    both = data.publish_models([first, second], publish_creating_tasks=True)
    assert (both["published"], both["published_tasks"]) == ([second], [task])
    assert [f["id"] for f in both["failed"]] == [first]
    assert api.get_task(task)["status"] == "published"
    with pytest.raises(ToolError, match="No model was published"):
        data.publish_models([first])


def test_artifacts_written_by_training_code(
    project_id: str, folder: Path, tmp_path_factory: pytest.TempPathFactory
):
    """What the SDK recorded matches what is checked here, and the files land in the cache of the test."""
    task = experiment(project_id, "in_progress")
    sdk = Task.get_task(task_id=task)
    things = {
        "dict": {"a": 1},
        "file": folder / "a.txt",
        "folder": folder,
        "array": np.arange(5),
        "text": "words",
        "object": {1, 2},
    }
    for name, thing in things.items():
        assert sdk.upload_artifact(name, thing, wait_on_upload=True)
    for name in things:
        got = data.download_artifact(task, name)
        assert "warning" not in got, name
        assert Path(got["path"]).resolve().is_relative_to(tmp_path_factory.getbasetemp().resolve())
        assert Path(got["path"]).exists()
    assert json.loads(data.download_artifact(task, "dict")["preview"]) == {"a": 1}
    assert data.download_artifact(task, "folder")["file_list"] == ["a.txt", "labels/b.csv"]


def test_empty_files(project_name: str, project_id: str, tmp_path: Path):
    """A file without content is fine in a dataset, and refused as an artifact because it cannot be downloaded."""
    (tmp_path / "empty.txt").write_text("")
    with pytest.raises(ToolError, match="nothing in it"):
        data.upload_artifact(experiment(project_id), "empty", path=str(tmp_path / "empty.txt"))
    made = data.create_dataset("with empty", project_name, [str(tmp_path)])
    assert data.download_dataset(made["id"])["files"] == 1
