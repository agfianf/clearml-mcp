"""Datasets, artifacts and models, without a server."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from clearml import Dataset
from fastmcp.exceptions import ToolError

from clearml_mcp import data

TASK = "a" * 32
OTHER = "b" * 32
MODEL = "c" * 32
PROJECT = "d" * 32


@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """Replace the storage with a dict of address to content."""
    files: dict[str, bytes] = {}
    monkeypatch.setattr(data, "_store", lambda local, url: files.update({url: local.read_bytes()}))
    monkeypatch.setattr(data, "_files_server", lambda: "http://files")
    monkeypatch.setattr(data, "_web_url", lambda path: f"http://web/{path}")
    return files


def task(
    status: str = "created", artifacts: list[dict[str, Any]] | None = None, **fields: object
) -> dict[str, Any]:
    """Build an experiment as tasks.get_by_id returns it."""
    return {
        "id": TASK,
        "name": "train",
        "status": status,
        "project": PROJECT,
        "execution": {"artifacts": artifacts or []},
    } | fields


def serve(fake_api, document: dict[str, Any]) -> None:
    """Answer the reads that surround an upload."""
    fake_api.on("tasks.get_by_id", {"task": document})
    fake_api.on("projects.get_all_ex", {"projects": [{"id": PROJECT, "name": "team/vision"}]})
    fake_api.on("tasks.add_or_update_artifacts", {"updated": 1})
    fake_api.on("tasks.edit", {"updated": 1})
    fake_api.on("models.get_all_ex", {"models": []})


def version(
    id_: str = TASK, status: str = "completed", project: str = "p/.datasets/set", **fields: object
) -> dict[str, Any]:
    """Build a dataset version as tasks.get_all_ex returns it."""
    return {
        "id": id_,
        "name": "set",
        "status": status,
        "system_tags": ["dataset"],
        "project": {"id": PROJECT, "name": project},
    } | fields


@pytest.mark.parametrize(
    "name",
    [
        ".env",
        ".env.local",
        "prod.env",
        "server.PEM",
        "id_rsa",
        "clearml.conf",
        ".clearml-work.conf",
        "credentials",
        "credentials.json",
        ".netrc",
    ],
)
def test_secrets_are_refused_alone_and_inside_a_folder(tmp_path: Path, fake_api, name: str):
    """No request is sent when a secret is among the files."""
    secret = tmp_path / "deep" / name
    secret.parent.mkdir()
    secret.write_text("x")
    (tmp_path / "fine.txt").write_text("x")
    for path in (secret, tmp_path):
        with pytest.raises(ToolError, match="look like secrets"):
            data.upload_artifact(TASK, "stuff", path=str(path))
        with pytest.raises(ToolError, match="look like secrets"):
            data.create_dataset("set", "p", [str(path)])
    assert fake_api.calls == []


def test_link_to_a_secret_is_refused(fake_api, tmp_path: Path):
    """A harmless name does not hide the key it points at."""
    key = tmp_path / "id_ed25519"
    key.write_text("x")
    link = tmp_path / "notes.txt"
    link.symlink_to(key)
    with pytest.raises(ToolError, match="look like secrets"):
        data.upload_artifact(TASK, "notes", path=str(link))


@pytest.mark.parametrize(
    "name", [".env.example", "id_rsa.pub", "credentials.py", "environment.yml", "keys.txt"]
)
def test_harmless_names_pass(fake_api, storage: dict[str, bytes], tmp_path: Path, name: str):
    """Templates, public keys and code are not secrets."""
    (tmp_path / name).write_text("x")
    serve(fake_api, task())
    assert data.upload_artifact(TASK, "folder", path=str(tmp_path))["files"] == 1


def test_missing_and_empty_paths(fake_api, tmp_path: Path):
    """The message names the path that was looked for."""
    with pytest.raises(ToolError, match=r"No such file or folder.*nothing-here"):
        data.upload_artifact(TASK, "a", path="~/nothing-here-at-all")
    with pytest.raises(ToolError, match="empty"):
        data.upload_artifact(TASK, "a", path=str(tmp_path))


@pytest.mark.parametrize("status", ["created", "queued", "in_progress"])
def test_upload_to_an_open_experiment(fake_api, storage: dict[str, bytes], status: str):
    """An open experiment gets the one artifact added."""
    serve(fake_api, task(status))
    sent = data.upload_artifact(TASK, "summary", content={"map": 0.9})
    assert sent["url"] == f"http://files/team/vision/train.{TASK}/artifacts/summary/summary.json"
    assert json.loads(storage[sent["url"]]) == {"map": 0.9}
    (call,) = fake_api.sent("tasks.add_or_update_artifacts")
    assert call["artifacts"][0]["type"] == "dict"
    assert fake_api.sent("tasks.edit") == []


@pytest.mark.parametrize("status", ["completed", "stopped", "failed"])
def test_upload_to_a_finished_experiment_keeps_the_others(
    fake_api, storage: dict[str, bytes], status: str
):
    """The edit replaces the whole list, so the others go along."""
    others = [{"key": "weights", "type": "custom"}, {"key": "summary", "type": "string"}]
    serve(fake_api, task(status, others))
    data.upload_artifact(TASK, "summary", content="new", overwrite=True)
    (call,) = fake_api.sent("tasks.edit")
    assert [(a["key"], a.get("hash") is not None) for a in call["execution"]["artifacts"]] == [
        ("weights", False),
        ("summary", True),
    ]
    assert call["force"] is True


def test_upload_uses_the_output_storage_of_the_experiment(fake_api, storage: dict[str, bytes]):
    """Artifacts go where the experiment writes its other files."""
    serve(fake_api, task(output={"destination": "s3://bucket/out/"}))
    assert data.upload_artifact(TASK, "a", content="x")["url"].startswith(
        "s3://bucket/out/team/vision/"
    )


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (task("published"), "published"),
        (task(system_tags=["dataset"]), "create_dataset"),
        (task(artifacts=[{"key": "summary"}]), "already has an artifact"),
    ],
)
def test_refused_uploads_store_nothing(
    fake_api, storage: dict[str, bytes], document: dict[str, Any], message: str
):
    """The check comes before the upload."""
    serve(fake_api, document)
    with pytest.raises(ToolError, match=message):
        data.upload_artifact(TASK, "summary", content="x")
    assert storage == {}


def test_upload_needs_exactly_one_source(fake_api):
    """Path and content exclude each other."""
    with pytest.raises(ToolError, match="either path or content"):
        data.upload_artifact(TASK, "a")
    with pytest.raises(ToolError, match="either path or content"):
        data.upload_artifact(TASK, "a", path="x", content="y")


def test_download_previews_text_and_names_what_exists(
    fake_api, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Long text is cut, a binary file has no preview, an unknown name lists the known ones."""
    (tmp_path / "log.txt").write_text("x" * 10_000)
    (tmp_path / "model.pkl").write_bytes(b"\x80\x04")
    serve(
        fake_api,
        task(
            artifacts=[
                {"key": k, "type": "custom", "uri": f"http://files/{k}"}
                for k in ("log.txt", "model.pkl")
            ]
        ),
    )
    monkeypatch.setattr(data, "_local_copy", lambda _url, name, **_: tmp_path / name)
    preview = data.download_artifact(TASK, "log.txt")["preview"]
    assert len(preview) < 5000
    assert "cut" in preview
    assert "preview" not in data.download_artifact(TASK, "model.pkl")
    with pytest.raises(ToolError, match=r"log\.txt, model\.pkl"):
        data.download_artifact(TASK, "nope")


def test_artifact_that_points_at_a_local_key_is_refused(fake_api):
    """Whoever writes the artifact chooses the address, so it must not read keys from this machine."""
    serve(
        fake_api,
        task(artifacts=[{"key": "x", "type": "string", "uri": "file:///home/me/.ssh/config"}]),
    )
    with pytest.raises(ToolError, match="looks like a secret"):
        data.download_artifact(TASK, "x")


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (version(status="stopped"), "only a finalized version"),
        (version(status="in_progress"), "only a finalized version"),
        (version(system_tags=[]), "not a dataset"),
        (version(project="p"), "not in a dataset project"),
    ],
)
def test_sdk_never_opens_a_dataset_that_it_would_change(
    fake_api,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    document: dict[str, Any],
    message: str,
):
    """Opening is refused before the SDK is reached, for a download and for a parent."""

    def opened(*_args: object, **_kwargs: object):
        raise AssertionError("the SDK was used")

    monkeypatch.setattr(Dataset, "get", opened)
    monkeypatch.setattr(Dataset, "create", opened)
    fake_api.on("tasks.get_all_ex", {"tasks": [document]})
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(ToolError, match=message):
        data.download_dataset(TASK)
    with pytest.raises(ToolError, match=message):
        data.create_dataset("set", "p", [str(tmp_path)], parent_ids=[TASK])


def test_files_with_the_same_path_are_refused(fake_api, tmp_path: Path):
    """The SDK would keep one of them without a word."""
    for part in ("one", "two"):
        (tmp_path / part).mkdir()
        (tmp_path / part / "a.txt").write_text(part)
    with pytest.raises(ToolError, match=r"same path in the dataset: a\.txt"):
        data.create_dataset("set", "p", [str(tmp_path / "one"), str(tmp_path / "two")])


def test_list_datasets_picks_the_newest_version_with_the_tag(fake_api, storage: dict[str, bytes]):
    """The tag decides which version is shown, the count covers them all."""
    fake_api.on(
        "tasks.get_all_ex", {"tasks": [version(OTHER, tags=[]), version(TASK, tags=["golden"])]}
    )
    (row,) = data.list_datasets(tags=["golden"])["datasets"]
    assert (row["id"], row["versions"], row["newer_versions"], row["project"]) == (TASK, 2, 1, "p")
    (newest,) = data.list_datasets()["datasets"]
    assert newest["id"] == OTHER


def test_register_model_starts_unpublished(fake_api, storage: dict[str, bytes]):
    """The server publishes a new model when ready is missing."""
    fake_api.on("models.get_all_ex", {"models": []})
    fake_api.on("projects.get_all_ex", {"projects": [{"id": PROJECT, "name": "p"}]})
    fake_api.on("models.create", {"id": MODEL})
    fake_api.on("models.get_by_id", {"model": {"id": MODEL, "name": "det", "project": PROJECT}})
    data.register_model("det", "s3://b/m.pt", project="p", metadata={"map": 0.9})
    (call,) = fake_api.sent("models.create")
    assert call["ready"] is False
    assert call["metadata"] == {"map": {"key": "map", "type": "float", "value": "0.9"}}


def test_register_model_refuses_a_local_path(fake_api):
    """The next step is in the message."""
    with pytest.raises(ToolError, match="upload_artifact first"):
        data.register_model("det", "~/m.pt", project="p")
    assert fake_api.calls == []


def test_register_model_keeps_the_models_of_a_finished_experiment(
    fake_api, storage: dict[str, bytes]
):
    """The edit replaces both lists, so the existing models go along."""
    models = {
        "input": [{"name": "base", "model": OTHER}],
        "output": [{"name": "last", "model": OTHER}],
    }
    serve(fake_api, task("completed", models=models))
    fake_api.on("models.get_all_ex", {"models": []})
    fake_api.on("models.create", {"id": MODEL})
    fake_api.on("models.get_by_id", {"model": {"id": MODEL, "name": "best", "project": PROJECT}})
    data.register_model("best", "s3://b/m.pt", task_id=TASK)
    (call,) = fake_api.sent("tasks.edit")
    assert call["models"] == {
        "input": models["input"],
        "output": [*models["output"], {"name": "best", "model": MODEL}],
    }


def test_update_model_checks_before_it_changes(fake_api):
    """A wrong metadata key or a contradiction changes nothing."""
    fake_api.on(
        "models.get_by_id",
        {"model": {"id": MODEL, "name": "det", "metadata": {"map": {"value": "1"}}}},
    )
    with pytest.raises(ToolError, match="It has: map"):
        data.update_model(MODEL, name="new", remove_metadata=["mpa"])
    with pytest.raises(ToolError, match="both set and removed"):
        data.update_model(MODEL, add_tags=["a"], remove_tags=["a"])
    with pytest.raises(ToolError, match="Nothing to change"):
        data.update_model(MODEL)
    assert {endpoint for endpoint, _ in fake_api.calls} == {"models.get_by_id"}


def test_publish_names_the_field_the_server_reads(fake_api):
    """With publish_tasks, as documented, the server would publish the experiments as well."""
    fake_api.on(
        "models.publish_many",
        {
            "succeeded": [{"id": MODEL}],
            "failed": [{"id": OTHER, "error": {"msg": "Model is ready"}}],
        },
    )
    done = data.publish_models([MODEL, OTHER])
    assert fake_api.sent("models.publish_many") == [{"ids": [MODEL, OTHER], "publish_task": False}]
    assert done == {
        "published": [MODEL],
        "published_tasks": [],
        "failed": [{"id": OTHER, "error": "Model is ready"}],
    }


def test_names_that_look_alike_do_not_share_a_file(fake_api, storage):
    """Cleaning a name for the address may make two names equal."""
    serve(fake_api, task())
    for name in ("eval/summary", "eval_summary", "精度", "召回"):
        data.upload_artifact(TASK, name, content={"name": name})
    assert len(storage) == 4


def test_upload_does_not_replace_the_file_of_a_model(fake_api, storage):
    """Overwriting the artifact would silently change the registered weights."""
    serve(fake_api, task(artifacts=[{"key": "best", "mode": "output", "uri": "x"}]))
    fake_api.on("models.get_all_ex", {"models": [{"id": MODEL, "name": "detector"}]})
    with pytest.raises(ToolError, match="detector"):
        data.upload_artifact(TASK, "best", content="new", overwrite=True)
    assert not storage


def test_only_files_that_an_experiment_wrote_are_read_from_this_machine(fake_api, tmp_path: Path):
    """A shared server must not be able to point the assistant at a private file."""
    private = tmp_path / "history.txt"
    private.write_text("private")
    written = tmp_path / f"train.{TASK}" / "artifacts" / "log.txt"
    written.parent.mkdir(parents=True)
    written.write_text("loss 0.1")
    detour = f"{written.parent.parent}/../history.txt"
    for uri in (private.as_uri(), str(private), detour):
        serve(fake_api, task(artifacts=[{"key": "x", "type": "string", "uri": uri}]))
        with pytest.raises(ToolError, match="outside the folder of an experiment"):
            data.download_artifact(TASK, "x")
    serve(fake_api, task(artifacts=[{"key": "x", "type": "string", "uri": f"file://{written}"}]))
    assert data.download_artifact(TASK, "x")["preview"] == "loss 0.1"


@pytest.mark.usefixtures("storage")
def test_folder_with_a_very_old_file_is_uploaded(fake_api, tmp_path: Path):
    """Reproducible builds date their files 1970, which a zip file cannot hold."""
    (tmp_path / "in").mkdir()
    old = tmp_path / "in" / "old.txt"
    old.write_text("x")
    os.utime(old, (0, 0))
    serve(fake_api, task())
    assert data.upload_artifact(TASK, "a", path=str(tmp_path / "in"))["files"] == 1


@pytest.mark.usefixtures("storage")
def test_replacing_an_artifact_names_the_file_it_leaves_behind(fake_api, tmp_path: Path):
    """The entry was the only record of the old address."""
    new = tmp_path / "v2.pt"
    new.write_text("x")
    serve(fake_api, task(artifacts=[{"key": "weights", "uri": "s3://b/v1.pt"}]))
    result = data.upload_artifact(TASK, "weights", path=str(new), overwrite=True)
    assert result["previous_file"] == "s3://b/v1.pt"


def test_a_finished_dataset_is_not_reported_as_a_failure(
    fake_api, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Trying again would upload everything a second time."""

    def nothing(*_args: object, **_kwargs: object) -> None:
        pass

    made = SimpleNamespace(id=TASK, add_files=nothing, upload=nothing, finalize=nothing)
    monkeypatch.setattr(data, "_new_dataset", lambda *_args, **_kwargs: made)
    serve(fake_api, task())
    fake_api.on("tasks.get_all_ex", ToolError("connection lost"))
    (tmp_path / "x.txt").write_text("x")
    result = data.create_dataset("images", "team/vision", [str(tmp_path / "x.txt")])
    assert result["id"] == TASK
    assert "do not repeat" in result["warning"]
