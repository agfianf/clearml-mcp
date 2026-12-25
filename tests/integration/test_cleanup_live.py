"""Clean-up against a real server: what is deleted, what survives."""

import time

import pytest
import requests
from clearml import OutputModel, StorageManager, Task
from fastmcp.exceptions import ToolError

from clearml_mcp import api, cleanup, data, organize, selection
from clearml_mcp.selection import ExperimentFilter

pytestmark = pytest.mark.integration


def make(project, name="exp one", *, artifacts=(), weights=None, status="completed"):
    """Create a finished experiment with real files on the file server."""
    task = Task.create(project_name=project, task_name=name)
    if status == "created":
        return task
    task.mark_started()
    for key in artifacts:
        task.upload_artifact(key, {"key": key}, wait_on_upload=True)
    if weights:
        task.output_uri = "http://127.0.0.1:58081"
        OutputModel(task=task, name=f"{name} model").update_weights(
            str(weights), auto_delete_file=False, async_enable=False
        )
    task.flush(wait_for_uploads=True)
    task.mark_completed()
    return task


def state(task_id):
    """Fetch an experiment, or None once it is gone."""
    found = api.call(
        "tasks.get_all_ex",
        id=[task_id],
        only_fields=["id", "status", "system_tags", "execution.artifacts"],
        search_hidden=True,
    )["tasks"]
    return found[0] if found else None


def reachable(uri):
    """Whether the file is still on the file server."""
    return requests.get(
        uri, headers={"Authorization": f"Bearer {api.get_session().token}"}, timeout=10
    ).ok


def gone_within(uri, seconds=60):
    """Wait for the server's background deletion."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not reachable(uri):
            return True
        time.sleep(2)
    return False


@pytest.fixture
def weights(tmp_path):
    """Create a small weights file."""
    path = tmp_path / "best.pt"
    path.write_text("weights")
    return path


def test_archive_then_delete_removes_files(project_name, weights):
    """The normal route: refuse, archive, preview, delete, files gone."""
    task = make(project_name, artifacts=["report"], weights=weights)
    refused = cleanup.plan_delete_experiments(task_ids=[task.id])
    assert refused["will_delete"] == 0

    organize.organize_experiments("archive", task_ids=[task.id])
    plan = cleanup.plan_delete_experiments(task_ids=[task.id])
    assert plan["will_delete"] == 1
    assert plan["models_deleted"] == 1
    uri = state(task.id)["execution"]["artifacts"][0]["uri"]
    assert reachable(uri)

    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["delete_count"] == 1
    assert result["files_handed_to_server"] == 2
    assert state(task.id) is None
    assert gone_within(uri)


def test_published_and_archived_survives(project_name):
    """The server itself would delete this one without any force flag."""
    task = make(project_name)
    api.call("tasks.publish_many", ids=[task.id])
    organize.organize_experiments("archive", task_ids=[task.id])
    plan = cleanup.plan_delete_experiments(
        filter=ExperimentFilter(project=project_name, archived=True)
    )
    assert plan["will_delete"] == 0
    assert "published" in plan["skipped"][0]["reason"]
    lifted = cleanup.plan_delete_experiments(task_ids=[task.id], allow=["published"])
    assert cleanup.apply_destructive_plan(lifted["plan_id"], lifted["confirm"])["delete_count"] == 1


def test_keep_models_keeps_their_files(project_name, weights):
    """The model and its weights outlive the experiment, the artifact file does not."""
    task = make(project_name, artifacts=["report"], weights=weights)
    model = api.call("models.get_all_ex", task=[task.id], only_fields=["id", "uri"])["models"][0]
    uri = state(task.id)["execution"]["artifacts"][0]["uri"]
    plan = cleanup.plan_delete_experiments(
        task_ids=[task.id], keep_models=True, allow=["unarchived"]
    )
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["files_deleted"] == 1
    assert not reachable(uri)
    time.sleep(5)
    assert reachable(model["uri"])
    assert api.call("models.get_all_ex", id=[model["id"]], only_fields=["id"])["models"]


def test_delete_one_artifact_of_a_finished_experiment(project_name):
    """The server refuses this through its own endpoint, the tool must still do it."""
    task = make(project_name, artifacts=["keep_me", "drop_me"])
    uris = {a["key"]: a["uri"] for a in state(task.id)["execution"]["artifacts"]}
    plan = cleanup.plan_delete_artifacts(task.id, ["drop_me"])
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["removed"] == ["drop_me"]
    assert [a["key"] for a in state(task.id)["execution"]["artifacts"]] == ["keep_me"]
    assert state(task.id)["status"] == "completed"
    assert not reachable(uris["drop_me"])
    assert reachable(uris["keep_me"])


def test_reset_makes_a_draft(project_name):
    """A reset experiment is a draft without its artifacts."""
    task = make(project_name, artifacts=["report"])
    plan = cleanup.plan_reset_experiments([task.id])
    assert cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])["reset_count"] == 1
    after = state(task.id)
    assert after["status"] == "created"
    assert not (after.get("execution") or {}).get("artifacts")


def test_delete_model(project_name, weights):
    """A model in use is refused, a free one goes with its file."""
    task = make(project_name, weights=weights)
    model = api.call("models.get_all_ex", task=[task.id], only_fields=["id", "uri"])["models"][0]
    user = api.call(
        "tasks.create",
        name="uses it",
        type="testing",
        models={"input": [{"name": "in", "model": model["id"]}]},
    )["id"]
    assert "is an input" in cleanup.plan_delete_models([model["id"]])["skipped"][0]["reason"]
    api.call("tasks.delete_many", ids=[user])
    plan = cleanup.plan_delete_models([model["id"]])
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["deleted"] == 1
    assert not reachable(model["uri"])


def test_filters_match_what_they_say(project_name, monkeypatch):
    """Age, results, tags and archive state select on the server as documented."""
    draft = make(project_name, "Clone Of Clone Of x", status="created")
    done = make(project_name, "done one", artifacts=["report"])

    def ids(**conditions):
        return {
            t["id"]
            for t in selection.select(ExperimentFilter(project=project_name, **conditions))[0]
        }

    assert ids() == {draft.id, done.id}
    assert ids(older_than_days=1) == set()
    assert ids(no_results=True) == {draft.id}
    assert ids(archived=True) == set()
    organize.organize_experiments("tag", task_ids=[done.id], add_tags=["a", "b"])
    assert ids(tags=["a", "b"]) == {done.id}
    assert ids(tags=["a", "zz"]) == set()
    assert ids(exclude_tags=["A"]) == {draft.id}
    audit = organize.audit_project(project_name)
    assert audit["findings"]["copies_of_copies"]["count"] == 1
    assert audit["active_experiments"] == 2
    monkeypatch.setattr(selection, "_cutoff", lambda _days: "2099-01-01T00:00:00")
    assert ids(older_than_days=1) == {draft.id, done.id}


def test_projects_move_merge_and_delete(project_name):
    """Archived experiments survive a merge, which the server's own merge would strand."""
    source, target = f"{project_name}/old", f"{project_name}/new"
    active, archived = make(source, "active one"), make(source, "archived one")
    organize.create_project(target)
    organize.organize_experiments("archive", task_ids=[archived.id])
    with pytest.raises(ToolError, match="not empty"):
        cleanup.plan_delete_project(source)
    plan = cleanup.plan_merge_projects(source, target)
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["moved_items"] == 2
    target_id = api.resolve_project(target)["id"]
    assert {
        api.ref_id(t["project"]) for t in api.get_tasks([active.id, archived.id], ["project"])
    } == {target_id}

    renamed = organize.update_project(target, new_name="renamed", move_under="")
    assert renamed["name"] == "renamed"
    assert api.resolve_project("renamed")["id"] == target_id
    organize.update_project("renamed", new_name="final", move_under=project_name)

    organize.create_project(f"{project_name}/void/deeper")
    assert f"{project_name}/void" in {
        p["name"] for p in organize.audit_workspace(name_contains=project_name)["empty"]
    }
    plan = cleanup.plan_delete_project(f"{project_name}/void")
    cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert api.find_project(f"{project_name}/void/deeper") is None


def test_weights_shared_with_a_remaining_model_survive(project_name, weights):
    """The same file is registered a second time, so neither way of deleting may take it."""
    task = make(project_name, artifacts=["report"], weights=weights)
    model = api.call("models.get_all_ex", task=[task.id], only_fields=["id", "uri"])["models"][0]
    twin = api.call("models.create", name="twin model", uri=model["uri"], ready=False)["id"]

    single = cleanup.plan_delete_models([model["id"]])
    assert "shares its file" in single["skipped"][0]["reason"]
    kept = cleanup.plan_delete_models([model["id"]], files="keep")
    assert cleanup.apply_destructive_plan(kept["plan_id"], kept["confirm"])["deleted"] == 1
    time.sleep(15)
    assert reachable(model["uri"])

    api.call(
        "tasks.edit",
        task=task.id,
        force=True,
        execution={
            "artifacts": [
                *state(task.id)["execution"]["artifacts"],
                {"key": "w", "type": "custom", "mode": "output", "uri": model["uri"]},
            ]
        },
    )
    refused = cleanup.plan_delete_experiments(task_ids=[task.id], allow=["unarchived"])
    assert "must stay" in refused["skipped"][0]["reason"]
    plan = cleanup.plan_delete_experiments(task_ids=[task.id], allow=["unarchived"], files="client")
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["files_deleted"] == 1
    assert result["files_spared"][0]["uri"] == model["uri"]
    assert reachable(model["uri"])
    assert api.call("models.get_all_ex", id=[twin], only_fields=["id"])["models"]


def test_steps_of_a_pipeline_are_not_picked_by_a_filter(project_name):
    """A step in a normal project is known only by its parent."""
    controller = make(project_name, "the controller")
    api.call("tasks.edit", task=controller.id, force=True, system_tags=["pipeline"])
    step, other = make(project_name, "a step"), make(project_name, "on its own")
    api.call("tasks.edit", task=step.id, force=True, parent=controller.id)
    found, _ = selection.select(ExperimentFilter(project=project_name))
    assert {t["id"] for t in found} == {other.id}


def test_published_child_blocks_deleting_the_parent(project_name):
    """Lifting 'unarchived' sends force to the server, which then says nothing about the child."""
    parent, child = make(project_name, "the parent"), make(project_name, "the child")
    api.call("tasks.edit", task=child.id, force=True, parent=parent.id)
    api.call("tasks.publish_many", ids=[child.id])
    plan = cleanup.plan_delete_experiments(task_ids=[parent.id], allow=["unarchived"])
    assert "published child" in plan["skipped"][0]["reason"]


def test_merge_with_a_double_subproject_is_refused(project_name):
    """The server would fail after it moved the experiments."""
    for name in ("old/same", "new/same"):
        organize.create_project(f"{project_name}/{name}")
    with pytest.raises(ToolError, match="same"):
        cleanup.plan_merge_projects(f"{project_name}/old", f"{project_name}/new")


def in_bucket(uri):
    """Whether the object is in the bucket."""
    return StorageManager.exists_file(uri)


def test_files_in_a_bucket(project_name, bucket, weights):
    """Upload, download and delete in S3 storage with the credentials of clearml.conf, with names that need quoting."""
    task = Task.create(project_name=project_name, task_name="run ü with spaces")
    task.output_uri = bucket
    task.mark_started()
    task.upload_artifact("eval report", {"a": 1}, wait_on_upload=True)
    OutputModel(task=task, name="the model").update_weights(
        str(weights), auto_delete_file=False, async_enable=False
    )
    task.flush(wait_for_uploads=True)
    task.mark_completed()
    data.upload_artifact(task.id, "summary é", content={"map": 0.5})
    assert "0.5" in data.download_artifact(task.id, "summary é")["preview"]
    uris = {a["key"]: a["uri"] for a in state(task.id)["execution"]["artifacts"]}
    model = api.call("models.get_all_ex", task=[task.id], only_fields=["id", "uri"])["models"][0]
    assert all(u.startswith(bucket) and in_bucket(u) for u in [*uris.values(), model["uri"]])

    plan = cleanup.plan_delete_artifacts(task.id, ["summary é"])
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["files_deleted"] == 1, result
    assert not in_bucket(uris["summary é"])

    plan = cleanup.plan_delete_experiments(task_ids=[task.id], allow=["unarchived"], files="client")
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["files_deleted"] == 2, result
    assert not in_bucket(uris["eval report"])
    assert not in_bucket(model["uri"])


@pytest.mark.parametrize("files", ["server", "client"])
def test_experiment_and_the_one_that_uses_its_model_go_together(project_name, weights, files):
    """In whatever order they are named, the model goes as the preview says."""
    maker = make(project_name, "the maker", weights=weights)
    made = api.call("models.get_all_ex", task=[maker.id], only_fields=["id", "uri"])["models"][0]
    user = make(project_name, "the user", status="created")
    api.call("tasks.edit", task=user.id, models={"input": [{"name": "in", "model": made["id"]}]})
    alone = cleanup.plan_delete_experiments(task_ids=[maker.id], allow=["unarchived"])
    assert (alone["models_deleted"], alone["models_that_stay"]) == (0, 1)
    plan = cleanup.plan_delete_experiments(
        task_ids=[maker.id, user.id], allow=["unarchived"], files=files
    )
    assert plan["models_deleted"] == 1
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["delete_count"] == 2
    assert "models_kept" not in result
    assert gone_within(made["uri"])


def test_reset_keeps_a_model_that_is_in_use(project_name, weights):
    """The preview of a reset counts models like that of a deletion."""
    maker = make(project_name, "the maker", weights=weights)
    made = api.call("models.get_all_ex", task=[maker.id], only_fields=["id", "uri"])["models"][0]
    user = make(project_name, "the user", status="created")
    api.call("tasks.edit", task=user.id, models={"input": [{"name": "in", "model": made["id"]}]})
    plan = cleanup.plan_reset_experiments([maker.id])
    assert plan["models_that_stay"] == 1
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["models_kept"] == ["the maker model"]
    time.sleep(12)
    assert reachable(made["uri"])


@pytest.mark.parametrize("listed", [True, False])
def test_a_model_trained_further_in_place(project_name, weights, listed):
    """The server takes the owner off a model that the experiment has as input and output. After that it only goes with a maker that lists it."""
    maker = make(project_name, "the maker", weights=weights)
    made = api.call("models.get_all_ex", task=[maker.id], only_fields=["id", "uri"])["models"][0]
    if not listed:
        api.call("tasks.edit", task=maker.id, force=True, models={"output": []})
    trainer = make(project_name, "the trainer", status="created")
    refs = [{"name": "weights", "model": made["id"]}]
    api.call("tasks.edit", task=trainer.id, models={"input": refs, "output": refs})
    plan = cleanup.plan_delete_experiments(
        task_ids=[maker.id, trainer.id], allow=["unarchived"], files="client"
    )
    assert plan["models_deleted"] == int(listed)
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["delete_count"] == 2
    assert result.get("models_kept", []) == ([] if listed else ["the maker model"])
    assert reachable(made["uri"]) is not listed
