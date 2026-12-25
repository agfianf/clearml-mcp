"""What the clean-up tools must never touch, and what they report about the rest."""

import json
import re
from pathlib import Path

import pytest
import requests
from fastmcp.exceptions import ToolError

from clearml_mcp import api, cleanup, organize
from clearml_mcp.selection import ExperimentFilter

PROJECT = {"id": "p" * 32, "name": "Team/Detection"}


def task_id(n):
    """Build a valid experiment id."""
    return f"{n:032x}"


def task(n, status="completed", *, archived=True, tags=(), system=(), artifacts=(), **extra):
    """Build an experiment the way get_all_ex returns it."""
    return {
        "id": task_id(n),
        "name": f"exp {n}",
        "status": status,
        "tags": list(tags),
        "system_tags": [*system, *(["archived"] if archived else [])],
        "last_update": "2026-01-01T00:00:00.000000+00:00",
        "project": PROJECT,
        "execution": {"artifacts": list(artifacts)},
        **extra,
    }


def path_of(n, file):
    """Address of a file that experiment n wrote, in the layout of the SDK."""
    return f"s3://minio:9000/b/Team/exp {n}.{task_id(n)}/{file}"


def artifact(key, uri=None, n=1, **extra):
    """Build an output artifact, by default a file that experiment n wrote."""
    return {
        "key": key,
        "mode": "output",
        "type": "custom",
        "uri": uri or path_of(n, f"artifacts/{key}"),
        "content_size": 10,
        **extra,
    }


def _owner(model):
    return (model.get("task") or {}).get("id")


class Storage:
    """Deletes like the ClearML server does (task_cleanup.py), and records which files are gone."""

    def __init__(self, api):
        """Attach to the fake API."""
        self.api = api
        self.gone = set()

    def inputs(self):
        """Ids of all models that some experiment takes as input."""
        return {
            i["model"] for t in self.api.tasks for i in (t.get("models") or {}).get("input") or []
        }

    def delete_tasks(self, ids, force, delete_output_models, delete_external_artifacts):
        """tasks.delete_many and tasks.reset_many."""
        done, failed = [], []
        for id_ in ids:
            found = next(t for t in self.api.tasks if t["id"] == id_)
            listed = {o["model"] for o in (found.get("models") or {}).get("output") or []}
            outputs = [m for m in self.api.models if _owner(m) == id_ or m["id"] in listed]
            published_child = any(
                t["status"] == "published" and (t.get("parent") or {}).get("id") == id_
                for t in self.api.tasks
            )
            if not force and (published_child or any(m["ready"] for m in outputs)):
                failed.append({"id": id_, "error": {"msg": "use force=True"}})
                continue
            drafts = [m for m in outputs if not m["ready"] and m["id"] not in self.inputs()]
            urls = {
                "artifact_urls": [
                    a["uri"] for a in found["execution"]["artifacts"] if a["mode"] == "output"
                ],
                "model_urls": [m["uri"] for m in drafts],
            }
            if delete_output_models:
                self.api.models = [m for m in self.api.models if m not in drafts]
                for kept in outputs:
                    kept["task"] = None
            if delete_external_artifacts:
                self.gone |= {*urls["artifact_urls"], *urls["model_urls"]}
            self.api.tasks = [t for t in self.api.tasks if t["id"] != id_]
            done.append({"id": id_, "urls": urls})
        return {"succeeded": done, "failed": failed}

    def delete_models(self, ids, force=False, delete_external_artifacts=True):
        """models.delete_many, which deletes the files unless it is told not to."""
        found = [m for m in self.api.models if m["id"] in ids]
        self.api.models = [m for m in self.api.models if m["id"] not in ids]
        if delete_external_artifacts:
            self.gone |= {m["uri"] for m in found}
        return {"succeeded": [{"id": m["id"], "url": m["uri"]} for m in found], "failed": []}


@pytest.fixture
def server(fake_api, monkeypatch):
    """Fake server holding a changeable list of experiments and models."""
    fake_api.tasks = []
    fake_api.models = []
    fake_api.storage = Storage(fake_api)

    def get_tasks(**query):
        found = [t for t in fake_api.tasks if "id" not in query or t["id"] in query["id"]]
        if "parent" in query:
            found = [t for t in found if (t.get("parent") or {}).get("id") in query["parent"]]
        if "status" in query:
            found = [t for t in found if t["status"] in query["status"]]
        if "models.input.model" in query:
            found = [
                t
                for t in found
                if {i["model"] for i in (t.get("models") or {}).get("input") or []}
                & set(query["models.input.model"])
            ]
        start = query["page"] * query["page_size"]
        return {"tasks": found[start : start + query["page_size"]]}

    def get_models(**query):
        found = fake_api.models
        if "task" in query:
            found = [m for m in found if _owner(m) in query["task"]]
        for key in ("uri", "id"):
            if key in query:
                found = [m for m in found if m[key] in query[key]]
        return {"models": found if not query.get("page") else []}

    def delete_files(uris):
        fake_api.storage.gone |= set(uris)
        return {"files_deleted": len(uris), "files_left": []}

    fake_api.on("tasks.get_all_ex", get_tasks)
    fake_api.on("models.get_all_ex", get_models)
    fake_api.on("tasks.delete_many", fake_api.storage.delete_tasks)
    fake_api.on("tasks.reset_many", fake_api.storage.delete_tasks)
    fake_api.on("models.delete_many", fake_api.storage.delete_models)
    fake_api.on("tasks.edit", {"updated": 1})
    monkeypatch.setattr(cleanup, "delete_files", delete_files)
    return fake_api


def model(n, owner, **extra):
    """Build a model created by an experiment."""
    return {
        "id": f"{n:032x}",
        "name": f"model {n}",
        "uri": path_of(owner, f"models/{n}.pt"),
        "ready": False,
        "tags": [],
        "task": {"id": task_id(owner)},
        **extra,
    }


def carry_out(plan):
    """Apply a plan the way the assistant does after the user agreed."""
    return cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        (task(1, "in_progress"), "running"),
        (task(1, "queued"), "running"),
        (task(1, "published"), "published"),
        (task(1, tags=["Production"]), "protected tag"),
        (task(1, system=["dataset"]), "dataset"),
        (task(1, system=["pipeline"]), "pipeline"),
        (task(1, archived=False), "not archived"),
    ],
)
def test_guarded_experiments_are_left_out(server, item, reason):
    """Each safeguard keeps the experiment out of the plan and says why."""
    server.tasks = [item]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)])
    assert plan["will_delete"] == 0
    assert "plan_id" not in plan
    assert reason in plan["skipped"][0]["reason"]


@pytest.mark.parametrize("item", [task(1, "in_progress"), task(1, system=["dataset"])])
def test_some_safeguards_cannot_be_lifted(server, item):
    """Running experiments and datasets stay out whatever is allowed."""
    server.tasks = [item]
    plan = cleanup.plan_delete_experiments(
        task_ids=[task_id(1)], allow=["unarchived", "published", "protected"]
    )
    assert plan["will_delete"] == 0


@pytest.mark.parametrize(
    ("extra", "reason"),
    [({"ready": True}, "published model"), ({"tags": ["deployed"]}, "protected model")],
)
def test_experiment_of_a_guarded_model_is_left_out(server, extra, reason):
    """Deleting the experiment would take its model along, so the model's own protection counts."""
    server.tasks = [task(1)]
    server.models = [model(1, 1, **extra)]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)])
    assert plan["will_delete"] == 0
    assert reason in plan["skipped"][0]["reason"]


FILES = ["server", "client"]


@pytest.mark.parametrize("files", FILES)
def test_weights_that_a_remaining_model_uses_survive(server, files):
    """An artifact registered as a model of another experiment is still that model's file."""
    weights = artifact("best")
    server.tasks = [task(1, artifacts=[weights, artifact("log")])]
    server.models = [model(2, 9, uri=weights["uri"])]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], files=files)
    if files == "server":
        assert plan["will_delete"] == 0
        assert "must stay" in plan["skipped"][0]["reason"]
        return
    assert plan["files_that_stay"]["sample"] == [weights["uri"]]
    result = carry_out(plan)
    assert server.storage.gone == {path_of(1, "artifacts/log")}
    assert result["files_spared"][0]["uri"] == weights["uri"]


@pytest.mark.parametrize("files", FILES)
def test_kept_models_keep_an_artifact_that_is_their_file(server, files):
    """upload_artifact followed by register_model gives an artifact and a model with one file."""
    weights = artifact("best")
    server.tasks = [task(1, artifacts=[weights, artifact("log")])]
    server.models = [model(1, 1, uri=weights["uri"])]
    carry_out(cleanup.plan_delete_experiments(task_ids=[task_id(1)], keep_models=True, files=files))
    assert server.storage.gone == {path_of(1, "artifacts/log")}
    assert len(server.models) == 1


@pytest.mark.parametrize("files", FILES)
@pytest.mark.parametrize("why", ["input", "published"])
def test_files_of_models_the_server_keeps_survive(server, files, why):
    """The server keeps published models and inputs of other experiments, but not the artifact that is their file."""
    weights = artifact("best")
    kept = model(1, 1, uri=weights["uri"], ready=why == "published")
    server.tasks = [
        task(1, artifacts=[weights]),
        task(5, models={"input": [{"model": kept["id"]}]} if why == "input" else {}),
    ]
    server.models = [kept]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], files=files, allow=["published"])
    if "plan_id" in plan:
        carry_out(plan)
    assert server.storage.gone == set()
    assert server.models == [kept]


def test_model_continued_by_a_later_experiment_is_guarded(server):
    """The later experiment owns the model then, but the server deletes it with the first one too."""
    shared = model(1, 2, tags=["production"])
    server.tasks = [task(1, models={"output": [{"model": shared["id"]}]})]
    server.models = [shared]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)])
    assert plan["will_delete"] == 0
    assert "protected model" in plan["skipped"][0]["reason"]


@pytest.mark.parametrize("files", FILES)
def test_linked_files_are_never_deleted(server, files):
    """An artifact can be a mere link to a dataset that many experiments use."""
    server.tasks = [task(1, artifacts=[artifact("train", "s3://datasets/train.zip")])]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], files=files)
    if files == "client":
        assert "only linked" in carry_out(plan)["files_spared"][0]["why"]
    else:
        assert "must stay" in plan["skipped"][0]["reason"]
    assert server.storage.gone == set()


def test_file_in_the_folder_of_another_experiment_stays(server):
    """It is a link too, only to a place inside ClearML."""
    server.tasks = [task(1, artifacts=[artifact("base", path_of(7, "models/base.pt"))])]
    carry_out(cleanup.plan_delete_experiments(task_ids=[task_id(1)], files="client"))
    assert server.storage.gone == set()


def test_published_child_is_shown_even_when_another_safeguard_is_lifted(server):
    """Lifting one safeguard sends force, which would silence the server about the others."""
    server.tasks = [task(1, archived=False), task(2, "published", parent={"id": task_id(1)})]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], allow=["unarchived"])
    assert plan["will_delete"] == 0
    assert "published child" in plan["skipped"][0]["reason"]


def test_filter_cannot_lift_safeguards(server):
    """Lifting safeguards in bulk is refused."""
    with pytest.raises(ToolError, match="explicit ids"):
        cleanup.plan_delete_experiments(
            filter=ExperimentFilter(status=["created"]), allow=["published"]
        )
    assert not server.calls


def test_empty_filter_is_refused(server):
    """An empty filter would match the whole server."""
    with pytest.raises(ToolError, match="every experiment"):
        cleanup.plan_delete_experiments(filter=ExperimentFilter())
    assert not server.calls


def test_preview_changes_nothing_and_apply_deletes_exactly_that(server):
    """Only the previewed ids are deleted, without force."""
    server.tasks = [task(1), task(2, "published"), task(3)]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1), task_id(2), task_id(3)])
    assert not server.sent("tasks.delete_many")
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    sent = server.sent("tasks.delete_many")
    assert [s["ids"] for s in sent] == [[task_id(1), task_id(3)]]
    assert sent[0]["force"] is False
    assert result["delete_count"] == 2


def test_changes_after_the_preview_are_respected(server):
    """An experiment that was touched, published or started since the preview is spared."""
    server.tasks = [task(1), task(2), task(3)]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1), task_id(2), task_id(3)])
    server.tasks = [
        task(1),
        task(2, "published"),
        task(3, tags=["keep"], last_update="2026-06-01T00:00:00"),
    ]
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert server.sent("tasks.delete_many")[0]["ids"] == [task_id(1)]
    assert result["skipped"][0]["count"] == 2


def test_tag_added_without_touching_last_update_still_protects(server):
    """The safeguards run again when the plan is applied."""
    server.tasks = [task(1)]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)])
    server.tasks = [task(1, tags=["keep"])]
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["delete_count"] == 0
    assert not server.sent("tasks.delete_many")


def test_keeping_models_never_lets_the_server_delete_files(server):
    """The server deletes the files of kept models too, so then only artifact files go, from here."""
    server.tasks = [task(1, artifacts=[artifact("report")])]
    server.models = [model(1, 1)]
    carry_out(cleanup.plan_delete_experiments(task_ids=[task_id(1)], keep_models=True))
    sent = server.sent("tasks.delete_many")[0]
    assert sent["delete_external_artifacts"] is False
    assert sent["delete_output_models"] is False
    assert server.storage.gone == {path_of(1, "artifacts/report")}


def test_partial_failures_are_reported(server):
    """The server answers 200 with a list of failures, which must reach the user."""
    server.tasks = [task(1)]
    server.on(
        "tasks.delete_many",
        {"succeeded": [], "failed": [{"id": task_id(1), "error": {"msg": "has children"}}]},
    )
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)])
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["delete_count"] == 0
    assert result["failed"] == [{"id": task_id(1), "error": "has children"}]


def test_artifact_whose_file_stays_keeps_its_entry(server, monkeypatch):
    """Losing the entry would lose the only record of where the file is."""
    server.tasks = [task(1, artifacts=[artifact("a"), artifact("b"), artifact("c")])]
    server.on("tasks.edit", {"updated": 1})
    monkeypatch.setattr(
        cleanup,
        "delete_files",
        lambda _uris: {
            "files_deleted": 1,
            "files_left": [{"uri": path_of(1, "artifacts/b"), "error": "denied"}],
        },
    )
    plan = cleanup.plan_delete_artifacts(task_id(1), ["a", "b"])
    result = cleanup.apply_destructive_plan(plan["plan_id"], plan["confirm"])
    assert result["removed"] == ["a"]
    assert result["not_removed"] == ["b"]
    assert [a["key"] for a in server.sent("tasks.edit")[0]["execution"]["artifacts"]] == ["b", "c"]


def test_artifact_that_is_a_model_leaves_the_file(server):
    """Only the entry goes when a registered model points at the same file."""
    weights = artifact("best")
    server.tasks = [task(1, artifacts=[weights])]
    server.models = [model(1, 9, uri=weights["uri"], ready=True)]
    plan = cleanup.plan_delete_artifacts(task_id(1), ["best"])
    assert "model 1" in plan["will_remove"][0]["file_stays"]
    result = carry_out(plan)
    assert result["removed"] == ["best"]
    assert server.storage.gone == set()


def test_artifact_replaced_since_the_preview_is_spared(server):
    """The new upload has the same name and address but other content."""
    server.tasks = [task(1, artifacts=[artifact("a", hash="old")])]
    plan = cleanup.plan_delete_artifacts(task_id(1), ["a"])
    server.tasks = [task(1, artifacts=[artifact("a", hash="new")])]
    assert carry_out(plan)["not_removed"] == ["a"]
    assert server.storage.gone == set()


def test_model_in_use_is_left_out(server):
    """A model that an experiment takes as input is kept."""
    server.models = [model(1, 1), model(2, 1)]
    server.tasks = [task(5, models={"input": [{"model": server.models[0]["id"]}]})]
    plan = cleanup.plan_delete_models([m["id"] for m in server.models])
    assert plan["will_delete"] == 1
    assert "input of experiment" in plan["skipped"][0]["reason"]


def test_deleting_a_model_can_keep_its_file(server):
    """The server deletes the file by default, so it has to be told not to."""
    server.models = [model(1, 1), model(2, 1, uri=path_of(1, "models/1.pt"))]
    first = server.models[0]["id"]
    assert cleanup.plan_delete_models([first])["will_delete"] == 0
    result = carry_out(cleanup.plan_delete_models([first], files="keep"))
    assert result["deleted"] == 1
    assert server.storage.gone == set()


def test_model_file_that_is_an_artifact_is_left_out(server):
    """The artifact would point at nothing."""
    weights = artifact("best")
    server.tasks = [task(1, "published", artifacts=[weights])]
    server.models = [model(1, 9, uri=weights["uri"])]
    plan = cleanup.plan_delete_models([server.models[0]["id"]])
    assert plan["will_delete"] == 0
    assert "artifact of experiment" in plan["skipped"][0]["reason"]


def test_model_of_a_published_experiment_needs_the_published_safeguard(server):
    """Lifting the protected tag must not lift this one too."""
    server.tasks = [task(1, "published")]
    server.models = [model(1, 1, tags=["prod"])]
    plan = cleanup.plan_delete_models([server.models[0]["id"]], allow=["protected"])
    assert "published experiment" in plan["skipped"][0]["reason"]


def projects_named(*names: str):
    """Answer projects.get_all_ex from a list of names."""

    def answer(**query):
        rows = [{"id": n, "name": n} for n in names]
        if "id" in query:
            return {"projects": [r for r in rows if r["id"] in query["id"]]}
        return {"projects": [r for r in rows if re.search(query["name"], r["name"])]}

    return answer


@pytest.mark.parametrize(
    ("below", "problem"),
    [
        (["Old/.datasets", "New/.datasets"], "would stop half way"),
        (["Old/A", "Old/A/B", "Old/A/B/C"], "too deep"),
    ],
)
def test_merge_that_would_break_is_refused(fake_api, below, problem):
    """The server fails on a double name after it moved the experiments, and forgets deep levels."""
    fake_api.on("projects.get_all_ex", projects_named("Old", "New", *below))
    with pytest.raises(ToolError, match=problem):
        cleanup.plan_merge_projects("Old", "New")


def test_hidden_project_with_archived_versions_is_not_empty(fake_api):
    """The server counts only versions that are not archived."""
    fake_api.on("projects.get_all_ex", projects_named("Team/.datasets/cars"))
    fake_api.on("projects.validate_delete", {"tasks": 0, "datasets": 0, "models": 0})
    fake_api.on("tasks.get_all_ex", {"tasks": [{"id": task_id(1)}]})
    fake_api.on("models.get_all_ex", {"models": []})
    with pytest.raises(ToolError, match="not empty"):
        cleanup.plan_delete_project("Team/.datasets/cars")


def test_pipeline_steps_are_not_picked_by_a_filter(server):
    """Steps have no mark of their own, only their place or their parent."""
    server.tasks = [
        task(1, project={"id": "p", "name": "Team/.pipelines/train"}),
        task(2, parent={"id": task_id(9), "system_tags": ["pipeline"]}),
        task(3),
    ]
    plan = cleanup.plan_delete_experiments(
        filter=ExperimentFilter(name_contains="exp", archived=True)
    )
    assert [t["name"] for t in plan["sample"]] == ["exp 3"]


def test_filter_looks_past_the_first_thousand(server):
    """Conditions checked on this side must not hide matches behind older experiments."""
    server.tasks = [task(n, "failed", last_iteration=5) for n in range(1200)] + [
        task(5000, "failed")
    ]
    plan = cleanup.plan_delete_experiments(
        filter=ExperimentFilter(status=["failed"], archived=True, no_results=True)
    )
    assert [t["name"] for t in plan["sample"]] == ["exp 5000"]


def test_tag_preview_names_the_tags(server):
    """Removing the tag that protects from deletion must be visible in what the user confirms."""
    server.tasks = [task(1, archived=False, tags=["production"])]
    plan = organize.organize_experiments(
        "tag", filter=ExperimentFilter(name_contains="exp"), remove_tags=["production"]
    )
    assert "remove production" in plan["confirm"]
    assert "no longer protected" in plan["warning"]


def test_project_with_only_hidden_datasets_is_not_empty(fake_api):
    """A project can show zero experiments and still hold datasets."""
    fake_api.on(
        "projects.get_all_ex",
        lambda **q: {
            "projects": [{"id": "d", "name": "Team/Detection/.datasets/x"}]
            if q["name"].endswith("/")
            else [PROJECT]
        },
    )
    fake_api.on("projects.validate_delete", {"tasks": 0, "datasets": 0, "models": 0})
    with pytest.raises(ToolError, match="not empty"):
        cleanup.plan_delete_project("Team/Detection")


def test_archiving_by_filter_previews_and_spares_protected(server):
    """A filter gives a plan, and leaves running and protected experiments alone."""
    server.tasks = [
        task(1, archived=False),
        task(2, "in_progress", archived=False),
        task(3, archived=False, tags=["template"]),
    ]
    server.on("tasks.archive_many", lambda ids: {"succeeded": [{"id": i} for i in ids]})
    plan = organize.organize_experiments("archive", filter=ExperimentFilter(name_contains="exp"))
    assert plan["matched"] == 1
    assert not server.sent("tasks.archive_many")
    assert organize.apply_plan(plan["plan_id"], plan["confirm"])["changed"] == 1
    assert server.sent("tasks.archive_many")[0]["ids"] == [task_id(1)]


def test_move_refuses_an_unknown_project(fake_api):
    """The server would create the project of a typo."""
    fake_api.on("projects.get_all_ex", {"projects": []})
    with pytest.raises(ToolError, match="No project named"):
        organize.organize_experiments("move", task_ids=[task_id(1)], project="Teem/Detection")


def test_files_on_someones_disk_are_never_deleted(tmp_path):
    """A file:// address may name an unrelated file on this machine."""
    mine = tmp_path / "best.pt"
    mine.write_text("precious")
    result = cleanup.delete_files([mine.as_uri(), str(mine)])
    assert mine.exists()
    assert result["files_deleted"] == 0
    assert len(result["files_left"]) == 2


@pytest.mark.parametrize("files", FILES)
@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_a_model_goes_only_when_the_preview_said_so(server, files, order):
    """The server removes one by one and forgets that a model was in use once its user is gone."""
    made = model(1, 1)
    server.models = [made]
    server.tasks = [
        task(1, models={"output": [{"model": made["id"]}]}),
        task(2, models={"input": [{"model": made["id"]}]}),
    ]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(n) for n in order], files=files)
    assert plan["models_deleted_sample"] == ["model 1"]
    result = carry_out(plan)
    assert "models_kept" not in result
    assert server.models == []
    assert server.storage.gone == {made["uri"]}


def test_a_model_used_outside_the_plan_stays(server):
    """The preview and the result agree on it."""
    made = model(1, 1)
    server.models = [made]
    server.tasks = [task(1), task(2, models={"input": [{"model": made["id"]}]})]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)])
    assert (plan["models_deleted"], plan["models_that_stay"]) == (0, 1)
    assert carry_out(plan)["models_kept"] == ["model 1"]
    assert server.storage.gone == set()


def test_a_model_that_moved_to_another_experiment_blocks(server):
    """The old experiment still lists it, and the server would delete it with the old one."""
    moved = model(1, 2)
    server.models = [moved]
    server.tasks = [
        task(1, models={"output": [{"model": moved["id"]}]}),
        task(2, archived=False),
    ]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], files="client")
    assert "belongs to experiment" in plan["skipped"][0]["reason"]


def test_a_checkpoint_on_someones_disk_does_not_block(server):
    """The server ignores such an address, and a run without output_uri always has one."""
    server.tasks = [task(1)]
    server.models = [model(1, 1, uri="file:///home/me/best.pt")]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)])
    assert plan["will_delete"] == 1
    assert plan["files_that_stay"]["sample"] == ["file:///home/me/best.pt"]


def test_models_that_appeared_after_the_preview_are_spared(server):
    """Registering a model does not touch the experiment, so its own date says nothing."""
    server.tasks = [task(1)]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)])
    server.models = [model(1, 1)]
    result = carry_out(plan)
    assert result["delete_count"] == 0
    assert "other models" in result["skipped"][0]["reason"]
    assert server.models


def test_a_model_that_changed_after_the_preview_is_spared(server):
    """The user agreed to another file."""
    server.models = [model(1, 1)]
    plan = cleanup.plan_delete_models([server.models[0]["id"]])
    server.models = [model(1, 1, uri=path_of(1, "models/epoch99.pt"))]
    result = carry_out(plan)
    assert result["deleted"] == 0
    assert "changed" in result["skipped"][0]["reason"]


def test_a_model_of_a_running_experiment_is_left_out(server):
    """The next checkpoint would have nowhere to go."""
    server.tasks = [task(1, "in_progress")]
    server.models = [model(1, 1)]
    plan = cleanup.plan_delete_models([server.models[0]["id"]])
    assert "running" in plan["skipped"][0]["reason"]


def test_addresses_survive_a_failure_after_the_deletion(server):
    """The entries are gone by then, so the answer is the last place that knows the files."""
    server.tasks = [task(1, artifacts=[artifact("a")])]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], files="client")

    def delete_and_break(**payload):
        answer = server.storage.delete_tasks(**payload)
        server.on("models.get_all_ex", ToolError("server went away"))
        return answer

    server.on("tasks.delete_many", delete_and_break)
    result = carry_out(plan)
    assert result["delete_count"] == 1
    assert [f["uri"] for f in result["files_left"]] == [path_of(1, "artifacts/a")]


def test_a_storage_that_does_not_answer_is_tried_once(monkeypatch):
    """Waiting for it again with every file could take hours."""
    tried = []

    def never(uri):
        tried.append(uri)
        raise requests.Timeout("no answer")

    monkeypatch.setattr(api, "get_session", lambda: None)
    monkeypatch.setattr(cleanup, "SLOW_SECONDS", -1)
    monkeypatch.setattr(cleanup, "_delete_http", never)
    result = cleanup.delete_files([f"http://files/{n}" for n in range(20)])
    assert len(tried) == 1
    assert len(result["files_left"]) == 20


def shared_file(server):
    """Let experiment 2 register an artifact of experiment 1 as its model."""
    weights = artifact("weights")
    server.tasks = [task(1, artifacts=[weights]), task(2)]
    server.models = [model(1, 2, uri=weights["uri"])]
    return weights["uri"]


def test_a_file_goes_when_the_model_that_uses_it_goes_too(server):
    """The preview has to say so, and must not list it as staying."""
    uri = shared_file(server)
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1), task_id(2)], files="client")
    assert plan["file_locations"] == {"s3://minio:9000": 1}
    assert "files_that_stay" not in plan
    assert "files_spared" not in carry_out(plan)
    assert server.storage.gone == {uri}


def test_a_file_shown_as_staying_stays(server):
    """Even when the model that needed it was removed after the preview."""
    uri = shared_file(server)
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], files="client")
    assert plan["files_that_stay"]["sample"] == [uri]
    server.models = []
    result = carry_out(plan)
    assert result["files_spared"][0]["uri"] == uri
    assert server.storage.gone == set()


def test_a_deletion_that_answered_too_late_still_counts(server):
    """The experiments are gone, so their files would be orphaned."""
    server.tasks = [task(1, artifacts=[artifact("a")])]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], files="client")

    def delete_and_time_out(**payload):
        server.storage.delete_tasks(**payload)
        raise ToolError("read timed out")

    server.on("tasks.delete_many", delete_and_time_out)
    result = carry_out(plan)
    assert result["delete_count"] == 1
    assert "failed" not in result
    assert server.storage.gone == {path_of(1, "artifacts/a")}


def test_a_deletion_that_did_not_happen_keeps_the_files(server):
    """The addresses are reported, in case the server finishes later."""
    server.tasks = [task(1, artifacts=[artifact("a")])]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1)], files="client")
    server.on("tasks.delete_many", ToolError("read timed out"))
    result = carry_out(plan)
    assert (result["delete_count"], len(result["failed"])) == (0, 1)
    assert result["files_of_failed"] == [path_of(1, "artifacts/a")]
    assert server.storage.gone == set()


def test_a_model_deletion_that_answered_too_late_still_counts(server):
    """Same for the registry."""
    server.models = [model(1, 1)]
    plan = cleanup.plan_delete_models([server.models[0]["id"]])

    def delete_and_time_out(**payload):
        server.storage.delete_models(**payload)
        raise ToolError("read timed out")

    server.on("models.delete_many", delete_and_time_out)
    assert carry_out(plan)["deleted"] == 1
    assert server.storage.gone == {path_of(1, "models/1.pt")}


@pytest.mark.parametrize(("after", "count"), [("created", 1), ("completed", 0)])
def test_a_reset_that_answered_too_late(server, after, count):
    """A reset experiment is still there, as a draft."""
    server.tasks = [task(1, artifacts=[artifact("a")])]
    plan = cleanup.plan_reset_experiments([task_id(1)], files="client")

    def reset_and_time_out(**_payload):
        server.tasks = [task(1, after)]
        raise ToolError("read timed out")

    server.on("tasks.reset_many", reset_and_time_out)
    assert carry_out(plan)["reset_count"] == count
    assert len(server.storage.gone) == count


@pytest.mark.parametrize("files", FILES)
def test_a_model_that_was_trained_further_in_place(server, files):
    """Experiment 2 has the model as input and as output, so the server keeps it and takes its owner off."""
    made = model(1, 1)
    refs = [{"model": made["id"]}]
    server.models = [made]
    server.tasks = [task(1), task(2, models={"input": refs, "output": refs})]
    plan = cleanup.plan_delete_experiments(task_ids=[task_id(1), task_id(2)], files=files)
    assert plan["models_deleted"] == 0
    assert carry_out(plan)["models_kept"] == ["model 1"]
    assert server.storage.gone == set()


def refuse_all(uris):
    """Storage that deletes nothing."""
    return {"files_deleted": 0, "files_left": [{"uri": u, "error": "denied"} for u in uris]}


def test_no_artifact_entry_is_lost_when_many_files_stay(server, monkeypatch):
    """The list in the answer is cut, but the decision needs all of it."""
    names = [f"a{n}" for n in range(60)]
    server.tasks = [task(1, artifacts=[artifact(n) for n in names])]
    monkeypatch.setattr(cleanup, "delete_files", refuse_all)
    result = carry_out(cleanup.plan_delete_artifacts(task_id(1), names))
    assert result["removed"] == []
    assert server.sent("tasks.edit") == []
    assert (len(result["files_left"]), result["files_left_count"]) == (50, 60)


@pytest.mark.parametrize(("files", "key"), [("client", "files_left"), ("keep", "files_kept")])
def test_every_address_that_stays_behind_is_recorded(server, monkeypatch, files, key):
    """The experiments are gone, so a cut list would orphan the rest."""
    server.tasks = [task(1, artifacts=[artifact(f"a{n}") for n in range(60)])]
    monkeypatch.setattr(cleanup, "delete_files", refuse_all)
    result = carry_out(cleanup.plan_delete_experiments(task_ids=[task_id(1)], files=files))
    assert len(result[key]) == 50
    saved = json.loads(Path(result[f"{key}_complete_list"]).read_text(encoding="utf-8"))
    assert len(saved) == result[f"{key}_count"] == 60


def test_merge_that_stops_while_moving_archived_items_says_so(fake_api):
    """Afterwards nothing tells which project an experiment came from."""
    ids = {"Old": "1" * 32, "New": "2" * 32}

    def projects(**query):
        wanted = [n for n in ids if query.get("name") == f"^{n}$"]
        return {"projects": [{"id": ids[n], "name": n} for n in wanted]}

    def tasks(**query):
        size = query["page_size"]
        found = [{"id": task_id(n)} for n in range(150)] if size > 1 else []
        return {"tasks": found}

    def move(ids, **_payload):
        if len(ids) < 100:
            raise ToolError("tasks.move failed")
        return {}

    fake_api.on("projects.get_all_ex", projects)
    fake_api.on("projects.validate_delete", {})
    fake_api.on("tasks.get_all_ex", tasks)
    fake_api.on("models.get_all_ex", {"models": []})
    fake_api.on("tasks.move", move)
    with pytest.raises(ToolError, match="100 archived items were moved"):
        carry_out(cleanup.plan_merge_projects("Old", "New"))
