"""The tools of version 0.3.0: what they ask the server for, and the shape of what they return."""

from unittest.mock import patch

import pytest
from fastmcp.exceptions import ToolError

from clearml_mcp import api, clearml_mcp
from clearml_mcp.server import MODE_ENV, Mode

A, B = "a" * 32, "b" * 32
PROJECT = {"id": "p" * 32, "name": "Team/Detection"}


def task(id_=A, **fields: object):
    """Build an experiment as the server returns it."""
    return {
        "id": id_,
        "name": "train",
        "status": "completed",
        "type": "training",
        "project": PROJECT,
        "created": "2026-01-01T00:00:00Z",
        **fields,
    }


@pytest.fixture
def server(fake_api):
    """Server with one project."""
    fake_api.on("projects.get_all_ex", {"projects": [PROJECT]})
    fake_api.on("tasks.get_all_ex", {"tasks": [task()]})
    fake_api.on("models.get_all_ex", {"models": []})
    return fake_api


def test_task_info(server):
    """Missing fields come back empty, not as an error."""
    server.on(
        "tasks.get_by_id", {"task": task(project=PROJECT["id"], comment="uses hf_" + "x" * 30)}
    )
    info = clearml_mcp.get_task_info(A)
    assert info["project"] == "Team/Detection"
    assert info["type"] == "training"
    assert info["tags"] == []
    assert info["comment"] == "uses ***"


def test_a_wrong_id_is_an_error(server):
    """It must not look like an empty result."""
    with pytest.raises(ToolError, match="Not an experiment id"):
        clearml_mcp.get_task_info("task-1")
    assert not server.calls


def test_a_failing_server_is_an_error(server):
    """No data is not the same as no metrics."""
    server.on("tasks.get_all_ex", ToolError("refused"))
    for call in (
        clearml_mcp.list_tasks,
        lambda: clearml_mcp.get_task_metrics(A),
        lambda: clearml_mcp.compare_tasks([A]),
    ):
        with pytest.raises(ToolError, match="refused"):
            call()


def test_list_filters_on_the_server_and_hides_archived(server):
    """Archived experiments show up only when asked for."""
    rows = clearml_mcp.list_tasks(project_name="Team/Detection", status="failed", tags=["x", "-y"])
    assert rows == [
        {
            "id": A,
            "name": "train",
            "status": "completed",
            "project": "Team/Detection",
            "created": "2026-01-01T00:00:00Z",
            "tags": [],
        }
    ]
    sent = server.sent("tasks.get_all_ex")[0]
    assert sent["project"] == [PROJECT["id"]]
    assert sent["status"] == ["failed"]
    assert sent["tags"] == ["x", "-y"]
    assert sent["system_tags"] == ["-archived"]
    assert sent["order_by"][0] == "-created"
    clearml_mcp.list_tasks(include_archived=True)
    assert "system_tags" not in server.sent("tasks.get_all_ex")[1]


def test_an_unknown_project_is_an_error(server):
    """A typo must not look like an empty project."""
    server.on("projects.get_all_ex", {"projects": []})
    with pytest.raises(ToolError, match="No project named"):
        clearml_mcp.list_tasks(project_name="Teem")


@pytest.mark.parametrize(
    ("limit", "offset", "expected"),
    [(3, 0, [0, 1, 2]), (3, 3, [3, 4, 5]), (3, 2, [2, 3, 4]), (4, 7, [7, 8, 9]), (5, 20, [])],
)
def test_any_offset_gives_the_right_window(server, limit, offset, expected):
    """The server only knows whole pages."""
    ids = [f"{n:032x}" for n in range(10)]
    server.on(
        "tasks.get_all_ex",
        lambda page, page_size, **_: {
            "tasks": [task(i) for i in ids[page * page_size : (page + 1) * page_size]]
        },
    )
    assert [t["id"] for t in clearml_mcp.list_tasks(limit=limit, offset=offset)] == [
        ids[i] for i in expected
    ]


def test_search_is_literal_and_ignores_case(server):
    """The server takes a regular expression, in which a dot matches anything."""
    clearml_mcp.search_tasks("yolo.v8[", project_name="Team/Detection")
    sent = server.sent("tasks.get_all_ex")[0]
    assert sent["_any_"] == {
        "fields": ["name", "comment", "tags"],
        "pattern": r"(?i)yolo\.v8\[",
    }
    clearml_mcp.find_experiment_in_project("Team/Detection", "a.b")
    assert server.sent("tasks.get_all_ex")[1]["name"] == r"(?i)a\.b"
    clearml_mcp.find_project_by_pattern("a.b")
    assert server.sent("projects.get_all_ex")[-1]["name"] == r"(?i)a\.b"


def test_parameters_are_grouped_and_masked(server):
    """A name with a slash becomes a level of its own, as in the SDK."""
    params = {
        "Args": {"lr": {"value": "0.1"}, "db_password": {"value": "hunter2"}},
        "General": {"model/depth": {"value": "3"}},
    }
    server.on("tasks.get_by_id", {"task": task(hyperparams=params)})
    assert clearml_mcp.get_task_parameters(A) == {
        "Args": {"lr": "0.1", "db_password": "***"},
        "General": {"model": {"depth": "3"}},
    }


def test_metrics_are_the_exact_values_of_the_server(server):
    """Reading the curve instead would give averages of a long run."""
    event = {
        "metric": "loss",
        "variant": "val",
        "value": 0.3,
        "min_value": 0.1,
        "max_value": 9.0,
        "count": 10_000,
    }
    server.on("tasks.get_all_ex", {"tasks": [task(last_metrics={"m": {"v": event}})]})
    values = {"last_value": 0.3, "min_value": 0.1, "max_value": 9.0, "iterations": 10_000}
    assert clearml_mcp.get_task_metrics(A) == {"loss": {"val": values}}
    assert clearml_mcp.compare_tasks([A], ["loss"])[A]["metrics"] == {"loss": {"val": values}}
    assert clearml_mcp.compare_tasks([A], ["other"])[A]["metrics"] == {}


def test_artifacts(server):
    """The timestamp is readable, and credentials in an address are masked."""
    artifact = {
        "key": "report",
        "type": "custom",
        "mode": "output",
        "uri": "https://user:pw@host/report",
        "content_size": 5,
        "hash": "h",
        "timestamp": 1_767_225_600,
    }
    server.on("tasks.get_by_id", {"task": task(execution={"artifacts": [artifact]})})
    assert clearml_mcp.get_task_artifacts(A) == {
        "report": {
            "type": "custom",
            "mode": "output",
            "url": "https://***@host/report",
            "size": 5,
            "hash": "h",
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
    }


def test_models_of_an_experiment(server):
    """A model that was deleted since is left out."""
    models = {"input": [{"model": A}], "output": [{"model": B}, {"model": "c" * 32}]}
    server.on("tasks.get_by_id", {"task": task(models=models)})
    server.on(
        "models.get_all_ex",
        {
            "models": [
                {"id": i, "name": i[0], "uri": "s3://b/x", "framework": "PyTorch"} for i in (A, B)
            ]
        },
    )
    info = clearml_mcp.get_model_info(A)
    assert [m["name"] for m in info["input"]] == ["a"]
    assert [m["name"] for m in info["output"]] == ["b"]
    assert info["output"][0]["url"] == "s3://b/x"
    assert clearml_mcp.get_model_artifacts(A)["output_models"] == info["output"]


def test_list_models(server):
    """Archived models are left out, and the limit is respected."""
    model = {"id": A, "name": "m", "project": PROJECT, "framework": "ONNX", "task": {"id": B}}
    server.on("models.get_all_ex", {"models": [model] * 3})
    rows = clearml_mcp.list_models(project_name="Team/Detection", limit=2)
    assert len(rows) == 2
    assert rows[0] == {
        "id": A,
        "name": "m",
        "project": "Team/Detection",
        "framework": "ONNX",
        "tags": [],
        "task_id": B,
    }
    assert server.sent("models.get_all_ex")[0]["system_tags"] == ["-archived"]


def test_projects(server):
    """Only the id and the name."""
    assert clearml_mcp.list_projects() == [PROJECT]


def test_project_stats_count_archived_apart(server):
    """After a clean-up the archived ones must not look active."""
    server.on(
        "tasks.get_all_ex",
        {"tasks": [task(), task(status="failed"), task(system_tags=["archived"], type="testing")]},
    )
    assert clearml_mcp.get_project_stats("Team/Detection") == {
        "project_name": "Team/Detection",
        "total_tasks": 2,
        "status_breakdown": {"completed": 1, "failed": 1},
        "task_types": ["training"],
        "archived_tasks": 1,
    }


@patch.object(clearml_mcp.mcp, "run")
class TestMain:
    """Starting the server."""

    def test_applies_the_mode_and_runs_without_connecting(self, mock_run, monkeypatch):
        """Tools the mode forbids are hidden first, and a VPN that is down cannot delay or prevent the start."""
        monkeypatch.setenv(MODE_ENV, "read")
        with (
            patch("clearml_mcp.clearml_mcp.apply_mode") as mock_apply,
            patch.object(api, "get_session") as session,
        ):
            clearml_mcp.main()

        mock_apply.assert_called_once_with(clearml_mcp.mcp, Mode.READ)
        session.assert_not_called()
        mock_run.assert_called_once_with(transport="stdio", show_banner=False)

    def test_an_invalid_mode_stops_the_start(self, mock_run, monkeypatch):
        """Guessing a mode could allow more than the user wanted."""
        monkeypatch.setenv(MODE_ENV, "raed")

        with pytest.raises(SystemExit, match="raed"):
            clearml_mcp.main()

        mock_run.assert_not_called()
