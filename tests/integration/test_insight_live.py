"""The read tools against a real ClearML server."""

import hashlib
import uuid
from collections.abc import Iterator

import numpy as np
import pytest
from clearml import Task
from fastmcp import Client
from fastmcp.exceptions import ToolError

from clearml_mcp import api, clearml_mcp, insight

pytestmark = pytest.mark.integration

LOG_START = 1_700_000_000_000
STEPS = 500


def _delete_project(name: str) -> None:
    project = api.resolve_project(name)["id"]
    api.call("projects.delete", project=project, force=True, delete_contents=True)


@pytest.fixture
def scratch(project_name: str) -> Iterator[str]:
    """Name of a project that is deleted after the test."""
    yield project_name
    _delete_project(project_name)


def _create(project: str, name: str, **options) -> Task:
    return Task.create(project_name=project, task_name=name, task_type="training", **options)


def _run(task: Task, best: float) -> None:
    """Report what a training run reports: a curve that rises to best and then falls, plus a log, a plot and an image."""
    task.mark_started(force=True)
    logger = task.get_logger()
    for step in range(STEPS):
        height = 1 - abs(step - 400) / 400
        logger.report_scalar("mAP@0.5", "val.box", best * height, step)
        logger.report_scalar("loss", "train", 1 / (step + 1), step)
        logger.report_scalar("loss", "val", 2 / (step + 1), step)
    logger.report_single_value("final", best)
    logger.report_table("confusion", "val", iteration=0, table_plot=[["a", "b"], [1, 2]])
    for variant in ("one", "two"):
        logger.report_image(
            "samples", variant, iteration=1, image=np.zeros((8, 8, 3), dtype="uint8")
        )
    task.flush(wait_for_uploads=True)
    task.mark_completed()


def _log(task_id: str, count: int) -> None:
    """Write numbered log records, ten of them at every moment."""
    for number in range(count):
        api.call(
            "events.add",
            type="log",
            task=task_id,
            timestamp=LOG_START + number // 10,
            level="INFO",
            worker="w",
            msg=f"line {number}",
        )


@pytest.fixture(scope="module")
def runs() -> Iterator[dict[str, str]]:
    """Three finished runs that differ a little, and a draft, in a project of their own."""
    api.get_session()
    project = f"itest/insight-{uuid.uuid4().hex[:8]}"
    options = {
        "repo": "https://user:hunter2@github.com/a/b.git",
        "branch": "main",
        "script": "train.py",
        "docker": "python:3.12",
        "add_task_init_call": False,
    }
    ids = {"project": project}
    for name, best, packages in (
        ("low", 0.5, ["numpy==1.26", "torch"]),
        ("high", 0.9, ["numpy==2.0", "torch"]),
        ("middle", 0.7, ["numpy==1.26", "torch"]),
    ):
        task = _create(
            project,
            name,
            packages=packages,
            docker_args=f"-e AWS_SECRET_ACCESS_KEY=hunter2-{name} --ipc=host",
            **options,
        )
        task.set_parameters({"General/lr": best / 10, "General/seed": 1, "General/api_key": name})
        task.set_configuration_object("model", config_text=f"depth: {best}\npassword: hunter2\n")
        _run(task, best)
        ids[name] = task.id
    ids["draft"] = _create(project, "draft").id
    nested = _create(f"{project}/nested", "nested")
    _run(nested, 0.95)
    ids["nested"] = nested.id
    yield ids
    _delete_project(project)


def test_server_info():
    """The sandbox answers with its versions and user."""
    info = insight.get_server_info()
    assert info["server"].startswith("http://127.0.0.1")
    assert info["api_version"]
    assert info["user"]["name"]


def test_setup_shows_what_runs_without_credentials(runs):
    """Everything needed to reproduce a run is there, except the passwords in it."""
    setup = insight.get_task_setup(runs["low"], include_diff=True)
    assert setup["project"] == runs["project"]
    assert setup["code"]["repository"] == "https://***@github.com/a/b.git"
    assert setup["code"]["entry_point"] == "train.py"
    assert "numpy==1.26" in setup["requirements"]["pip"]
    assert setup["container"]["image"] == "python:3.12"
    assert setup["container"]["arguments"] == "-e AWS_SECRET_ACCESS_KEY=*** --ipc=host"
    assert "depth: 0.5" in setup["configuration"]["model"]["value"]
    assert "hunter2" not in str(setup)


def test_log_keeps_the_order_and_finds_errors(runs, scratch):
    """Records with the same timestamp must not be shuffled."""
    task_id = _create(scratch, "logging").id
    _log(task_id, 95)
    log = insight.get_task_log(task_id, lines=25)
    assert log["lines"] == [f"line {n}" for n in range(70, 95)]
    assert log["more_before"]
    assert insight.get_task_log(task_id, lines=200)["lines"] == [f"line {n}" for n in range(95)]
    assert insight.get_task_log(task_id, pattern="LINE 9$")["lines"] == ["line 9"]
    clean = insight.get_task_log(task_id, errors_only=True)
    assert clean["lines"] == []
    assert clean["searched_whole_log"]
    assert not insight.get_task_log(task_id, lines=95)["more_before"]

    draft = insight.get_task_log(runs["draft"])
    assert draft["lines"] == []
    assert "created" in draft["note"]


def test_filtered_log_reads_further_back_than_one_page(scratch, monkeypatch):
    """A match far from the end is found by paging backwards."""
    monkeypatch.setattr(insight, "LOG_BATCH", 15)
    task_id = _create(scratch, "logging").id
    _log(task_id, 60)
    log = insight.get_task_log(task_id, pattern="line 1$")
    assert log["lines"] == ["line 1"]
    assert log["searched_lines"] == 60


def test_series_is_downsampled_with_exact_extremes(runs):
    """The curve is short, while its extremes stay exact."""
    series = insight.get_scalar_series(runs["high"], "mAP@0.5", "val.box", points=50)["series"][
        "val.box"
    ]
    assert 20 <= len(series["values"]) <= 60
    assert len(series["iterations"]) == len(series["values"])
    assert series["reports"] == STEPS
    assert series["max"] == 0.9
    assert series["max_iteration"] == 400

    both = insight.get_scalar_series(runs["high"], "loss", points=100)["series"]
    assert set(both) == {"train", "val"}
    assert sum(len(s["values"]) for s in both.values()) <= 120

    assert insight.get_scalar_series(runs["high"], "Summary")["series"] == {
        "final": {"single_value": 0.9}
    }
    with pytest.raises(ToolError, match=r"mAP@0\.5 / val\.box"):
        insight.get_scalar_series(runs["high"], "accuracy")


def test_plots_and_images(runs):
    """Plots by name, images by url, and nothing for a draft."""
    found = insight.list_plots_and_images(runs["low"])
    assert found["plots"] == [{"metric": "confusion", "variant": "val"}]
    assert {i["variant"] for i in found["images"]} == {"one", "two"}
    assert all(i["url"].startswith("http://127.0.0.1:58081/") for i in found["images"])
    assert not found["more_images"]
    assert insight.list_plots_and_images(runs["low"], limit=1)["more_images"]
    empty = insight.list_plots_and_images(runs["draft"])
    assert empty["plots"] == []
    assert empty["images"] == []


def test_diff_shows_only_what_differs(runs):
    """Changed values are shown, masked ones only named."""
    diff = insight.diff_experiments([runs["low"], runs["high"]])
    changed = diff["differences"]
    assert changed["parameters"] == {
        "General/lr": ["0.05", "0.09"],
        "General/api_key": "differs only in a masked secret",
    }
    assert changed["requirements"] == {"numpy": ["numpy==1.26", "numpy==2.0"]}
    assert changed["container"] == {"arguments": "differs only in a masked secret"}
    assert "+depth: 0.9" in changed["configuration"]["model"][runs["high"]]
    assert "code" in diff["identical"]
    assert diff["last_metrics"]["Summary / final"] == [0.5, 0.9]
    assert "hunter2" not in str(diff)


def test_ranking_is_sorted_by_the_server(runs):
    """Both directions, and runs without the metric are left out."""
    ranked = insight.rank_experiments(
        runs["project"],
        "mAP@0.5",
        include_subprojects=False,
        parameters=["General/lr", "General/x"],
    )
    rows = ranked["experiments"]
    # The draft never reported the metric and is left out.
    assert [r["name"] for r in rows] == ["high", "middle", "low"]
    assert [r["value"] for r in rows] == [0.9, 0.7, 0.5]
    assert rows[0]["iteration"] == 400
    assert rows[0]["parameters"] == {"General/lr": "0.09", "General/x": None}

    def names(**options) -> list[str]:
        found = insight.rank_experiments(runs["project"], "mAP@0.5", **options)["experiments"]
        return [r["name"] for r in found]

    assert names() == ["nested", "high", "middle", "low"]
    assert names(objective="min", use="last") == ["low", "middle", "high", "nested"]
    assert names(limit=1) == ["nested"]
    assert names(status=["failed"]) == []


def test_parameters_are_found_whatever_their_name(scratch):
    """Dots and slashes in names have a meaning in field paths."""
    task = _create(scratch, "odd names")
    names = ["Args/model.lr", "Args/a/b", "Hydra.x/y"]
    task.set_parameters(dict.fromkeys(names, 1))
    task.mark_started(force=True)
    task.get_logger().report_scalar("a.b/c", "$x", 1, 0)
    task.flush(wait_for_uploads=True)
    ranked = insight.rank_experiments(scratch, "a.b/c", parameters=names)
    assert ranked["experiments"][0]["parameters"] == dict.fromkeys(names, "1")


def test_ranking_names_the_metrics_there_are(runs):
    """A wrong name is answered with the right ones."""
    with pytest.raises(ToolError, match=r"mAP@0\.5 / val\.box"):
        insight.rank_experiments(runs["project"], "accuracy")
    with pytest.raises(ToolError, match="loss / train, loss / val"):
        insight.rank_experiments(runs["project"], "loss")
    with pytest.raises(ToolError, match="No project named"):
        insight.rank_experiments("itest/no-such-project", "loss")


def test_metric_hashes_are_md5(runs):
    """The path that rank_experiments sorts by, as the server builds it."""
    found = api.call(
        "projects.get_unique_metric_variants", project=api.resolve_project(runs["project"])["id"]
    )
    for metric in found["metrics"]:
        assert metric["metric_hash"] == hashlib.md5(metric["metric"].encode()).hexdigest()  # noqa: S324


def test_queue_and_worker(runs):
    """A queue shows what waits and who serves it, a worker what it runs."""
    name = f"itest-{uuid.uuid4().hex[:8]}"
    queue = api.call("queues.create", name=name)["id"]
    worker = f"{name}:gpu0"
    waiting = [Task.clone(source_task=runs["low"], name=f"waiting {n}").id for n in range(12)]
    try:
        for task_id in waiting:
            api.call("tasks.enqueue", task=task_id, queue=queue)
        row = next(q for q in insight.list_queues()["queues"] if q["id"] == queue)
        assert row["waiting"] == 12
        assert [t["id"] for t in row["next"]] == waiting[:10]
        assert row["next"][0]["name"] == "waiting 0"
        assert "No worker" in row["note"]

        api.call("workers.register", worker=worker, queues=[queue], timeout=60)
        row = next(q for q in insight.list_queues()["queues"] if q["id"] == queue)
        assert row["workers"] == [worker]
        assert "note" not in row
        mine = next(w for w in insight.list_workers()["workers"] if w["name"] == worker)
        assert mine["idle"]
        assert mine["queues"] == [name]

        api.call("tasks.dequeue", task=waiting[0])
        api.call("tasks.started", task=waiting[0], force=True)
        api.call(
            "workers.status_report",
            worker=worker,
            timestamp=LOG_START,
            task=waiting[0],
            queue=queue,
            queues=[queue],
        )
        mine = next(w for w in insight.list_workers()["workers"] if w["name"] == worker)
        assert not mine["idle"]
        assert mine["running"]["id"] == waiting[0]
        assert mine["running"]["name"] == "waiting 0"
    finally:
        api.call("workers.unregister", worker=worker)
        api.call("tasks.delete_many", ids=waiting, force=True)
        api.call("queues.delete", queue=queue, force=True)


def test_original_list_tools_page_newest_first(runs):
    """Pages neither overlap nor skip, also at an odd offset."""
    everything = clearml_mcp.list_tasks(project_name=runs["project"])
    assert [t["name"] for t in everything] == ["draft", "middle", "high", "low"]
    pages = [
        clearml_mcp.list_tasks(project_name=runs["project"], limit=3, offset=offset)
        for offset in (0, 2, 3, 4)
    ]
    assert [[t["name"] for t in page] for page in pages] == [
        ["draft", "middle", "high"],
        ["high", "low"],
        ["low"],
        [],
    ]
    found = clearml_mcp.search_tasks("IDDL", project_name=runs["project"], limit=1)
    assert [t["name"] for t in found] == ["middle"]
    assert clearml_mcp.get_project_stats(runs["project"])["total_tasks"] == 4


def test_original_tools_on_one_experiment(runs):
    """The original tools still answer in their original shape."""
    task_id = runs["high"]
    assert clearml_mcp.get_task_info(task_id)["project"] == runs["project"]
    assert clearml_mcp.get_task_parameters(task_id)["General"]["lr"] == "0.09"
    assert clearml_mcp.get_task_metrics(task_id)["loss"]["train"]["max_value"] == 1.0
    assert clearml_mcp.get_task_artifacts(task_id) == {}
    assert clearml_mcp.get_model_info(task_id) == {"input": [], "output": []}
    assert clearml_mcp.get_model_artifacts(task_id) == {"input_models": [], "output_models": []}
    assert clearml_mcp.compare_tasks([task_id, runs["low"]], ["loss"])[runs["low"]]["name"] == "low"
    assert runs["project"] in [p["name"] for p in clearml_mcp.list_projects()]
    assert clearml_mcp.find_project_by_pattern(runs["project"].upper())
    assert clearml_mcp.find_experiment_in_project(runs["project"], "HIG")[0]["id"] == task_id
    assert isinstance(clearml_mcp.list_models(), list)
    with pytest.raises(ToolError, match="Invalid task id"):
        clearml_mcp.get_task_info("0" * 32)


async def test_tools_work_through_the_protocol(runs):
    """Results must fit the output schema that a client checks them against."""
    calls = {
        "get_server_info": {},
        "get_task_setup": {"task_id": runs["low"]},
        "get_task_log": {"task_id": runs["low"]},
        "get_scalar_series": {"task_id": runs["low"], "metric": "loss"},
        "list_plots_and_images": {"task_id": runs["low"]},
        "diff_experiments": {"task_ids": [runs["low"], runs["high"]]},
        "rank_experiments": {"project": runs["project"], "metric": "mAP@0.5"},
        "list_queues": {},
        "list_workers": {},
        "get_task_info": {"task_id": runs["low"]},
        "list_tasks": {"project_name": runs["project"]},
        "search_tasks": {"query": "low"},
    }
    async with Client(clearml_mcp.mcp) as client:
        listed = {tool.name: tool for tool in await client.list_tools()}
        for name, arguments in calls.items():
            assert listed[name].annotations.read_only_hint
            assert (await client.call_tool(name, arguments)).data is not None
