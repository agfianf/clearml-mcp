"""Behaviour of the experiment tools against a fake API."""

from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from clearml_mcp import experiments as ex
from clearml_mcp.server import mcp

SRC = "a" * 32
NEW = "b" * 32
OTHER = "c" * 32
TOOLS = [
    "create_experiment",
    "clone_experiment",
    "update_experiment",
    "create_template",
    "list_templates",
    "create_from_template",
    "create_sweep",
    "run_experiments",
    "stop_experiments",
    "publish_experiments",
    "list_pipelines",
    "run_pipeline",
]
QUEUE = {"id": "q" * 32, "name": "gpu", "workers": [{"name": "w"}]}


def param(section: str, name: str, value: str, **more: str) -> dict[str, str]:
    """A hyperparameter as the server stores it."""
    return {"section": section, "name": name, "value": value, **more}


def task(**overrides: object) -> dict[str, Any]:
    """A finished git experiment with parameters, a container and a configuration."""
    return {
        "id": SRC,
        "name": "baseline",
        "status": "completed",
        "type": "training",
        "project": "p" * 32,
        "tags": [],
        "system_tags": [],
        "script": {"repository": "https://git/x.git", "branch": "main", "version_num": "abc"},
        "container": {"image": "torch:2", "arguments": "--ipc=host", "setup_shell_script": "echo"},
        "hyperparams": {
            "Args": {
                "lr": param("Args", "lr", "0.1", type="float", description="step size"),
                "epochs": param("Args", "epochs", "10", type="int"),
                "seed": param("Args", "seed", "1"),
            },
            "General": {"seed": param("General", "seed", "2")},
        },
        "configuration": {"model": {"name": "model", "value": "a: 1", "type": "yaml"}},
        **overrides,
    }


@pytest.fixture
def server(fake_api):
    """A server with one experiment, one queue and working create, clone and enqueue."""
    fake_api.on("tasks.get_by_id", {"task": task()})
    fake_api.on("tasks.clone", {"id": NEW})
    fake_api.on("tasks.create", {"id": NEW})
    fake_api.on("tasks.update", {"updated": 1})
    fake_api.on("tasks.edit", {"updated": 1})
    fake_api.on("queues.get_all_ex", {"queues": [QUEUE]})
    fake_api.on("projects.get_all_ex", {"projects": [{"id": "d" * 32, "name": "demo"}]})
    fake_api.on("tasks.enqueue_many", lambda ids, **_: {"succeeded": [{"id": i} for i in ids]})
    return fake_api


def writes(api) -> list[str]:
    """Endpoints that change something, in the order they were called."""
    return [name for name, _ in api.calls if not name.split(".")[1].startswith("get_")]


# --- parameters ---


@pytest.mark.parametrize(
    ("value", "stored"),
    [(True, "True"), (None, ""), (0.01, "0.01"), ([1, 2], "[1, 2]"), ({"a": 1}, '{"a": 1}')],
)
def test_values_are_stored_like_the_sdk_does(server, value, stored):
    """The experiment must read back the same type, and the type and description of the parameter stay."""
    ex.clone_experiment(SRC, "variant", parameters={"Args/lr": value})
    sent = server.sent("tasks.clone")[0]["new_task_hyperparams"]
    assert sent["Args"]["lr"] == param("Args", "lr", stored, type="float", description="step size")


def test_clone_sends_the_parameters_that_did_not_change(server):
    """The server replaces all parameters with the ones it gets, so all must be sent."""
    ex.clone_experiment(SRC, "variant", parameters={"lr": 1})
    sent = server.sent("tasks.clone")[0]["new_task_hyperparams"]
    assert sent["Args"]["epochs"]["value"] == "10"
    assert sent["General"]["seed"]["value"] == "2"


def test_clone_without_parameter_changes_lets_the_server_copy_them(server):
    """Nothing to change means nothing to send."""
    ex.clone_experiment(SRC, "variant")
    assert "new_task_hyperparams" not in server.sent("tasks.clone")[0]


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("Args/epoch", "Did you mean: Args/epochs"),
        ("General/lr", "Did you mean: Args/lr"),
        ("seed", "Args/seed, General/seed"),
        ("zzz", "It has: Args/lr"),
    ],
)
def test_unknown_or_ambiguous_parameter_creates_nothing(server, key, message):
    """A typo is refused with a useful hint before anything is written."""
    with pytest.raises(ToolError, match=message):
        ex.clone_experiment(SRC, "variant", parameters={key: 1})
    assert writes(server) == []


def test_the_same_parameter_twice_is_refused(server):
    """A bare and a full name can mean the same parameter."""
    with pytest.raises(ToolError, match="given twice"):
        ex.clone_experiment(SRC, "variant", parameters={"lr": 1, "Args/lr": 2})


def test_new_parameters_need_the_flag_and_a_section(server):
    """A new parameter gets a type, and its section cannot be guessed."""
    ex.clone_experiment(SRC, "variant", parameters={"Args/new": 3}, allow_new_parameters=True)
    sent = server.sent("tasks.clone")[0]["new_task_hyperparams"]
    assert sent["Args"]["new"] == param("Args", "new", "3", type="int")
    with pytest.raises(ToolError, match="as Section/name"):
        ex.clone_experiment(SRC, "variant", parameters={"new": 3}, allow_new_parameters=True)


# --- clone ---


def test_another_branch_needs_a_decision_about_uncommitted_changes(server):
    """The pinned commit would win over the new branch, and the old diff would silently run on the new code."""
    script = {**task()["script"], "diff": "+x"}
    server.on("tasks.get_by_id", {"task": task(script=script)})
    with pytest.raises(ToolError, match="drop_uncommitted_changes=true"):
        ex.clone_experiment(SRC, "variant", branch="dev")
    assert writes(server) == []

    ex.clone_experiment(SRC, "variant", branch="dev", drop_uncommitted_changes=False)
    sent = server.sent("tasks.clone")[0]["script_overrides"]
    assert sent == {"branch": "dev", "version_num": "", "tag": ""}

    ex.clone_experiment(SRC, "variant", branch="dev", drop_uncommitted_changes=True)
    assert not server.sent("tasks.clone")[1]["script_overrides"]["diff"]


def test_commit_change_keeps_the_branch(server):
    """Pinning a commit does not need another branch."""
    ex.clone_experiment(SRC, "variant", commit="def")
    assert server.sent("tasks.clone")[0]["script_overrides"] == {"version_num": "def", "tag": ""}


@pytest.mark.parametrize("change", [{"branch": "dev"}, {"drop_uncommitted_changes": True}])
def test_inline_script_keeps_its_code(server, change):
    """The diff of an inline script is the code itself, so it must never be dropped."""
    server.on("tasks.get_by_id", {"task": task(script={"diff": "print(1)"})})
    with pytest.raises(ToolError, match="inline script"):
        ex.clone_experiment(SRC, "variant", **change)
    assert writes(server) == []


def test_docker_image_change_keeps_arguments_and_setup(server):
    """The server replaces the container whole."""
    ex.clone_experiment(SRC, "variant", docker_image="torch:3")
    assert server.sent("tasks.clone")[0]["new_task_container"] == {
        "image": "torch:3",
        "arguments": "--ipc=host",
        "setup_shell_script": "echo",
    }


def test_tags_that_describe_only_the_source_are_not_copied(server):
    """A copy of a production run is not in production."""
    tags = ["vision", "template", "Production", "sweep:1"]
    server.on("tasks.get_by_id", {"task": task(tags=tags)})
    ex.clone_experiment(SRC, "variant", tags=["mine"])
    assert server.sent("tasks.clone")[0]["new_task_tags"] == ["vision", "mine"]
    assert server.sent("tasks.update") == []


def test_all_tags_dropped_needs_a_second_call(server):
    """The server reads an empty tag list as "copy those of the source"."""
    server.on("tasks.get_by_id", {"task": task(tags=["template"])})
    ex.clone_experiment(SRC, "variant")
    assert server.sent("tasks.update") == [{"task": NEW, "tags": []}]


@pytest.mark.parametrize(
    ("tag", "message"), [("pipeline", "run_pipeline"), ("dataset", "dataset version")]
)
def test_objects_that_are_not_experiments_are_not_cloned(server, tag, message):
    """Pipelines have their own tool and datasets cannot be copied this way."""
    server.on("tasks.get_by_id", {"task": task(system_tags=[tag])})
    with pytest.raises(ToolError, match=message):
        ex.clone_experiment(SRC, "variant")


def test_unknown_queue_is_found_before_anything_is_created(server):
    """A wrong queue must not leave a draft behind."""
    with pytest.raises(ToolError, match="No queue named"):
        ex.clone_experiment(SRC, "variant", queue="gpuu")
    assert writes(server) == []


def test_failed_queueing_names_the_draft_that_exists(server):
    """The agent must know that the draft was made."""
    server.on("tasks.enqueue_many", {"failed": [{"id": NEW, "error": {"msg": "nope"}}]})
    with pytest.raises(ToolError, match=f"Created as draft but not queued: {NEW}.*nope"):
        ex.clone_experiment(SRC, "variant", queue="gpu")


def test_short_name_is_refused_before_the_server_sees_it(server):
    """The server only says "too short", without the limit."""
    with pytest.raises(ToolError, match="too short"):
        ex.clone_experiment(SRC, "ab")
    assert server.calls == []


# --- create ---


def test_inline_script_gets_task_init_after_docstring_and_future_import(server):
    """The added call must keep the script valid Python."""
    source = '"""Doc."""\nfrom __future__ import annotations\nprint(1)\n'
    result = ex.create_experiment("inline", "demo", script=source, requirements=["torch"])
    sent = server.sent("tasks.create")[0]
    lines = sent["script"]["diff"].splitlines()
    assert lines[1] == "from __future__ import annotations"
    assert "import Task" in lines[2]
    assert lines[-1] == "print(1)"
    compile(sent["script"]["diff"], "script.py", "exec")
    assert sent["script"]["requirements"] == {"pip": "torch\nclearml"}
    assert sent["script"]["entry_point"] == "script.py"
    assert "Task.init" in result["warnings"][0]


def test_script_with_task_init_is_stored_as_it_is(server):
    """A script that already reports is not touched."""
    source = "from clearml import Task\nTask.init()\n"
    ex.create_experiment("inline", "demo", script=source, requirements=["clearml>=2"])
    script = server.sent("tasks.create")[0]["script"]
    assert script["diff"] == source
    assert script["requirements"] == {"pip": "clearml>=2"}


def test_repository_without_requirements_uses_those_of_the_repository(server):
    """An empty list would stop the agent from reading requirements.txt."""
    ex.create_experiment("repo", "demo", repository="https://git/x.git", entry_point="train.py")
    script = server.sent("tasks.create")[0]["script"]
    assert "requirements" not in script
    assert script["entry_point"] == "train.py"


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ({}, "either repository"),
        ({"repository": "x", "script": "y"}, "either repository"),
        ({"repository": "x"}, "entry_point"),
        ({"script": "x = ("}, "line 1"),
        ({"script": "x = 1", "branch": "dev"}, "inline script"),
        ({"script": "x = 1", "working_dir": "src"}, "inline script"),
    ],
)
def test_bad_code_choice_is_refused(server, code, message):
    """Every wrong mix of code arguments is explained and creates nothing."""
    with pytest.raises(ToolError, match=message):
        ex.create_experiment("name", "demo", **code)
    assert writes(server) == []


def test_missing_project_is_created_only_on_request(server):
    """A typo in the project name must not make a new project."""
    server.on("projects.get_all_ex", {"projects": []})
    server.on("projects.create", {"id": "e" * 32})
    with pytest.raises(ToolError, match="No project"):
        ex.create_experiment("name", "typo", script="x = 1")
    ex.create_experiment("name", "typo", script="x = 1", create_missing_project=True)
    assert server.sent("tasks.create")[0]["project"] == "e" * 32


# --- update ---


def test_label_change_works_on_a_finished_experiment(server):
    """The name and comment can change on any status, and an empty comment clears it."""
    result = ex.update_experiment(SRC, name="better name", comment="")
    assert server.sent("tasks.update") == [{"task": SRC, "name": "better name", "comment": ""}]
    assert result["updated"] == ["name", "comment"]


@pytest.mark.parametrize(
    ("status", "advice"), [("completed", "clone_experiment"), ("queued", "stop_experiments")]
)
def test_other_changes_need_a_draft(server, status, advice):
    """The error says how to go on, and the new name is not applied either."""
    server.on("tasks.get_by_id", {"task": task(status=status)})
    with pytest.raises(ToolError, match=advice):
        ex.update_experiment(SRC, name="new name", parameters={"lr": 1})
    assert writes(server) == []


def test_draft_update_keeps_what_is_not_named(server):
    """The server replaces parameters, configuration and container whole."""
    server.on("tasks.get_by_id", {"task": task(status="created")})
    ex.update_experiment(
        SRC,
        parameters={"lr": 1},
        remove_parameters=["General/seed"],
        configuration={"model": "a: 2", "extra": "x"},
        docker_arguments="--gpus all",
    )
    sent = server.sent("tasks.edit")[0]
    assert list(sent["hyperparams"]) == ["Args"]
    assert sent["hyperparams"]["Args"]["epochs"]["value"] == "10"
    assert sent["configuration"]["model"] == {"name": "model", "value": "a: 2", "type": "yaml"}
    assert sent["configuration"]["extra"]["value"] == "x"
    assert sent["container"]["image"] == "torch:2"


def test_empty_update_is_refused(server):
    """Doing nothing must not look like success."""
    with pytest.raises(ToolError, match="Nothing to change"):
        ex.update_experiment(SRC)


# --- templates ---


def test_template_is_a_tagged_draft_copy(server):
    """The tag is what makes it a template."""
    ex.create_template(SRC, "my template", comment="use me")
    sent = server.sent("tasks.clone")[0]
    assert sent["new_task_tags"] == ["template"]
    assert sent["new_task_comment"] == "use me"


def test_experiment_from_template_by_name_loses_the_tag(server):
    """The name is matched exactly and other tags are kept."""
    template = task(status="created", tags=["template", "vision"], name="my template")
    server.on("tasks.get_by_id", {"task": template})
    server.on("tasks.get_all_ex", {"tasks": [template]})
    ex.create_from_template("my template", "run one", parameters={"lr": 1})
    assert server.sent("tasks.get_all_ex")[0]["name"] == "^my\\ template$"
    assert server.sent("tasks.clone")[0]["new_task_tags"] == ["vision"]


def test_template_lookup_explains_what_went_wrong(server):
    """Twins, typos and ordinary experiments each get their own message."""

    def answer(name: str | None = None, **_: object) -> dict[str, Any]:
        twins = [{**task(name="twin"), "id": i, "project": {"name": "p"}} for i in (NEW, OTHER)]
        if name:
            return {"tasks": twins if "twin" in name else []}
        return {"tasks": twins}

    server.on("tasks.get_all_ex", answer)
    with pytest.raises(ToolError, match=f"{NEW} in p, {OTHER} in p"):
        ex.create_from_template("twin", "run one")
    with pytest.raises(ToolError, match="Templates: twin"):
        ex.create_from_template("twim", "run one")
    with pytest.raises(ToolError, match="not a template"):
        ex.create_from_template(SRC, "run one")


def test_list_templates_says_when_it_was_cut(server):
    """A cut list must not look complete."""
    many = [{**task(), "id": str(i), "project": {"id": "p", "name": "demo"}} for i in range(51)]
    server.on("tasks.get_all_ex", {"tasks": many})
    result = ex.list_templates(include_parameters=True)
    assert len(result["templates"]) == 50
    assert "newest 50" in result["note"]
    assert result["templates"][0]["parameters"]["Args/lr"] == "0.1"
    assert "parameters" not in ex.list_templates()["templates"][0]


# --- sweeps ---


def test_sweep_makes_every_combination_with_one_tag(server):
    """Names show only the values that vary."""
    result = ex.create_sweep(SRC, {"lr": [0.1, 0.01], "epochs": [5, 9], "Args/seed": [3]}, "grid")
    names = [e["name"] for e in result["experiments"]]
    assert names == [
        "grid lr=0.1 epochs=5",
        "grid lr=0.1 epochs=9",
        "grid lr=0.01 epochs=5",
        "grid lr=0.01 epochs=9",
    ]
    sent = server.sent("tasks.clone")
    assert {tuple(s["new_task_tags"]) for s in sent} == {(result["sweep_tag"],)}
    assert sent[2]["new_task_hyperparams"]["Args"]["lr"]["value"] == "0.01"
    assert all(s["new_task_hyperparams"]["Args"]["seed"]["value"] == "3" for s in sent)
    assert server.sent("tasks.enqueue_many") == []


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ({"lr": list(range(51))}, "51 combinations"),
        ({"lr": [1], "Args/epoch": [1]}, "Args/epochs"),
        ({"lr": []}, "at least one value"),
        ({}, "at least one value"),
    ],
)
def test_bad_grid_creates_nothing(server, grid, message):
    """Size and parameter names are checked first."""
    with pytest.raises(ToolError, match=message):
        ex.create_sweep(SRC, grid, "grid")
    assert writes(server) == []


def test_sweep_that_fails_midway_tells_what_exists_and_queues_nothing(server):
    """Half a sweep must not start, and its drafts must be findable."""
    answers = iter([{"id": NEW}])

    def clone(**_: object) -> dict[str, Any]:
        try:
            return next(answers)
        except StopIteration:
            raise ToolError("server is full") from None

    server.on("tasks.clone", clone)
    with pytest.raises(ToolError, match=f"after 1 of 3 .*server is full.*sweep:.*{NEW}"):
        ex.create_sweep(SRC, {"lr": [1, 2, 3]}, "grid", queue="gpu")
    assert server.sent("tasks.enqueue_many") == []


# --- run, stop, publish ---


def test_run_refuses_everything_when_one_cannot_run(server):
    """All reasons are given at once."""
    tasks = [
        task(status="created"),
        {**task(status="created", tags=["Template"]), "id": NEW},
        {**task(status="completed"), "id": OTHER},
    ]
    server.on("tasks.get_all_ex", {"tasks": tasks})
    with pytest.raises(ToolError, match=r"create_from_template.*clone_experiment"):
        ex.run_experiments([SRC, NEW, OTHER], "gpu")
    assert writes(server) == []


def test_run_warns_when_no_worker_listens(server):
    """A queue without a worker looks fine but runs nothing."""
    server.on("tasks.get_all_ex", {"tasks": [task(status="failed")]})
    assert ex.run_experiments([SRC], "gpu") == {"queue": "gpu", "queued": 1, "queue_watched": True}
    server.on("queues.get_all_ex", {"queues": [{**QUEUE, "workers": []}]})
    result = ex.run_experiments([SRC], "gpu")
    assert result["queue_watched"] is False
    assert "NO WORKER" in result["warning"]


def test_stop_splits_by_status_and_stops_only_the_active_steps(server):
    """A later run of the pipeline has the same parent as the steps but is not a step."""
    later_run = "e" * 32
    finished = "f" * 32
    rows = {
        SRC: {"id": SRC, "name": "pipe", "status": "in_progress", "type": "controller"},
        OTHER: {"id": OTHER, "name": "waiting", "status": "queued", "type": "training"},
        finished: {"id": finished, "name": "done", "status": "completed", "type": "training"},
        NEW: {"id": NEW, "name": "step", "status": "in_progress", "type": "training"},
        later_run: {"id": later_run, "name": "pipe #2", "status": "queued", "type": "controller"},
    }

    def answer(id: list[str] | None = None, **_: object) -> dict[str, Any]:  # noqa: A002
        return {"tasks": [rows[i] for i in id] if id else [rows[NEW], rows[later_run]]}

    def stop(ids: list[str], **_: object) -> dict[str, Any]:
        rows[SRC] = {**rows[SRC], "status": "stopped"}
        rows[NEW] = {**rows[NEW], "status_message": "stopping"}
        return {"succeeded": [{"id": i} for i in ids]}

    server.on("tasks.get_all_ex", answer)
    server.on("tasks.stop_many", stop)
    server.on("tasks.dequeue_many", {"succeeded": [{"id": OTHER}]})
    result = ex.stop_experiments([SRC, OTHER, finished])
    assert server.sent("tasks.stop_many")[0]["ids"] == [SRC, NEW]
    assert server.sent("tasks.dequeue_many")[0]["ids"] == [OTHER]
    assert result["stopped_or_dequeued"] == 3
    by_id = {e["id"]: e for e in result["experiments"]}
    assert by_id[SRC]["status"] == "stopped"
    assert by_id[NEW]["stopping"] is True
    assert by_id[finished]["status"] == "completed"
    assert later_run not in by_id


def test_publish_refuses_unfinished_and_skips_published(server):
    """Publishing cannot be undone, so doubtful input is refused."""
    server.on("tasks.get_all_ex", {"tasks": [task(status="created")]})
    with pytest.raises(ToolError, match="not finished"):
        ex.publish_experiments([SRC])
    done = {**task(status="published"), "id": OTHER}
    server.on("tasks.get_all_ex", {"tasks": [task(), done]})
    server.on("tasks.publish_many", {"failed": [{"id": SRC, "error": {"msg": "no"}}]})
    result = ex.publish_experiments([SRC, OTHER])
    assert result["already_published"] == [OTHER]
    assert result["failed"] == [{"id": SRC, "error": "no"}]


# --- pipelines ---


def test_pipeline_takes_only_its_arguments_and_the_queue_of_the_earlier_run(server):
    """The server can only change the Args section."""
    source = task(type="controller", system_tags=["pipeline"], execution={"queue": QUEUE["id"]})
    server.on("tasks.get_by_id", {"task": source})
    server.on("pipelines.start_pipeline", {"pipeline": NEW, "enqueued": True})
    result = ex.run_pipeline(SRC, parameters={"lr": True})
    assert server.sent("pipelines.start_pipeline") == [
        {"task": SRC, "queue": QUEUE["id"], "args": [{"name": "lr", "value": "True"}]}
    ]
    assert result["queue"] == "gpu"
    with pytest.raises(ToolError, match="No parameter 'General/seed'"):
        ex.run_pipeline(SRC, parameters={"General/seed": 1})


def test_pipeline_falls_back_to_the_default_queue(server):
    """The queue of the earlier run may be gone."""
    source = task(type="controller", system_tags=["pipeline"], execution={"queue": "gone"})
    server.on("tasks.get_by_id", {"task": source})
    server.on("queues.get_default", {"id": QUEUE["id"], "name": "gpu"})
    server.on("pipelines.start_pipeline", {"pipeline": NEW, "enqueued": True})
    assert ex.run_pipeline(SRC)["queue"] == "gpu"


def test_ordinary_experiment_is_not_a_pipeline(server):
    """The server would only say "invalid task id"."""
    with pytest.raises(ToolError, match="not a pipeline run"):
        ex.run_pipeline(SRC)


async def test_tools_are_offered_with_a_description_for_every_parameter():
    """The schema and docstrings are all that an agent sees."""
    async with Client(mcp) as client:
        tools = {t.name: t for t in await client.list_tools()}
    for name in TOOLS:
        assert tools[name].description
        for parameter, schema in tools[name].input_schema["properties"].items():
            assert schema.get("description"), f"{name}.{parameter}"


async def test_refusal_reaches_the_agent_as_an_error(server):
    """An agent must not take a refusal for a result."""
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="Args/epochs"):
            await client.call_tool(
                "clone_experiment",
                {"source_task_id": SRC, "name": "variant", "parameters": {"Args/epoch": 1}},
            )


# --- values that would not do what they say ---


def test_a_fraction_for_a_whole_number_is_refused(server):
    """The SDK keeps the default when it cannot convert a value, so every run of a sweep would be the same."""
    params = {"General": {"dropout": param("General", "dropout", "0", type="int")}}
    server.on("tasks.get_by_id", {"task": task(hyperparams=params)})
    with pytest.raises(ToolError, match="whole number"):
        ex.create_sweep(SRC, {"General/dropout": [0, 0.1]}, "sweep")
    assert writes(server) == []
    ex.clone_experiment(SRC, "variant", parameters={"dropout": 2})


@pytest.mark.parametrize("text", ["password: ***", "a: 1\n... cut, 900 more characters"])
def test_masked_or_cut_text_is_not_stored(server, text):
    """It would replace the real secret or the rest of the text."""
    configuration = {"db": {"name": "db", "value": "password: hunter2"}}
    server.on("tasks.get_by_id", {"task": task(status="created", configuration=configuration)})
    with pytest.raises(ToolError, match="configuration_edits"):
        ex.update_experiment(SRC, configuration={"db": text})
    with pytest.raises(ToolError, match="left out"):
        ex.update_experiment(SRC, parameters={"Args/lr": text})
    assert writes(server) == []


def test_a_banner_of_stars_is_not_a_mask(server):
    """Ordinary text must pass."""
    server.on("tasks.get_by_id", {"task": task(status="created")})
    server.on("tasks.edit", {"updated": 1})
    ex.update_experiment(SRC, configuration={"notes": "*** WARNING ***\n***\nx: 1"})
    assert server.sent("tasks.edit")


def test_one_part_of_a_configuration_can_change(server):
    """This way a secret that is shown masked stays as it is."""
    configuration = {"db": {"name": "db", "type": "yaml", "value": "host: a\npassword: hunter2"}}
    server.on("tasks.get_by_id", {"task": task(status="created", configuration=configuration)})
    server.on("tasks.edit", {"updated": 1})
    ex.update_experiment(
        SRC, configuration_edits=[ex.TextEdit(name="db", old="host: a", new="host: b")]
    )
    sent = server.sent("tasks.edit")[0]["configuration"]
    assert sent == {"db": {"name": "db", "type": "yaml", "value": "host: b\npassword: hunter2"}}
    with pytest.raises(ToolError, match="0 times"):
        ex.update_experiment(SRC, configuration_edits=[ex.TextEdit(name="db", old="zz", new="")])


def test_previews_mask_secrets(server):
    """A template preview shows parameters of an experiment somebody else made."""
    params = {"Args": {"db_password": param("Args", "db_password", "hunter2")}}
    server.on("tasks.get_by_id", {"task": task(hyperparams=params)})
    assert "hunter2" not in str(ex.create_template(SRC, "a template"))


@pytest.mark.parametrize("value", [[1280, 1280], 0.9])
def test_command_line_arguments_take_what_argparse_takes(server, value):
    """The stored type says int for nargs lists and for a default of 1 without a type."""
    params = {"Args": {"size": param("Args", "size", "1", type="int")}}
    server.on("tasks.get_by_id", {"task": task(hyperparams=params)})
    assert ex.clone_experiment(SRC, "variant", parameters={"size": value})["id"]


@pytest.mark.parametrize("masked", ["Authorization: Basic ***", "- ***", "login ***"])
def test_every_form_of_the_mask_is_refused_where_a_secret_was(server, masked):
    """What matters is that the old text had something these tools masked."""
    old = {"db": {"name": "db", "value": "password: hunter2\nlogin x"}}
    server.on("tasks.get_by_id", {"task": task(status="created", configuration=old)})
    with pytest.raises(ToolError, match="left out"):
        ex.update_experiment(SRC, configuration={"db": masked})


def test_a_shortened_preview_cannot_be_stored(server):
    """list_templates cuts long values, and an agent may pass them on."""
    params = {"Args": {"prompt": param("Args", "prompt", "word " * 40)}}
    server.on("tasks.get_by_id", {"task": task(hyperparams=params)})
    shown = ex.create_template(SRC, "a template")["parameters"]["Args/prompt"]
    with pytest.raises(ToolError, match="cut"):
        ex.clone_experiment(SRC, "variant", parameters={"prompt": shown})


def test_a_banner_does_not_let_a_masked_secret_through(server):
    """The real text may hold a *** of its own."""
    text = "# *** production settings ***\npassword: hunter2pass"
    old = {"db": {"name": "db", "value": text}}
    server.on("tasks.get_by_id", {"task": task(status="created", configuration=old)})
    with pytest.raises(ToolError, match="left out"):
        ex.update_experiment(SRC, configuration={"db": text.replace("hunter2pass", "***")})
