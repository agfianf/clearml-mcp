"""Behaviour tests for the insight tools, with a fake ClearML API."""

from types import SimpleNamespace

import pytest
from fastmcp.exceptions import ToolError

from clearml_mcp import api, insight
from clearml_mcp.insight import redact, redact_value
from clearml_mcp.server import MODE_ENV, PROTECTED_TAGS_ENV

A, B, C = "a" * 32, "b" * 32, "c" * 32


@pytest.fixture(autouse=True)
def session(monkeypatch):
    """Keep the tests off the network: get_session would open the server of the developer's own clearml.conf."""
    monkeypatch.setattr(api, "get_session", lambda: SimpleNamespace(host="http://user:pw@api"))


@pytest.fixture
def tasks(fake_api):
    """Serve tasks by id, for both ways of fetching them."""
    stored = {}

    def add(task_id=A, **fields):
        stored[task_id] = {
            "id": task_id,
            "name": f"run {task_id[0]}",
            "status": "completed",
            "project": {"id": "p1"},
            **fields,
        }

    fake_api.on(
        "tasks.get_all_ex", lambda **q: {"tasks": [stored[i] for i in q["id"] if i in stored]}
    )
    fake_api.on("tasks.get_by_id", lambda task: {"task": {**stored[task], "project": "p1"}})
    fake_api.on("projects.get_all_ex", {"projects": [{"id": "p1", "name": "vision"}]})
    return add


def metric_event(metric, variant, value, **fields):
    """One entry of last_metrics, keyed by hashes like the server does."""
    event = {
        "metric": metric,
        "variant": variant,
        "value": value,
        "min_value": value,
        "max_value": value,
    }
    return {f"h-{metric}": {f"h-{variant}": {**event, **fields}}}


class TestRedact:
    """Setup, logs and diffs may hold credentials, which must not reach the agent."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "-e AWS_SECRET_ACCESS_KEY=hunter2 --ipc=host",
                "-e AWS_SECRET_ACCESS_KEY=*** --ipc=host",
            ),
            ("-e AWS_ACCESS_KEY_ID=hunter2", "-e AWS_ACCESS_KEY_ID=***"),
            ("--env=HF_TOKEN=hunter2 x", "--env=HF_TOKEN=*** x"),
            ('-e "DB_PASSWORD=hunter 2" x', '-e "DB_PASSWORD=***" x'),
            ("['-e', 'S3_SECRET=hunter2', '--rm']", "['-e', 'S3_SECRET=***', '--rm']"),
            ("PASSWORD='hunter 2' run", "PASSWORD='***' run"),
            ("--token hunter2 --lr 1", "--token *** --lr 1"),
            ('--api-key "hunter 2" x', '--api-key "***" x'),
            ("['--password', 'hunter2']", "['--password', '***']"),
            ("password: hunter 2\nlr: 1", "password: ***\nlr: 1"),
            ('{"secretKey": "hunter2", "lr": 1}', '{"secretKey": "***", "lr": 1}'),
            ('{"user_password": 123456, "lr": 1}', '{"user_password": ***, "lr": 1}'),
            (r"{\"token\": \"hunter2\"}", r"{\"token\": \"***\"}"),
            ('{"credentials": {"password": "hunter2"}}', '{"credentials": {"password": "***"}}'),
            ('api_keys: ["hunter2", "hunter3"]', "api_keys: ***"),
            ('os.environ["API_KEY"] = "hunter2"', 'os.environ["API_KEY"] = "***"'),
            ('+password = """hunter\n2"""', '+password = """***"""'),
            ("a:\n  token: |\n    hunter\n    2\n  lr: 1", "a:\n  token: ***\n  lr: 1"),
            ("token: hvs.Hunter2", "token: ***"),
            ("KEY=hunter.two x", "KEY=*** x"),
            ("export KEY=hunter2 && run", "export KEY=*** && run"),
            ("https://user:hunter2@git.io/a.git", "https://***@git.io/a.git"),
            ("https://hunter2@git.io/a.git", "https://***@git.io/a.git"),
            ("git+https://u:hunter@2@git.io/a", "git+https://***@git.io/a"),
            ("ssh://git:hunter2@git.io/a", "ssh://***@git.io/a"),
            ("GET http://x/y?token=hunter2", "GET http://x/y?token=***"),
            ("Authorization: Bearer hunter2hunter2", "Authorization: Bearer ***"),
            ("using ghp_" + "h" * 36 + " now", "using *** now"),
            ("-----BEGIN PRIVATE KEY-----\nhunter2\n-----END PRIVATE KEY-----\nx", "***\nx"),
        ],
    )
    def test_masks_the_value_and_nothing_else(self, text, expected):
        """The rest of the text must stay readable, and masking twice changes nothing."""
        assert redact(text) == expected
        assert redact(expected) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "git@github.com:a/b.git",
            "ssh://git@github.com/a/b.git",
            "-v /root/.aws/credentials:/root/.aws/credentials",
            "--tokenizer bert --max-tokens 512",
            "max_tokens: 131072",
            "num_key_value_heads: 32",
            "pad_token: <pad>",
            "KeyError: 'image'",
            "for key in d: d[key] = 3",
            'if key == "loss":',
            "key = cv2.waitKey(1)",
            "sorted(x, key=lambda e: e[0])",
            "max(d, key=d.get)",
            "out[key] = value",
            "tokenizer.pad_token = tokenizer.eos_token",
            "def f(key: str, token=None): return load(token=token)",
            "use_password=true",
            "TOKEN=$HF_TOKEN",
            "key_metric: accuracy",
            "password=\nlr=1",
        ],
    )
    def test_leaves_ordinary_text_alone(self, text):
        """Key and token are everyday words in machine learning."""
        assert redact(text) == text

    def test_judges_a_separate_value_by_its_name(self):
        """Hyperparameters are stored apart from their names."""
        assert redact_value("General/api_key", "hunter2") == "***"
        assert redact_value("Args/key", "hunter(2") == "***"
        assert redact_value("Args/max_tokens", "77") == "77"
        assert redact_value("Args/repo", "https://u:hunter2@x/y") == "https://***@x/y"


class TestServerInfo:
    """Where am I, and what may I do."""

    @pytest.mark.parametrize(
        ("mode", "word"),
        [("read", "Only reading"), ("write", "switched off"), ("full", "deleting")],
    )
    def test_tells_what_the_mode_allows(self, fake_api, monkeypatch, mode, word):
        """An agent that misses a tool learns why."""
        monkeypatch.setenv(MODE_ENV, mode)
        monkeypatch.setenv(PROTECTED_TAGS_ENV, "Keep,prod")
        fake_api.on("server.info", {"version": "2.6.0", "api_version": "2.41"})
        fake_api.on(
            "users.get_current_user",
            {"user": {"id": "u", "name": "Ann", "role": "user", "company": {}}},
        )

        info = insight.get_server_info()

        assert info["server"] == "http://***@api"
        assert (info["server_version"], info["api_version"]) == ("2.6.0", "2.41")
        assert info["user"] == {"id": "u", "name": "Ann", "role": "user"}
        assert info["mode"] == mode
        assert word in info["mode_allows"]
        assert info["protected_tags"] == ["keep", "prod"]


class TestTaskSetup:
    """What an experiment runs."""

    def test_shows_code_container_and_configuration_without_secrets(self, fake_api, tasks):
        """Every text that can hold a credential is masked."""
        tasks(
            type="training",
            script={
                "repository": "https://u:hunter2@git.io/a.git",
                "version_num": "abc",
                "entry_point": "train.py --token hunter2",
                "diff": '+password = "hunter2"',
                "requirements": {
                    "pip": ["torch", "git+https://hunter2@git.io/x"],
                    "orig_pip": "old",
                },
            },
            container={
                "image": "py",
                "arguments": "-e KEY=hunter2",
                "setup_shell_script": "export TOKEN=hunter2",
            },
            configuration={
                "cfg": {"value": "secret: hunter2\nlr: 1"},
                "api_key": {"value": "hunter2"},
            },
            execution={"queue": "q1"},
            models={"input": [{"name": "base", "model": "m1"}]},
        )
        fake_api.on("queues.get_all_ex", {"queues": [{"id": "q1", "name": "gpu"}]})

        setup = insight.get_task_setup(A, include_diff=True)

        assert "hunter2" not in str(setup)
        assert setup["project"] == "vision"
        assert setup["queue"] == "gpu"
        assert setup["code"]["commit"] == "abc"
        assert setup["code"]["uncommitted_changes"]
        assert setup["code"]["diff"] == '+password = "***"'
        assert setup["requirements"] == {"pip": "torch\ngit+https://***@git.io/x"}
        assert setup["configuration"]["cfg"]["value"] == "secret: ***\nlr: 1"
        assert setup["models"]["input"] == [{"name": "base", "id": "m1"}]

    def test_an_inline_script_is_not_an_uncommitted_change(self, tasks):
        """Without a repository the diff is the program itself, shown only when asked for."""
        tasks(script={"diff": "print(1)"})

        code = insight.get_task_setup(A)["code"]

        assert code["inline_script"]
        assert not code["uncommitted_changes"]
        assert code["diff_characters"] == 8
        assert "diff" not in code

    def test_long_texts_and_lists_are_cut_visibly(self, tasks):
        """A configuration of megabytes must not flood the agent."""
        tasks(configuration={f"c{n}": {"value": "x" * 1000} for n in range(25)})

        setup = insight.get_task_setup(A, max_chars=200)

        assert len(setup["configuration"]) == 20
        assert "5 more" in setup["configuration_cut"]
        assert setup["configuration"]["c0"]["value"] == "x" * 200 + "\n... cut, 800 more characters"


class TestTaskLog:
    """Reading the console log from its end."""

    @staticmethod
    def _serve(fake_api, messages) -> None:
        """Serve log records backwards in pages, like the server."""
        events = [{"timestamp": n + 1, "msg": m} for n, m in enumerate(messages)]

        def answer(batch_size, from_timestamp=None, **_query):
            earlier = [
                e for e in events if from_timestamp is None or e["timestamp"] < from_timestamp
            ]
            return {"events": earlier[::-1][:batch_size], "total": len(events)}

        fake_api.on("events.get_task_log", answer)

    def test_returns_the_last_lines_in_order(self, fake_api, tasks):
        """One record can hold several lines, and a progress bar many states."""
        tasks()
        self._serve(fake_api, ["one\ntwo\n", "10%\r50%\r100%\r\n", "TOKEN=hunter2"])

        log = insight.get_task_log(A, lines=3)

        assert log["lines"] == ["two", "100%", "TOKEN=***"]
        assert log["more_before"]
        whole = insight.get_task_log(A, lines=4)
        assert whole["lines"][0] == "one"
        assert not whole["more_before"]

    def test_errors_come_with_their_traceback(self, fake_api, tasks):
        """The exception line alone does not tell where it went wrong."""
        tasks(status="failed", status_message="exit code 1")
        traceback = [
            "Traceback (most recent call last):",
            '  File "train.py", line 3, in main',
            "    run()",
            "ValueErr: bad shape",
        ]
        self._serve(fake_api, ["epoch 1", *traceback, "bye", "CUDA out of memory"])

        log = insight.get_task_log(A, errors_only=True)

        assert log["lines"] == [*traceback, "CUDA out of memory"]
        assert log["status_message"] == "exit code 1"
        assert log["searched_lines"] == 7
        assert log["searched_whole_log"]

    def test_a_name_that_contains_error_is_not_an_error(self, fake_api, tasks):
        """Installing packages and printing settings would bury the real cause."""
        tasks()
        names = [
            "Unpacking liberror-perl (0.17029-1) ...",
            "Preparing to unpack .../46-liberror-perl_0.17029-1_all.deb ...",
            "Setting up liberror-perl:amd64 (0.17029-1) ...",
            "- exceptiongroup==1.1.1",
            "Successfully installed better-exceptions-0.3.3 exceptiongroup-1.1.1",
            "sdk.network.iteration.max_retries_on_server_error = 5",
        ]
        errors = [
            "ERROR Load Model",
            "error: subprocess-exited-with-error",
            "ERROR: Failed building wheel for liberror-perl",
            "terminate called after throwing an instance of 'std::runtime_error'",
            "RuntimeError: CUDA_ERROR_OUT_OF_MEMORY",
            "cuda-error: device lost",
            "last_error = disk is full",
            "ExceptionGroup: 2 sub-exceptions",
            "oom-kill:constraint=CONSTRAINT_MEMCG",
        ]
        self._serve(fake_api, [*names, *errors])

        assert insight.get_task_log(A, errors_only=True)["lines"] == errors

    def test_terminal_codes_are_removed(self, fake_api, tasks):
        """They cost tokens, and one in front of a word hid it from the filter."""
        tasks()
        self._serve(fake_api, ["\x1b[1A\x1b[2K\x1b[31mfailed to start\x1b[0m", "\x1b[32mepoch 1"])

        assert insight.get_task_log(A)["lines"] == ["failed to start", "epoch 1"]
        assert insight.get_task_log(A, errors_only=True)["lines"] == ["failed to start"]

    def test_a_filter_searches_back_until_the_bound(self, fake_api, tasks, monkeypatch):
        """The agent must know that an empty result does not cover the whole log."""
        monkeypatch.setattr(insight, "LOG_BATCH", 10)
        monkeypatch.setattr(insight, "MAX_LOG_SCAN", 30)
        tasks()
        self._serve(fake_api, [f"line {n}" for n in range(100)])

        assert insight.get_task_log(A, pattern="LINE 75$")["lines"] == ["line 75"]
        missed = insight.get_task_log(A, pattern="line 5$")
        assert missed["lines"] == []
        assert missed["searched_lines"] == 30
        assert not missed["searched_whole_log"]
        assert "No line matches" in missed["note"]

    def test_says_when_there_is_no_log(self, fake_api, tasks):
        """A draft never ran."""
        tasks(status="created")
        self._serve(fake_api, [])

        log = insight.get_task_log(A)

        assert log["lines"] == []
        assert "created" in log["note"]

    def test_refuses_a_broken_pattern(self, fake_api):
        """The message says what is wrong with it."""
        with pytest.raises(ToolError, match="not a valid regular expression"):
            insight.get_task_log(A, pattern="(")


class TestScalarSeries:
    """How a metric developed."""

    def test_shares_the_points_between_the_series(self, fake_api, tasks):
        """The answer stays small however many series a metric has."""
        variants = {
            f"h{n}": {"metric": "loss", "variant": f"v{n:02}", "value": n} for n in range(12)
        }
        tasks(last_metrics={"h": variants})
        fake_api.on(
            "events.scalar_metrics_iter_histogram",
            lambda metrics, **_: {
                "loss": {v: {"x": [0], "y": [1 / 3]} for v in metrics[0]["variants"]}
            },
        )

        result = insight.get_scalar_series(A, "loss", points=200)

        assert fake_api.sent("events.scalar_metrics_iter_histogram")[0]["samples"] == 20
        assert len(result["series"]) == 10
        assert result["series_not_shown"] == ["v10", "v11"]
        assert result["series"]["v00"]["values"] == [0.333333]

    def test_a_value_reported_once_is_not_a_curve(self, fake_api, tasks):
        """The server leaves single values out of the curve."""
        tasks(last_metrics=metric_event("Summary", "final", 0.9))
        fake_api.on("events.scalar_metrics_iter_histogram", {})

        assert insight.get_scalar_series(A, "Summary", "final")["series"] == {
            "final": {"single_value": 0.9}
        }

    def test_an_unknown_metric_lists_the_known_ones(self, fake_api, tasks):
        """Without the noise of the machine monitoring."""
        tasks(last_metrics=metric_event("loss", "val", 1) | metric_event(":monitor:gpu", "0", 1))
        fake_api.on("events.scalar_metrics_iter_histogram", {})

        with pytest.raises(ToolError, match=r"no scalar acc\. It reported: loss / val$"):
            insight.get_scalar_series(A, "acc")


class TestPlotsAndImages:
    """What there is to look at."""

    def test_lists_names_and_urls_within_the_limit(self, fake_api, tasks):
        """Plot contents are never returned."""
        tasks()
        reported = {
            "plot": [{"metric": "cm", "variants": ["val", "test"]}],
            "training_debug_image": [{"metric": "samples", "variants": ["a"]}],
        }
        fake_api.on(
            "events.get_multi_task_metrics",
            lambda event_type, **_: {"metrics": reported[event_type]},
        )
        events = [
            {"metric": "samples", "variant": v, "iter": 3, "url": f"http://f/{v}"} for v in "ab"
        ]
        fake_api.on(
            "events.debug_images", {"metrics": [{"iterations": [{"iter": 3, "events": events}]}]}
        )

        found = insight.list_plots_and_images(A, limit=1)

        assert found["plots"] == [{"metric": "cm", "variant": "val"}]
        assert found["plots_not_shown"] == 1
        assert found["images"] == [
            {"metric": "samples", "variant": "a", "iteration": 3, "url": "http://f/a"}
        ]
        assert found["more_images"]


class TestDiff:
    """Why did one run do better than another."""

    def test_shows_only_the_differences(self, tasks):
        """Equal parts are named, not shown."""

        def add(task_id, *, lr, torch, credential, depth, value) -> None:
            tasks(
                task_id,
                hyperparams={
                    "General": {
                        "lr": {"value": lr},
                        "seed": {"value": "1"},
                        "api_key": {"value": credential},
                    }
                },
                script={
                    "repository": "https://git.io/a",
                    "diff": f"+x = {depth}",
                    "requirements": {"pip": f"# made by pip\ntorch=={torch}\nnumpy>=1"},
                },
                container={"image": "py", "arguments": f"-e KEY={credential}"},
                configuration={"net": {"value": f"a: 1\ndepth: {depth}\npassword: {credential}"}},
                last_metrics=metric_event("acc", "val", value),
            )

        add(A, lr="0.1", torch="2.0", credential="hunter1", depth=3, value=0.5)
        add(B, lr="0.2", torch="2.1", credential="hunter2", depth=4, value=0.8)
        tasks(C)

        two = insight.diff_experiments([A, B])

        assert two["differences"]["parameters"] == {
            "General/lr": ["0.1", "0.2"],
            "General/api_key": "differs only in a masked secret",
        }
        assert two["differences"]["requirements"] == {"torch": ["torch==2.0", "torch==2.1"]}
        assert two["differences"]["container"] == {"arguments": "differs only in a masked secret"}
        assert "-+x = 3\n++x = 4" in two["differences"]["uncommitted_changes"][B]
        assert "-depth: 3\n+depth: 4" in two["differences"]["configuration"]["net"][B]
        assert two["identical"] == ["code", "container_setup_script"]
        assert two["last_metrics"] == {"acc / val": [0.5, 0.8]}
        assert "hunter" not in str(two)

        three = insight.diff_experiments([A, B, C])
        assert three["differences"]["parameters"]["General/seed"] == ["1", "1", None]
        assert (
            three["differences"]["configuration"]["net"][C]
            == "not set, unlike the first experiment"
        )
        assert three["last_metrics"] == {"acc / val": [0.5, 0.8, None]}

    def test_long_differences_are_cut_and_counted(self, tasks):
        """A sweep over hundreds of parameters must not flood the agent."""
        for task_id in (A, B):
            tasks(
                task_id,
                hyperparams={"Args": {f"p{n}": {"value": f"{task_id[0]}{n}"} for n in range(150)}},
            )

        diff = insight.diff_experiments([A, B])

        assert len(diff["differences"]["parameters"]) == 100
        assert diff["not_shown"] == {"parameters": 50}

    def test_needs_two_different_experiments(self):
        """Comparing an experiment with itself is a mistake."""
        with pytest.raises(ToolError, match="two different"):
            insight.diff_experiments([A, A])


class TestRank:
    """Which run is best."""

    @pytest.fixture(autouse=True)
    def project(self, fake_api):
        """Serve a project whose experiments reported acc, and loss in two variants."""
        fake_api.on("projects.get_all_ex", {"projects": [{"id": "p1", "name": "vision"}]})
        known = [("acc", "acc"), ("loss", "train"), ("loss", "val")]
        fake_api.on(
            "projects.get_unique_metric_variants",
            {
                "metrics": [
                    {"metric": m, "metric_hash": f"h-{m}", "variant": v, "variant_hash": f"h-{v}"}
                    for m, v in known
                ]
            },
        )

    def test_asks_the_server_to_sort_and_leaves_out_runs_without_the_metric(self, fake_api):
        """Only the needed fields travel, also in a project with thousands of runs."""
        best = {"max_value": 0.9, "min_value": 0.1, "max_value_iteration": 7}
        fake_api.on(
            "tasks.get_all_ex",
            {
                "tasks": [
                    {
                        "id": A,
                        "name": "good",
                        "project": {"id": "p1", "name": "vision"},
                        "last_metrics": metric_event("acc", "acc", 0.8, **best),
                        "hyperparams": {
                            "General": {"lr": {"value": "0.1"}, "api_key": {"value": "hunter2"}}
                        },
                    },
                    {"id": B, "name": "never evaluated", "last_metrics": {}},
                ]
            },
        )

        ranked = insight.rank_experiments(
            "vision",
            "acc",
            status=["completed"],
            limit=5,
            parameters=["General/lr", "General/api_key"],
        )

        (query,) = fake_api.sent("tasks.get_all_ex")
        assert query["order_by"] == ["-last_metrics.h-acc.h-acc.max_value"]
        assert query["status"] == ["completed"]
        assert query["page_size"] == 6
        assert "last_metrics.h-acc.h-acc" in query["only_fields"]
        assert "hyperparams.General" in query["only_fields"]
        (row,) = ranked["experiments"]
        assert (row["rank"], row["value"], row["last"], row["iteration"]) == (1, 0.9, 0.8, 7)
        assert row["parameters"] == {"General/lr": "0.1", "General/api_key": "***"}
        assert not ranked["more"]

    @pytest.mark.parametrize(
        ("objective", "use", "order"),
        [
            ("min", "best", "last_metrics.h-loss.h-val.min_value"),
            ("min", "last", "last_metrics.h-loss.h-val.value"),
            ("max", "min", "-last_metrics.h-loss.h-val.min_value"),
        ],
    )
    def test_objective_gives_the_direction_and_use_the_value(self, fake_api, objective, use, order):
        """A loss is best when it is lowest."""
        fake_api.on("tasks.get_all_ex", {"tasks": []})

        ranked = insight.rank_experiments("vision", "loss", "val", objective=objective, use=use)

        assert fake_api.sent("tasks.get_all_ex")[0]["order_by"] == [order]
        assert "No experiment" in ranked["note"]

    @pytest.mark.parametrize(
        ("metric", "variant", "message"),
        [
            ("accuracy", None, "acc / acc, loss / train, loss / val"),
            ("loss", None, "choose one: loss / train, loss / val"),
            ("loss", "test", "loss / train, loss / val"),
        ],
    )
    def test_a_wrong_metric_is_answered_with_the_right_ones(self, metric, variant, message):
        """The agent can correct itself without another call."""
        with pytest.raises(ToolError, match=message):
            insight.rank_experiments("vision", metric, variant)

    def test_a_parameter_needs_its_section(self):
        """Otherwise its column would silently stay empty."""
        with pytest.raises(ToolError, match="Section/name"):
            insight.rank_experiments("vision", "acc", parameters=["lr"])


class TestQueuesAndWorkers:
    """Where experiments wait and run."""

    def test_queues_show_the_true_length_and_warn_without_workers(self, fake_api):
        """The server returns only the first entries, but counts all."""
        entries = [{"task": {"id": A, "name": "next"}, "added": "today"}]
        fake_api.on(
            "queues.get_all_ex",
            {
                "queues": [
                    {
                        "id": "q1",
                        "name": "gpu",
                        "entries": entries,
                        "entries_count": 40,
                        "workers": [],
                    },
                    {
                        "id": "q2",
                        "name": "cpu",
                        "entries": [],
                        "entries_count": 0,
                        "workers": [{"name": "w1"}],
                    },
                ]
            },
        )

        gpu, cpu = insight.list_queues()["queues"]

        assert gpu["waiting"] == 40
        assert gpu["next"] == [{"id": A, "name": "next", "queued_at": "today"}]
        assert "No worker" in gpu["note"]
        assert cpu["workers"] == ["w1"]
        assert "note" not in cpu

    def test_workers_show_what_they_run(self, fake_api):
        """The running time comes in milliseconds."""
        running = {"id": A, "name": "train", "running_time": 5_400_000, "last_iteration": 12}
        fake_api.on(
            "workers.get_all",
            {
                "workers": [
                    {
                        "id": "w1",
                        "task": running,
                        "project": {"id": "p1", "name": "vision"},
                        "queues": [{"name": "gpu"}],
                    },
                    {"id": "w2", "queues": [{"id": "q9"}]},
                ]
            },
        )

        result = insight.list_workers()

        busy, idle = result["workers"]
        assert not busy["idle"]
        assert busy["running"]["running_minutes"] == 90
        assert busy["running"]["project"] == "vision"
        assert busy["queues"] == ["gpu"]
        assert idle["idle"]
        assert idle["running"] is None
        assert result["idle"] == 1
