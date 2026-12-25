"""Thin layer over the raw ClearML API.

The SDK's typed request classes stop at API 2.23, while the bulk, tag and file clean-up options used here are newer, so these calls go through the SDK session as plain JSON.
"""

import re
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, cast

import requests
from clearml.backend_api import Session
from clearml.backend_api.session.session import MaxRequestSizeError
from clearml.backend_interface.base import InterfaceBase
from clearml.config import config_obj
from fastmcp.exceptions import ToolError

PAGE_SIZE = 500
BATCH_SIZE = 100
HTTP_OK = 200

# The SDK default is 240 retries with a back-off of up to two minutes, which leaves a tool call hanging for hours when the server or the VPN is down.
_RETRIES = {
    "total": 3,
    "connect": 3,
    "read": 3,
    "redirect": 3,
    "status": 3,
    "backoff_factor": 0.5,
    "backoff_max": 5.0,
}

_ID = re.compile(r"^[0-9a-f]{32}$")
_session_lock = threading.Lock()


# How long SDK code that runs over many requests, such as a dataset upload, may wait for the server to come back.
PATIENCE_SECONDS = 30.0
SERVER_ERROR = 500


class Unreachable(BaseException):
    """The server cannot be reached.

    Not an Exception, because the SDK catches every Exception around a request and tries again without end.
    """


def _bounded(request: Callable[..., requests.Response]) -> Callable[..., requests.Response]:
    """Report the two failures that the SDK session repeats forever: a bad certificate, and 503 during maintenance."""

    def send(*args: Any, **kwargs: Any) -> requests.Response:  # noqa: ANN401
        try:
            response = request(*args, **kwargs)
        except requests.exceptions.SSLError as e:
            raise Unreachable(f"the TLS certificate was not accepted: {e}") from e
        if response.status_code == requests.codes.service_unavailable:
            raise Unreachable("it answers 503, so it is restarting or in maintenance")
        return response

    return send


class BoundedSession(Session):
    """SDK session that gives up in reasonable time, so that a tool call never hangs."""

    # Connect and read timeouts. The SDK waits five minutes for an answer.
    _session_timeout = (10.0, 120.0)
    _write_session_timeout = (10.0, 120.0)

    @property
    def _Session__http_session(self) -> requests.Session:  # noqa: N802
        """The private HTTP session of the parent class, caught here because the parent logs in while it is constructed."""
        return self._http

    @_Session__http_session.setter
    def _Session__http_session(self, http: requests.Session) -> None:  # noqa: N802
        http.request = _bounded(http.request)
        self._http = http

    def send(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        """Send a request of the SDK, waiting a while for a server that is away and then giving up."""
        end = time.monotonic() + PATIENCE_SECONDS
        while True:
            try:
                result = super().send(*args, **kwargs)
            except (MaxRequestSizeError, *InterfaceBase._JSON_EXCEPTION):  # noqa: SLF001
                raise
            except (Exception, Unreachable) as e:
                problem = str(e)
            else:
                if result is None or result.meta.result_code <= SERVER_ERROR:
                    return result
                problem = str(result.meta)
            if time.monotonic() > end:
                raise Unreachable(problem)
            time.sleep(1)


@contextmanager
def sdk() -> Generator[None]:
    """Run SDK code on the bounded session and turn a server that is away into a tool error."""
    get_session()
    try:
        yield
    except Unreachable as e:
        raise ToolError(f"Lost the ClearML server, check the network or VPN: {e}") from e


def get_session() -> Session:
    """Return the session shared with the SDK, opening it with short retries on first use."""
    with _session_lock:
        if not InterfaceBase._default_session:  # noqa: SLF001
            try:
                session = BoundedSession(
                    initialize_logging=False,
                    config=config_obj,  # ty: ignore[invalid-argument-type]
                    http_retries_config=dict(_RETRIES),
                )
            except (Exception, Unreachable) as e:
                raise ToolError(
                    f"Cannot reach the ClearML server, check the network or VPN and clearml.conf: {e}"
                ) from e
            InterfaceBase._set_default_session(session)  # noqa: SLF001
        return cast("Session", InterfaceBase._default_session)  # noqa: SLF001


def call(endpoint: str, **payload: Any) -> dict[str, Any]:  # noqa: ANN401
    """Call ``service.action`` and return its data, raising a readable error when the server refuses."""
    service, action = endpoint.split(".", 1)
    try:
        response = get_session().send_request(service, action, method="post", json=payload)
        body = response.json()
    except ToolError:
        raise
    except (Exception, Unreachable) as e:
        raise ToolError(f"ClearML {endpoint} failed: {e}") from e
    meta = body.get("meta") or {}
    if meta.get("result_code") != HTTP_OK:
        raise ToolError(
            f"ClearML {endpoint} refused: {meta.get('result_msg') or response.status_code}"
        )
    return body.get("data") or {}


def supports(api_version: str) -> bool:
    """Whether the connected server speaks at least this API version."""
    get_session()
    return bool(Session.check_min_api_version(api_version))


def is_id(value: str) -> bool:
    """Whether the value looks like a ClearML object id."""
    return bool(_ID.match(value))


def chunks(ids: list[str], size: int = BATCH_SIZE) -> Iterator[list[str]]:
    """Split ids into batches the server handles comfortably in one call."""
    for start in range(0, len(ids), size):
        yield ids[start : start + size]


def fetch_all(endpoint: str, key: str, max_items: int, **query: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Page through a ``get_all_ex`` endpoint until it is exhausted or max_items is reached."""
    items: list[dict[str, Any]] = []
    page = 0
    while len(items) < max_items:
        batch = call(endpoint, page=page, page_size=PAGE_SIZE, **query).get(key) or []
        items.extend(batch)
        if len(batch) < PAGE_SIZE:
            break
        page += 1
    return items[:max_items]


def batch_call(
    endpoint: str,
    ids: list[str],
    **payload: Any,  # noqa: ANN401
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Run a ``*_many`` endpoint in batches and return (succeeded, failed).

    These endpoints answer 200 even when some ids fail, so the failures are returned and must be reported.
    """
    succeeded: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for batch in chunks(ids):
        try:
            data = call(endpoint, ids=batch, **payload)
        except ToolError as e:
            failed.extend({"id": id_, "error": str(e)} for id_ in batch)
            continue
        succeeded.extend(data.get("succeeded") or [])
        for failure in data.get("failed") or []:
            error = failure.get("error") or {}
            failed.append({"id": failure.get("id", ""), "error": error.get("msg") or str(error)})
    return succeeded, failed


def get_tasks(ids: Iterable[str], fields: list[str]) -> list[dict[str, Any]]:
    """Fetch tasks by id in the order given, failing when one does not exist."""
    wanted = list(dict.fromkeys(ids))
    if not wanted:
        raise ToolError("Give at least one experiment id")
    malformed = [i for i in wanted if not is_id(i)]
    if malformed:
        raise ToolError(f"Not an experiment id: {', '.join(malformed)}. Find ids with search_tasks")
    found: dict[str, dict[str, Any]] = {}
    for batch in chunks(wanted, PAGE_SIZE):
        # search_hidden: experiments of pipelines and datasets live in hidden projects.
        data = call(
            "tasks.get_all_ex",
            id=batch,
            only_fields=["id", *fields],
            search_hidden=True,
            page=0,
            page_size=PAGE_SIZE,
        )
        found.update({t["id"]: t for t in data.get("tasks") or []})
    missing = [i for i in wanted if i not in found]
    if missing:
        raise ToolError(f"No such experiment: {', '.join(missing)}")
    return [found[i] for i in wanted]


def get_task(task_id: str) -> dict[str, Any]:
    """Fetch one task with all its fields."""
    if not is_id(task_id):
        raise ToolError(f"Not an experiment id: {task_id}. Find ids with search_tasks")
    return call("tasks.get_by_id", task=task_id)["task"]


def find_project(name_or_id: str) -> dict[str, Any] | None:
    """Look a project up by exact name or id."""
    query: dict[str, Any] = (
        {"id": [name_or_id]} if is_id(name_or_id) else {"name": f"^{re.escape(name_or_id)}$"}
    )
    found = call(
        "projects.get_all_ex",
        only_fields=["id", "name", "description", "tags", "system_tags"],
        search_hidden=True,
        **query,
    )
    return next(iter(found.get("projects") or []), None)


def resolve_project(name_or_id: str, *, create: bool = False) -> dict[str, Any]:
    """Return a project, refusing an unknown name unless it may be created.

    The server creates a missing project by itself when it is given a name, so a typo would silently scatter experiments over new projects.
    """
    project = find_project(name_or_id)
    if project:
        return project
    if create and not is_id(name_or_id):
        return {
            "id": call("projects.create", name=name_or_id, description="")["id"],
            "name": name_or_id,
        }
    last = name_or_id.rsplit("/", 1)[-1]
    similar = (
        call(
            "projects.get_all_ex",
            name=f"(?i){re.escape(last)}",
            only_fields=["name"],
            page=0,
            page_size=5,
        ).get("projects")
        or []
    )
    hint = f" Similar: {', '.join(p['name'] for p in similar)}." if similar else ""
    raise ToolError(f"No project named {name_or_id!r}.{hint}")


def resolve_queue(name_or_id: str) -> dict[str, Any]:
    """Return a queue, refusing an unknown name because the server would create an empty queue that no worker watches."""
    queues = (
        call("queues.get_all_ex", only_fields=["id", "name", "display_name", "workers"]).get(
            "queues"
        )
        or []
    )
    for queue in queues:
        if name_or_id in (queue["id"], queue["name"], queue.get("display_name")):
            return queue
    raise ToolError(
        f"No queue named {name_or_id!r}. Queues: {', '.join(q['name'] for q in queues) or 'none'}"
    )


def project_names(ids: Iterable[str | None]) -> dict[str, str]:
    """Map project ids to names in one call."""
    wanted = sorted({i for i in ids if i})
    if not wanted:
        return {}
    data = call("projects.get_all_ex", id=wanted, only_fields=["id", "name"], search_hidden=True)
    return {p["id"]: p["name"] for p in data.get("projects") or []}


def ref_id(value: str | dict[str, Any] | None) -> str | None:
    """Return the id of a reference, which ``get_all_ex`` expands to an object and ``get_by_id`` leaves as a string."""
    return value.get("id") if isinstance(value, dict) else value


def task_url(task_id: str, project_id: str | None) -> str | None:
    """Web page of an experiment, or None when the web address is not configured."""
    try:
        host = Session.get_app_server_host()
    except Exception:
        return None
    return f"{host.rstrip('/')}/projects/{project_id or '*'}/experiments/{task_id}/output/log"
