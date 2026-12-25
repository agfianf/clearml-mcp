"""Shared fixtures: a fake ClearML API so that unit tests never touch a server."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from clearml_mcp import api, cleanup


class FakeApi:
    """Stands in for ``api.call``: answers with canned data and records every request."""

    def __init__(self) -> None:
        """Start with no canned answers."""
        self.answers: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def on(
        self, endpoint: str, answer: dict[str, Any] | Callable[..., dict[str, Any]] | Exception
    ) -> None:
        """Set the answer of an endpoint: data, a function of the payload, or an error to raise."""
        self.answers[endpoint] = answer

    def __call__(self, endpoint: str, **payload: Any) -> dict[str, Any]:  # noqa: ANN401
        """Answer one request, failing loudly on an endpoint the test did not expect."""
        self.calls.append((endpoint, payload))
        if endpoint not in self.answers:
            raise AssertionError(f"Unexpected ClearML call: {endpoint} {payload}")
        answer = self.answers[endpoint]
        if isinstance(answer, Exception):
            raise answer
        return answer(**payload) if callable(answer) else answer

    def sent(self, endpoint: str) -> list[dict[str, Any]]:
        """Payloads sent to an endpoint, in order."""
        return [payload for name, payload in self.calls if name == endpoint]


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    """Replace the raw API with a fake one."""
    fake = FakeApi()
    monkeypatch.setattr(api, "call", fake)
    monkeypatch.setattr(api, "supports", lambda _version: True)
    # Without this, code that opens a session would reach the server in the developer's own clearml.conf.
    monkeypatch.setattr(api, "get_session", lambda: SimpleNamespace(host="http://user:pw@api"))
    monkeypatch.setattr(api, "task_url", lambda task_id, _project: f"http://web/{task_id}")
    return fake


@pytest.fixture(autouse=True)
def lists_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Keep saved file lists out of the home folder of the developer."""
    folder = tmp_path / "lists"
    monkeypatch.setattr(cleanup, "LISTS_FOLDER", folder)
    return folder
