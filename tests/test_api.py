"""The session must give up in reasonable time, whatever happens to the server."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from clearml import Task
from clearml.backend_interface.base import InterfaceBase
from fastmcp.exceptions import ToolError

from clearml_mcp import api


class Server(ThreadingHTTPServer):
    """A ClearML server on this machine whose health the test decides."""

    status = 200
    requests = 0


class Handler(BaseHTTPRequestHandler):
    """Logs anybody in, and answers everything else with the status of the test."""

    server: Server  # ty: ignore[incompatible-mutable-override]

    def do_POST(self):
        """Answer one request."""
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.requests += 1
        code = 200 if "auth.login" in self.path else self.server.status
        token = jwt.encode(
            {"api_version": "2.35", "exp": time.time() + 9999, "iat": time.time()}, "k" * 32
        )
        body = json.dumps(
            {"meta": {"result_code": code, "result_msg": "x"}, "data": {"token": token}}
        ).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST  # noqa: N815

    def log_message(self, format: str, *args: object):  # noqa: A002
        """Stay quiet."""


@pytest.fixture
def server(monkeypatch):
    """A ClearML server on this machine whose health the test decides."""
    http = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setattr(InterfaceBase, "_default_session", None)
    monkeypatch.setattr(api, "PATIENCE_SECONDS", 0.5)
    monkeypatch.setenv("CLEARML_API_HOST", f"http://127.0.0.1:{http.server_port}")
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "a")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "b")
    monkeypatch.setattr(api, "_RETRIES", {"total": 0, "connect": 0})
    yield http
    http.shutdown()
    http.server_close()


@pytest.mark.parametrize("status", [502, 503])
def test_a_server_in_trouble_gives_an_error_and_is_not_flooded(server, status):
    """The SDK repeats a request that got 503 without end and without a pause."""
    api.get_session()
    server.status, server.requests = status, 0
    with pytest.raises(ToolError, match="server"):
        api.call("server.info")
    assert server.requests < 5


@pytest.mark.parametrize("trouble", ["502", "503", "gone"])
def test_sdk_code_gives_up_too(server, trouble):
    """The SDK repeats a failed request for ever, so without a limit the tool would never answer."""
    api.get_session()
    if trouble == "gone":
        server.shutdown()
        server.server_close()
    else:
        server.status = int(trouble)
    began = time.monotonic()
    with pytest.raises(ToolError, match="Lost the ClearML server"), api.sdk():
        Task.get_projects()
    assert time.monotonic() - began < 10


def test_a_bad_certificate_is_an_error(server, monkeypatch):
    """The SDK repeats the login for ever, and every other tool would wait for it."""
    monkeypatch.setenv("CLEARML_API_HOST", f"https://127.0.0.1:{server.server_port}")
    with pytest.raises(ToolError, match="certificate"):
        api.get_session()
