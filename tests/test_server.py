"""Access modes decide which tools a client can see and call."""

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from clearml_mcp import api, clearml_mcp
from clearml_mcp.server import (
    DESTROYS,
    DESTRUCTIVE,
    READ,
    READ_ONLY,
    WRITE,
    Mode,
    apply_mode,
    get_mode,
)


def _server():
    server = FastMCP("test")
    server.tool(lambda: "r", name="look", tags={READ}, annotations=READ_ONLY)
    server.tool(lambda: "w", name="change", tags={WRITE})
    server.tool(lambda: "d", name="destroy", tags={DESTRUCTIVE}, annotations=DESTROYS)
    return server


@pytest.mark.parametrize(
    ("mode", "visible"),
    [
        (Mode.READ, {"look"}),
        (Mode.WRITE, {"look", "change"}),
        (Mode.FULL, {"look", "change", "destroy"}),
    ],
)
async def test_mode_hides_tools(mode, visible):
    """A hidden tool is neither listed nor callable."""
    server = _server()
    apply_mode(server, mode)
    async with Client(server) as client:
        assert {t.name for t in await client.list_tools()} == visible
        for name in {"look", "change", "destroy"} - visible:
            with pytest.raises(ToolError):
                await client.call_tool(name)


async def test_hints_reach_the_client():
    """Clients decide on asking for permission from these hints, so losing them silently would be dangerous."""
    async with Client(_server()) as client:
        hints = {
            t.name: t.annotations.model_dump(by_alias=True)
            for t in await client.list_tools()
            if t.annotations
        }
    assert hints["look"]["readOnlyHint"] is True
    assert hints["destroy"]["destructiveHint"] is True
    assert hints["destroy"]["readOnlyHint"] is False


def test_default_mode_cannot_delete(monkeypatch):
    """Without a setting the server may write but not delete."""
    monkeypatch.delenv("CLEARML_MCP_MODE", raising=False)
    assert get_mode() is Mode.WRITE


def test_unknown_mode_is_refused(monkeypatch):
    """A typo in the mode must not silently grant or drop access."""
    monkeypatch.setenv("CLEARML_MCP_MODE", "ful")
    with pytest.raises(ValueError, match="read, write, full"):
        get_mode()


async def test_a_lost_server_does_not_end_the_process(monkeypatch):
    """Unreachable is not an Exception, so nothing else would catch it."""

    def lost(*_args: object, **_payload: object):
        raise api.Unreachable("gone")

    monkeypatch.setattr(api, "call", lost)
    async with Client(clearml_mcp.mcp) as client:
        with pytest.raises(ToolError, match="Lost the ClearML server"):
            await client.call_tool("list_projects", {})
        assert await client.list_tools()
