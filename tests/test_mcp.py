"""MCP: Sentinel's tools served over MCP, and an MCP server's tools loaded for the agent."""

from __future__ import annotations

import sys
from typing import Any

import pytest

from sentinel import mcp
from sentinel.config import Settings
from sentinel.graphs.ask import build_ask_graph

EXPOSED = {"stock_quote", "company_profile", "financials", "sec_filings", "filings_search", "ask"}


async def test_the_server_lists_the_research_tools_not_the_personal_ones() -> None:
    names = {tool.name for tool in await mcp.build_server().list_tools()}
    assert names == EXPOSED  # no update_profile or schedule_brief: MCP over stdio has no user


async def test_a_server_tool_calls_the_agents_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class FakeQuote:
        async def ainvoke(self, args: dict[str, Any]) -> str:
            calls.append(args)
            return '{"ticker": "NVDA", "price": 190.5}'

    monkeypatch.setattr(mcp, "get_stock_quote", FakeQuote())
    result = await mcp.build_server().call_tool("stock_quote", {"ticker": "NVDA"})
    assert calls == [{"ticker": "NVDA"}]
    assert "190.5" in str(result)


async def test_no_servers_configured_means_no_extra_tools() -> None:
    assert await mcp.load_external_tools(Settings(_env_file=None)) == []  # type: ignore[call-arg]


async def test_a_server_that_fails_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    broken = {"broken": {"transport": "stdio", "command": "/no/such/command", "args": []}}
    settings = Settings(_env_file=None, mcp_servers=broken)  # type: ignore[call-arg]
    assert await mcp.load_external_tools(settings) == []
    assert "MCP server broken skipped" in caplog.text


async def test_sentinel_as_an_external_server_over_stdio() -> None:
    """The whole loop: start `sentinel mcp` as a subprocess and load its tools as a client."""
    own = {
        "sentinel": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "sentinel.cli", "mcp"],
        }
    }
    tools = await mcp.load_external_tools(Settings(_env_file=None, mcp_servers=own))  # type: ignore[call-arg]
    assert {tool.name for tool in tools} == EXPOSED
    graph = build_ask_graph(extra_tools=tools)  # the agent gets them next to its own
    assert "filings_search" in graph.nodes["tools"].bound.tools_by_name  # type: ignore[attr-defined]
