"""MCP (Model Context Protocol): Sentinel as a server, and other servers as the agent's tools.

MCP is a standard way for AI applications to offer and use tools. A **server** lists tools (a
name, a description, a JSON schema for the arguments) and runs them; a **client** (Claude
Desktop, an IDE, another agent) connects, reads the list, and calls them. The transport is
stdio (the client starts the server as a subprocess) or HTTP.

**Sentinel as a server** (`sentinel mcp`): the data and filings tools, plus `ask` (the whole
agent), so any MCP client can use them, e.g. in Claude Desktop's config:

    {"mcpServers": {"sentinel": {"command": "uv", "args": ["--directory", "/path/to/sentinel",
     "run", "sentinel", "mcp"]}}}

Each tool is a small wrapper that calls the same LangChain tool the agent uses, so behaviour
(errors as "Error: ..." text, caching) is identical. The profile and schedule tools aren't
exposed: they act for a user, and MCP's stdio transport has no user identity.

**Other servers as tools** (`SENTINEL_MCP_SERVERS`): a JSON object of name -> connection, in
`langchain-mcp-adapters`' format, e.g. `{"fetch": {"transport": "stdio", "command": "uvx",
"args": ["mcp-server-fetch"]}}`. At startup the app reads each server's tools and gives them to
the agent next to its own. A server that fails to start is skipped with a warning.

Alternatives: plain HTTP tool APIs (OpenAPI) instead of MCP; writing a LangChain tool per
external API by hand; MCP's other primitives (resources, prompts), not used here.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import BaseTool

from sentinel.config import Settings
from sentinel.tools import (
    get_company_profile,
    get_financials,
    get_stock_quote,
    list_sec_filings,
    search_filings,
)

log = logging.getLogger("sentinel.mcp")


# --- Sentinel as an MCP server -------------------------------------------------------------------


def build_server() -> Any:
    """An MCP server exposing Sentinel's research tools."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("sentinel")

    @server.tool()
    async def stock_quote(ticker: str) -> str:
        """Latest stock price and today's change for a ticker (Finnhub)."""
        return str(await get_stock_quote.ainvoke({"ticker": ticker}))

    @server.tool()
    async def company_profile(ticker: str) -> str:
        """Exchange, industry, market cap and shares outstanding for a ticker."""
        return str(await get_company_profile.ainvoke({"ticker": ticker}))

    @server.tool()
    async def financials(ticker: str, period: str = "annual") -> str:
        """Reported results from SEC filings: revenue, income, EPS, cash flow. period: annual or
        quarterly."""
        return str(await get_financials.ainvoke({"ticker": ticker, "period": period}))

    @server.tool()
    async def sec_filings(ticker: str) -> str:
        """Recent 10-K, 10-Q and 8-K filings with links."""
        return str(await list_sec_filings.ainvoke({"ticker": ticker}))

    @server.tool()
    async def filings_search(question: str, ticker: str | None = None) -> str:
        """Passages of stored 10-K / 10-Q text that best answer a question, with sources."""
        return str(await search_filings.ainvoke({"question": question, "ticker": ticker}))

    @server.tool()
    async def ask(question: str) -> str:
        """Ask Sentinel's research agent; it picks the tools and answers with sources."""
        from langchain_core.messages import HumanMessage

        from sentinel.config import get_settings
        from sentinel.graphs.ask import build_ask_graph
        from sentinel.graphs.state import RunContext
        from sentinel.observability import run_config

        config = run_config(get_settings(), run_name="mcp_ask", user_id="mcp", tags=["mcp"])
        result = await build_ask_graph().ainvoke(
            {"messages": [HumanMessage(question)]}, config=config, context=RunContext("mcp")
        )
        return str(result["messages"][-1].text)

    return server


# --- other MCP servers as the agent's tools ------------------------------------------------------


# GAP G33: external MCP tools run with no allow-list, timeout or output limit of our own.
async def load_external_tools(settings: Settings) -> list[BaseTool]:
    """The tools of every configured MCP server; a server that fails is skipped."""
    if not settings.mcp_servers:
        return []
    from langchain_mcp_adapters.client import MultiServerMCPClient

    tools: list[BaseTool] = []
    for name, connection in settings.mcp_servers.items():
        client = MultiServerMCPClient({name: connection})  # type: ignore[dict-item]
        try:
            server_tools = await client.get_tools()
        except Exception as exc:
            log.warning("MCP server %s skipped: %s", name, type(exc).__name__)
            continue
        log.info("MCP server %s: %d tool(s)", name, len(server_tools))
        tools += server_tools
    return tools
