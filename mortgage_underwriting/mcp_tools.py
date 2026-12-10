"""Serves the calculators and policy retrieval on a local MCP server and connects the MCP client."""

import asyncio
import socket
import threading
import time
import traceback
import uvicorn
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.server.fastmcp import FastMCP
from typing import Any, Dict, List, Optional

from .calculators import calculator_tools
from .policy_rag import retrieve_relevant_policies, vectorstore
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Define the MCP Tool Server

# =================================================================
# =================================================================
MCP_HOST, MCP_PORT = "127.0.0.1", 8765

# One FastMCP server for the whole team. The host and port are set here, in the constructor;
# streamable_http_app() in the next cell serves it at http://127.0.0.1:8765/mcp.
mcp_server = FastMCP("underwriting-tools", host=MCP_HOST, port=MCP_PORT)

# Register the 7 calculators exactly as they are written in Part A. tool() reads each
# function's name, type hints and docstring to build the tool's name, JSON schema and
# description, so there is one definition of every tool rather than one for Python and
# another for MCP.
for fn in calculator_tools:
    mcp_server.tool()(fn)


# =================================================================
# =================================================================
@mcp_server.tool()
def retrieve_policies(query: str) -> str:
    """Retrieve the underwriting policy sections most relevant to a query.

    Args:
        query: Natural-language description of the policy topic

    Returns:
        Relevant policy text from underwriting_policies.pdf, grouped by section
    """
    # Reuse the Part C retriever against the vector store built there, so the text an agent
    # receives over MCP is identical to the in-process result tested above.
    return retrieve_relevant_policies(query, vectorstore)


print("✅ MCP tool server defined!")
print("\n🔧 Registered MCP tools:")
for fn in calculator_tools:
    print(f"  • {fn.__name__}")
print("  • retrieve_policies (RAG)")


# Start the MCP Server + Health Check

def serve_in_thread(app, host: str, port: int, label: str):
    """Run an ASGI app with uvicorn on a background daemon thread (with its own event loop)."""
    config = uvicorn.Config(app, host=host, port=port, loop="asyncio",
                            log_level="error", access_log=False)
    server = uvicorn.Server(config)
    crash: Dict[str, str] = {}

    def _run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(server.serve())
        except BaseException:
            crash["error"] = traceback.format_exc()
        finally:
            loop.close()

    thread = threading.Thread(target=_run, daemon=True, name=f"uvicorn:{label}")
    thread.start()
    return server, thread, crash


def wait_for_port(host: str, port: int, timeout: float = 20.0) -> bool:
    """Poll a TCP port until it accepts connections (server is up) or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


_running_mcp = globals().get("_mcp_uvicorn")
if _running_mcp is not None and _running_mcp.started:
    print(f"ℹ️ MCP server already running on http://{MCP_HOST}:{MCP_PORT}/mcp - reusing it")
else:
    _mcp_uvicorn, _mcp_thread, _mcp_crash = serve_in_thread(
        mcp_server.streamable_http_app(), MCP_HOST, MCP_PORT, "mcp-tools"
    )
    # Fail loud: stop the notebook if the server does not come up
    if not wait_for_port(MCP_HOST, MCP_PORT):
        raise RuntimeError(
            f"MCP server did not start listening on port {MCP_PORT} within 20s.\n"
            + _mcp_crash.get("error", "No traceback captured.")
        )
    print(f"✅ MCP server is up on http://{MCP_HOST}:{MCP_PORT}/mcp")


# Connect to the MCP Server as a Client

mcp_client = MultiServerMCPClient(
    {
        "underwriting_tools": {
            "url": f"http://{MCP_HOST}:{MCP_PORT}/mcp",
            "transport": "streamable_http",
        },
    }
)

EXPECTED_TOOLS = {
    "calculate_dti_ratio",
    "calculate_ltv_ratio",
    "calculate_reserves",
    "calculate_housing_expense_ratio",
    "check_credit_score_policy",
    "check_large_deposits",
    "calculate_total_debt_obligations",
    "retrieve_policies",
}

mcp_tools = asyncio.run(mcp_client.get_tools())
loaded = {t.name for t in mcp_tools}

# Deliberately strict: a partial/empty tool set must stop the notebook.
if loaded != EXPECTED_TOOLS:
    raise RuntimeError(
        f"Expected tools {sorted(EXPECTED_TOOLS)} but loaded {sorted(loaded)}. "
        "Check that the MCP server started cleanly."
    )

tool_map = {t.name: t for t in mcp_tools}

# Every MCP call is logged per case_id - DeepEval uses this log in Section 8.
MCP_CALL_LOG: Dict[str, List[Dict[str, Any]]] = {}


def mcp_text(result) -> str:
    """Convert an MCP tool result to plain text.

    langchain-mcp-adapters returns MCP content blocks, e.g.
    [{'type': 'text', 'text': 'LTV Ratio: 77.67% ...'}], so we join the text blocks.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in result
        )
    return str(result)


async def call_mcp_tool(name: str, args: Dict[str, Any], case_id: Optional[str] = None) -> str:
    """Invoke one MCP tool (client -> server round trip) and return its text output."""
    if name not in tool_map:
        raise KeyError(f"Unknown MCP tool '{name}'. Available: {sorted(tool_map)}")
    raw_result = await tool_map[name].ainvoke(args)   # MCP round trip
    output = mcp_text(raw_result)
    if case_id:
        MCP_CALL_LOG.setdefault(case_id, []).append(
            {"tool": name, "args": args, "output": output}
        )
    return output


print(f"✅ Loaded {len(mcp_tools)} MCP tools: {sorted(loaded)}")
