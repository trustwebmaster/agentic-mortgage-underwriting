"""Runtime setup, shared imports and API configuration."""



# Import Core Libraries

import copy
import json
import logging
import operator
import os
import re
import asyncio
import nest_asyncio
import socket
import threading
import time
import traceback
import uuid
from typing import Annotated, TypedDict, List, Dict, Any, Optional, Literal
from datetime import datetime
from pydantic import BaseModel, Field

# Colab/Jupyter compatibility for background asyncio services.
nest_asyncio.apply()

# LangChain & LangGraph
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command          # Native HITL: pause / resume
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

# Vector Store for RAG
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# Local servers (host the MCP tool server and the Critic A2A service)
import httpx
import uvicorn
from starlette.applications import Starlette

# MCP - Model Context Protocol (tool server + client)
from mcp.server.fastmcp import FastMCP
from langchain_mcp_adapters.client import MultiServerMCPClient

# A2A - Agent-to-Agent protocol (agent service + client)
from a2a import types as a2a_types
from a2a.client import A2ACardResolver, ClientFactory, ClientConfig
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater

# Keep notebook output clean: silence warnings and quiet the noisy service loggers.
import warnings
warnings.filterwarnings("ignore")                 # hide deprecation / runtime warnings
logging.captureWarnings(True)

# MCP / HTTP / A2A libraries log every request at INFO level - raise them to ERROR so only
# genuine problems surface in the output.
for _logger_name in ["mcp", "httpx", "httpcore", "uvicorn", "uvicorn.access", "uvicorn.error",
                     "sse_starlette", "a2a", "asyncio", "langchain", "chromadb", "deepeval"]:
    logging.getLogger(_logger_name).setLevel(logging.ERROR)

# The MCP streamable-HTTP server logs a harmless "standalone SSE writer / ClosedResourceError"
# at ERROR level whenever a short-lived client session closes. Filter that one message out.
class _DropSSEClosed(logging.Filter):
    def filter(self, record):
        return "standalone SSE writer" not in record.getMessage()

for _n in ("mcp.server.streamable_http", "mcp"):
    logging.getLogger(_n).addFilter(_DropSSEClosed())
logging.getLogger("mcp.server.streamable_http").setLevel(logging.CRITICAL)

print("✅ All libraries imported successfully!")
print("\n🎉 Environment setup complete! You're ready to build the system.")


# ── API configuration ─────────────────────────────────────────────────────────
# Reads config.json (copy config.example.json) or falls back to environment
# variables that are already set. Never commit config.json.
CONFIG_PATH = os.environ.get("CONFIG_PATH", "config.json")
config = {}
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

for env_name, key in (("OPENAI_API_KEY", "API_KEY"),
                      ("OPENAI_API_BASE", "OPENAI_API_BASE"),
                      ("TAVILY_API_KEY", "TAVILY_API_KEY")):
    if config.get(key):
        os.environ[env_name] = config[key]

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set: add it to config.json or your environment.")
