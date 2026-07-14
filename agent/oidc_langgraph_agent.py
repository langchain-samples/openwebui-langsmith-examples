"""A plain, hand-authored LangGraph agent on the SAME OIDC Agent Server.

Not `create_deep_agent`, not `create_agent` — a minimal StateGraph tool-calling loop:

    START -> model -> (tools -> model)* -> END

Its whole point: **OIDC identity is a SERVER concern, not an agent-type concern.** This
graph is registered on the same server as the deep agent (langgraph.oidc.json), so it
inherits the identical token validation and per-user IDOR guard from auth.py, receives the
same server-injected `langgraph_auth_user` config, and calls the SAME `whoami` tool
(imported from identity_tools) — with none of the deepagents machinery.

Runs are stateless: Open WebUI owns history and re-sends the full conversation each turn.
Exports a `graph(config)` async context-manager factory so spans nest under the caller's
LangSmith trace (same pattern as oidc_store_agent.py).
"""

import contextlib
import os
import sys

import langsmith as ls
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# Sibling import: ensure this file's directory is importable so the shared tool resolves
# however the Agent Server loads this module by path (same guard as oidc_store_agent.py).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from identity_tools import whoami  # noqa: E402

TOOLS = [whoami]
_SYSTEM = (
    "You are a concise assistant. You have a `whoami` tool that returns the signed-in user's "
    "verified identity. When the user asks who they are, or about their identity or account, "
    "call `whoami` and report exactly what it returns. Otherwise answer normally."
)


def _build_model():
    base_url = os.environ.get("OPENAI_BASE_URL")
    kwargs = {"base_url": base_url} if base_url else {}
    return init_chat_model(os.environ.get("MODEL", "openai:gpt-5-mini"), **kwargs)


def build_graph(model):
    """Compile the tool-calling StateGraph around `model` (bound to TOOLS).

    Exposed as a function so tests can inject a mock model; production uses `_build_model()`.
    """
    bound = model.bind_tools(TOOLS)

    def call_model(state: MessagesState):
        messages = state["messages"]
        # Prepend the system turn once. Runs are stateless (full history arrives each turn),
        # and this node is re-entered after tools — so only prepend when it isn't there yet.
        if not messages or getattr(messages[0], "type", None) != "system":
            messages = [SystemMessage(content=_SYSTEM), *messages]
        return {"messages": [bound.invoke(messages)]}

    builder = StateGraph(MessagesState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "model")
    # tools_condition -> "tools" when the last AI message has tool calls, else END.
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    return builder.compile()


_compiled = build_graph(_build_model())


@contextlib.asynccontextmanager
async def graph(config):
    configurable = (config or {}).get("configurable", {})
    with ls.tracing_context(
        parent=configurable.get("langsmith-trace"),
        project_name=configurable.get("langsmith-project"),
        metadata=configurable.get("langsmith-metadata"),
        tags=configurable.get("langsmith-tags"),
    ):
        yield _compiled
