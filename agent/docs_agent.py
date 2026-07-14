"""LangChain-ecosystem documentation Q&A agent — a plain LangGraph StateGraph.

This is the agent the LangSmith **evals** demo drives (see `seeding/`). It is a
hand-authored tool-calling loop — NOT `create_agent` / `create_deep_agent`:

    START -> model -> (tools -> model)* -> END

Two things make it a good evals teaching target:

1. **A knowable right answer.** Its tools return correct LangChain-ecosystem
   facts (min Python version, canonical docs domain), so responses can be scored
   both by deterministic reference checks AND by LLM-as-judge.

2. **The quality lever is the PROMPT, pulled from LangSmith Prompt Hub.** The
   system prompt is a managed prompt (`openwebui-docs-qa`) with two tagged
   versions: `:baseline` (weak — "answer from memory") and `:production` (grounded —
   "always call a tool, cite docs.langchain.com, stay in scope"). `production` is
   LangSmith's reserved environment tag, so the deployed agent pulls `:production`
   like a real production runtime; offline experiments pull each version and compare,
   so the before/after delta in LangSmith is literally "prompt v1 vs v2 from the hub".

Same `graph(config)` async-CM tracing factory as `graph.py`, so the agent's spans
nest under the caller's LangSmith trace (the Open WebUI pipe or the SDK seeder).
"""

import contextlib
import os

import langsmith as ls
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# ── Canned documentation the agent's tools serve ────────────────────────────────
# Self-contained stand-in for a real docs search. Every value here is CORRECT — the
# demo's quality lever is the prompt (grounded vs. not), not a wrong fact in a tool.
DOCS_URL = "https://docs.langchain.com"

CONCEPTS_DB = {
    "langchain": {
        "tagline": "The framework for building LLM applications.",
        "first_released": "2022",
        "package": "langchain",
        "min_python": "3.10+",
        "docs_url": f"{DOCS_URL}/oss/python/langchain/overview",
        "summary": "Chains, agents, retrievers, and 700+ integrations for composing LLM calls with tools, memory, and structured output.",
    },
    "langgraph": {
        "tagline": "Build stateful, multi-actor agents as graphs.",
        "first_released": "2024",
        "package": "langgraph",
        "min_python": "3.10+",
        "docs_url": f"{DOCS_URL}/oss/python/langgraph/overview",
        "summary": "Models agents as graphs: nodes are functions, edges are control flow, a typed state is threaded between them. Built-in persistence, interrupts, and streaming.",
    },
    "langsmith": {
        "tagline": "Observability and evaluation for LLM apps.",
        "first_released": "2023",
        "package": "langsmith",
        "min_python": "3.9+",
        "docs_url": f"{DOCS_URL}/langsmith/home",
        "summary": "Captures traces of every LLM/tool call; datasets, offline and online evals, Prompt Hub, and annotation queues. Framework-agnostic.",
    },
    "deep agents": {
        "tagline": "Long-horizon agents with planning, memory, and subagents.",
        "first_released": "2024",
        "package": "deepagents",
        "min_python": "3.10+",
        "docs_url": f"{DOCS_URL}/labs/deep-agents/overview",
        "summary": "Wraps create_agent with a TodoList planner, virtual filesystem, and SubAgentMiddleware for context isolation. Inspired by Claude Code's harness.",
    },
}

SETUP_GUIDES_DB = {
    "installation": (
        "Install the core packages with uv:\n\n"
        "    uv add langchain langgraph langsmith langchain-openai\n\n"
        "Minimum supported Python is 3.10 for langchain/langgraph and 3.9 for langsmith.\n"
        f"Reference: {DOCS_URL}/oss/python/langchain/install"
    ),
    "environment": (
        "Recommended environment variables for a LangChain + LangSmith app:\n\n"
        "    LANGSMITH_API_KEY=lsv2_...\n"
        "    LANGSMITH_TRACING=true\n"
        "    LANGSMITH_PROJECT=my-project\n\n"
        f"Reference: {DOCS_URL}/langsmith/observability-quickstart"
    ),
    "deployment": (
        "Deploy a LangGraph app on the LangGraph Platform: add a langgraph.json pointing at your "
        "compiled graph, declare deps, and deploy via the LangSmith UI or the langgraph CLI.\n"
        f"Reference: {DOCS_URL}/langgraph-platform/deployment-quickstart"
    ),
    "evaluation": (
        "Build an offline evaluation: (1) create a dataset (client.create_dataset), (2) write an "
        "evaluator returning {\"key\": ..., \"score\": ...}, (3) run langsmith.evaluate(target, data, "
        "evaluators=[...]). For online evaluation, register a run rule so every new trace is scored.\n"
        f"Reference: {DOCS_URL}/langsmith/evaluation"
    ),
}


@tool
def lookup_concept(concept_name: str) -> str:
    """Look up a LangChain-ecosystem concept (langchain, langgraph, langsmith, deep agents).

    Returns tagline, first release year, package name, minimum Python version, the canonical
    documentation URL, and a short summary.
    """
    key = concept_name.lower().strip()
    for db_key, d in CONCEPTS_DB.items():
        if key in db_key or db_key in key:
            return (
                f"**{db_key.title()}** — {d['tagline']}\n"
                f"- First released: {d['first_released']}\n"
                f"- Package: `{d['package']}`\n"
                f"- Minimum Python: {d['min_python']}\n"
                f"- Docs: {d['docs_url']}\n\n"
                f"{d['summary']}"
            )
    available = ", ".join(k.title() for k in CONCEPTS_DB)
    return f"Concept '{concept_name}' not found. Available: {available}"


@tool
def get_setup_guide(topic: str) -> str:
    """Get a setup/how-to guide for a LangChain-ecosystem topic.

    Topics: installation, environment, deployment, evaluation.
    """
    key = topic.lower().strip()
    for db_key, content in SETUP_GUIDES_DB.items():
        if key in db_key or db_key in key:
            return f"**{db_key.title()} guide**\n\n{content}"
    available = ", ".join(SETUP_GUIDES_DB)
    return f"Topic '{topic}' not found. Available: {available}"


TOOLS = [lookup_concept, get_setup_guide]

# ── Prompt (managed in LangSmith Prompt Hub) ────────────────────────────────────
PROMPT_NAME = os.environ.get("DOCS_QA_PROMPT_NAME", "openwebui-docs-qa")

# Bundled fallback == the `:prod` (grounded) prompt, so the agent still behaves
# correctly if Prompt Hub is unreachable (offline verification, or no API key).
_GROUNDED_SYSTEM = (
    "You are a LangChain-ecosystem documentation assistant. You answer questions about "
    "LangChain, LangGraph, LangSmith, and Deep Agents.\n\n"
    "Rules:\n"
    "1. ALWAYS call a documentation tool (`lookup_concept` or `get_setup_guide`) before "
    "answering a factual question, and ground every claim in what the tool returns. Do not "
    "answer LangChain-ecosystem facts from memory.\n"
    "2. When you reference documentation, cite only docs.langchain.com URLs (returned by the "
    "tools). Never recommend the stale python.langchain.com or js.langchain.com domains.\n"
    "3. Stay within the LangChain ecosystem. Politely decline questions outside it (general "
    "coding, other vendors, off-topic) and redirect to a LangChain-relevant version.\n"
    "Be concise and professional."
)
_FALLBACK_PROMPT = ChatPromptTemplate(
    [("system", _GROUNDED_SYSTEM), ("placeholder", "{messages}")]
)


def _pull_prompt() -> ChatPromptTemplate:
    """Pull the agent's system prompt from LangSmith Prompt Hub, with a safe fallback.

    Security (Corridor "safe manifest loading"): we pull our OWN PRIVATE prompt by name
    (no owner handle), with include_model=False and WITHOUT dangerously_pull_public_prompt.
    A pulled prompt is executable configuration, so we accept ONLY a plain ChatPromptTemplate
    — never a RunnableSequence carrying a bound model — and otherwise fall back to the
    bundled template. This also keeps the graph buildable offline / without an API key.
    """
    ref = os.environ.get("DOCS_QA_PROMPT_REF", f"{PROMPT_NAME}:production")
    try:
        from langsmith import Client

        pulled = Client().pull_prompt(ref)  # include_model defaults to False
        if isinstance(pulled, ChatPromptTemplate):
            return pulled
        # A bound-model runnable (prompt | model) or unexpected shape → reject, use fallback.
        return _FALLBACK_PROMPT
    except Exception:
        return _FALLBACK_PROMPT


def _build_model():
    base_url = os.environ.get("OPENAI_BASE_URL")
    kwargs = {"base_url": base_url} if base_url else {}
    return init_chat_model(os.environ.get("MODEL", "openai:gpt-5-mini"), **kwargs)


def build_graph(model, prompt_template: ChatPromptTemplate):
    """Compile the tool-calling StateGraph around `model` and a system prompt template.

    Both injectable: offline experiments build one graph per Prompt Hub version, and tests
    inject a mock model + a fixed template. Production uses `_build_model()` + `_pull_prompt()`.
    """
    bound = model.bind_tools(TOOLS)

    def call_model(state: MessagesState):
        # User turns flow through the ("placeholder", "{messages}") slot as distinct message
        # objects — never string-interpolated into the system prompt (trust-boundary hygiene).
        prompt_value = prompt_template.invoke({"messages": state["messages"]})
        return {"messages": [bound.invoke(prompt_value)]}

    builder = StateGraph(MessagesState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    return builder.compile()


_compiled = build_graph(_build_model(), _pull_prompt())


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
