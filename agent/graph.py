"""Tool-calling agent served by the standalone Agent Server.

Exports a `graph(config)` async context-manager factory (not a bare compiled
graph) so it can read the inbound distributed-trace context that Open WebUI's
pipe propagates via the `langsmith-trace` header, and nest the agent's runs
under the caller's LangSmith trace.
"""

import contextlib
import os

import langsmith as ls
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model


def _build_model():
    base_url = os.environ.get("OPENAI_BASE_URL")
    kwargs = {"base_url": base_url} if base_url else {}
    return init_chat_model(os.environ.get("MODEL", "openai:gpt-5-mini"), **kwargs)


def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"It's always sunny in {city}, 22°C."


_agent = create_agent(
    model=_build_model(),
    tools=[get_weather],
    system_prompt="You are a concise weather assistant.",
)


@contextlib.asynccontextmanager
async def graph(config):
    configurable = (config or {}).get("configurable", {})
    with ls.tracing_context(
        parent=configurable.get("langsmith-trace"),
        project_name=configurable.get("langsmith-project"),
        metadata=configurable.get("langsmith-metadata"),
        tags=configurable.get("langsmith-tags"),
    ):
        yield _agent
