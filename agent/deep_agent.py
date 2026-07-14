"""A deep agent that writes a report file, served by the standalone Agent Server.

Exports a `graph(config)` async context-manager factory (same distributed-trace
pattern as the weather agent in graph.py) so its runs nest under the Open WebUI
turn. Uses the default StateBackend, so files the agent writes with `write_file`
land in the run's state under DeepAgentState["files"] = {path: content}.
"""

import contextlib
import os

import langsmith as ls
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model


def _build_model():
    base_url = os.environ.get("OPENAI_BASE_URL")
    kwargs = {"base_url": base_url} if base_url else {}
    return init_chat_model(os.environ.get("MODEL", "openai:gpt-5-mini"), **kwargs)


# create_deep_agent ships filesystem tools (write_file, read_file, ls, ...) by
# default; no custom tool needed. The prompt steers it to write under /output/.
_agent = create_deep_agent(
    model=_build_model(),
    system_prompt=(
        "You are a concise report-writing assistant. When the user asks for a report or "
        "document, WRITE the full content to the path /output/report.md using the write_file "
        "tool (always under the /output/ directory), then reply in one short sentence telling "
        "the user the report is ready to download. Do not use shell/execute tools."
    ),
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
