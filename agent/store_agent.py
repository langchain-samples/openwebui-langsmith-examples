"""Deep agent with a durable, per-(user, conversation) Store filesystem.

Files the agent writes persist in the LangGraph Store, isolated by a namespace
derived from the AUTHENTICATED Open WebUI user + chat (passed in the run config).
Messages are NOT persisted here — Open WebUI stays the conversation-history store
and re-sends the full conversation each turn (the pipe runs this graph stateless).
Exports a `graph(config)` async context-manager factory for distributed tracing.
"""

import contextlib
import os

import langsmith as ls
from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from langchain.chat_models import init_chat_model
from langgraph.config import get_config


def _build_model():
    base_url = os.environ.get("OPENAI_BASE_URL")
    kwargs = {"base_url": base_url} if base_url else {}
    return init_chat_model(os.environ.get("MODEL", "openai:gpt-5-mini"), **kwargs)


def _fs_namespace(rt):
    # Scope the Store filesystem to the authenticated user + conversation (passed by the pipe).
    # Prevents one user/chat from addressing another's files (IDOR).
    cfg = (get_config() or {}).get("configurable", {}) or {}
    user = str(cfg.get("owui_user_id") or "anon")
    chat = str(cfg.get("owui_chat_id") or "default")
    return (user, chat, "fs")


_agent = create_deep_agent(
    model=_build_model(),
    system_prompt=(
        "You are a report/document assistant with a persistent workspace. Write user-facing "
        "deliverables as files under the /output/ directory using write_file (and edit_file to "
        "revise). If a file already exists, read it and edit it in place rather than starting over. "
        "You may create multiple files when appropriate. Reply with a short summary of what you "
        "wrote or changed. Do not use shell/execute tools."
    ),
    backend=StoreBackend(namespace=_fs_namespace),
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
