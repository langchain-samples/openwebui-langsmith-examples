"""Deep agent with a durable per-(VERIFIED user, conversation) Store filesystem.

Same as store_agent.py, but the user dimension of the Store namespace comes from the
SERVER-VERIFIED OIDC identity (auth.py injects it into the reserved config key
`langgraph_auth_user`), NOT a client-supplied field — so file isolation is enforced by
the Agent Server, not the caller. Messages stay stateless (Open WebUI owns history and
re-sends the full conversation each turn; the pipe runs this graph stateless).
Exports a `graph(config)` async context-manager factory for distributed tracing.
"""

import contextlib
import os
import sys

import langsmith as ls
from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from langchain.chat_models import init_chat_model
from langgraph.config import get_config

# The whoami tool + verified-identity helper are shared with the plain LangGraph agent
# (oidc_langgraph_agent.py) so both invoke the SAME tool. Ensure this file's directory is
# importable so the sibling resolves however the Agent Server loads this module by path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from identity_tools import verified_identity, whoami  # noqa: E402


def _build_model():
    base_url = os.environ.get("OPENAI_BASE_URL")
    kwargs = {"base_url": base_url} if base_url else {}
    return init_chat_model(os.environ.get("MODEL", "openai:gpt-5-mini"), **kwargs)


def _fs_namespace(rt):
    # Scope the Store filesystem to the VERIFIED user + conversation. The user dimension is
    # the verified OIDC sub (server-injected, via identity_tools.verified_identity); the
    # conversation dimension is a non-identity client value. Prevents one user from
    # addressing another's files (IDOR).
    cfg = (get_config() or {}).get("configurable", {}) or {}
    user = verified_identity(cfg)
    chat = str(cfg.get("owui_chat_id") or "default")
    return (user, chat, "fs")


# --- OUT OF SCOPE (documented seam, NOT built) -------------------------------------------
# Downstream tokens: if a tool must call a downstream service on the user's behalf, do NOT
# reuse this login token. Decision tree:
#   same / federated IdP  -> RFC 8693 token exchange (Open WebUI ships ENABLE_OAUTH_TOKEN_EXCHANGE)
#   different / untrusted IdP -> token vault + delegated consent (store the user's downstream
#                               refresh token keyed by login sub; mint per call)
#   managed               -> LangChain Agent Auth
# Mint the downstream token INSIDE a business tool (never a model-facing tool, never returned
# to the model). The verified roles/groups claims (auth.py -> user["claims"]) are also
# available to gate @auth.on handlers by group — left as an extension.
# -----------------------------------------------------------------------------------------

_agent = create_deep_agent(
    model=_build_model(),
    tools=[whoami],
    system_prompt=(
        "You are a report/document assistant with a persistent workspace. Write user-facing "
        "deliverables as files under the /output/ directory using write_file (and edit_file to "
        "revise). If a file already exists, read it and edit it in place rather than starting over. "
        "You may create multiple files when appropriate. Reply with a short summary of what you "
        "wrote or changed. Do not use shell/execute tools. If the user asks who they are, or about "
        "their identity or account, call the whoami tool and report the verified identity it returns."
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
