"""Shared, server-verified identity helpers for the OIDC Agent Server.

Both agents on the OIDC server import from here so they use the SAME `whoami` tool and the
SAME notion of "who is the verified user":
  - oidc_store_agent.py      (deepagents `create_deep_agent`)
  - oidc_langgraph_agent.py  (a plain hand-authored LangGraph StateGraph)

Identity comes ONLY from the reserved, server-injected config key `langgraph_auth_user`,
which auth.py populates AFTER it validates the OIDC token (signature + issuer + audience).
It is never taken from client-supplied input. The raw access token is deliberately not kept
in config and is never returned by any tool here — identity fields only.
"""
from langchain_core.tools import tool
from langgraph.config import get_config


def verified_identity(cfg: dict) -> str:
    """The server-verified user id (OIDC `sub`) from injected config, or 'anon'.

    `cfg` is the `configurable` dict. Reserved keys `langgraph_auth_user` /
    `langgraph_auth_user_id` are set by the Agent Server from auth.py's return value and
    cannot be forged by the caller.
    """
    au = cfg.get("langgraph_auth_user")
    if isinstance(au, dict) and au.get("identity"):
        return str(au["identity"])
    if cfg.get("langgraph_auth_user_id"):
        return str(cfg["langgraph_auth_user_id"])
    return "anon"


@tool
def whoami() -> str:
    """Report the signed-in user's verified identity.

    Reads the server-injected, server-VERIFIED identity (auth.py's return value, placed in
    the reserved config key `langgraph_auth_user`) — the same trusted source the Store
    namespace uses. Read-only, identity fields only (name, email, subject). It never exposes
    the access token: the raw bearer credential is not retained server-side and never reaches
    this tool.
    """
    cfg = (get_config() or {}).get("configurable", {}) or {}
    au = cfg.get("langgraph_auth_user")
    if isinstance(au, dict) and au.get("identity"):
        name = au.get("display_name") or au["identity"]
        email = au.get("email") or "no-email-claim"
        return f"Verified user: {name} <{email}> (sub={au['identity']}), authenticated via OIDC."
    return "No verified identity is present on this request."
