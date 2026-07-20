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


def _field(user, key):
    """Read `key` from the server-injected auth user, whether dict OR object.

    IMPORTANT: on the standalone Agent Server, `langgraph_auth_user` is injected as a
    ProxyUser OBJECT (`langgraph_api.auth.custom.ProxyUser`), NOT the plain dict that
    auth.py returned (that dict form only appears for local/in-process invocation). So an
    `isinstance(user, dict)` check silently fails on the real server. Read standard fields
    (identity, display_name) as attributes; read custom claims (email) via mapping access.
    """
    if user is None:
        return None
    if isinstance(user, dict):
        return user.get(key)
    val = getattr(user, key, None)                 # standard BaseUser fields → attributes
    if val is not None:
        return val
    for accessor in ("get", "__getitem__"):        # custom claims (email, …) → mapping-style
        fn = getattr(user, accessor, None)
        if callable(fn):
            try:
                return fn(key)
            except Exception:  # noqa: BLE001
                pass
    return None


def verified_identity(cfg: dict) -> str:
    """The server-verified user id (OIDC `sub`) from injected config, or 'anon'.

    `cfg` is the `configurable` dict. Reserved keys `langgraph_auth_user` /
    `langgraph_auth_user_id` are set by the Agent Server from auth.py's return value and
    cannot be forged by the caller. `langgraph_auth_user` is a ProxyUser object on the
    standalone server (a dict in-process) — read via `_field`, with the id key as fallback.
    """
    ident = _field(cfg.get("langgraph_auth_user"), "identity") or cfg.get("langgraph_auth_user_id")
    return str(ident) if ident else "anon"


@tool
def whoami() -> str:
    """Report the signed-in user's verified identity.

    Reads the server-injected, server-VERIFIED identity (auth.py's return value, placed in
    the reserved config keys `langgraph_auth_user` / `langgraph_auth_user_id`) — the same
    trusted source the Store namespace uses. Read-only, identity fields only (name, email,
    subject). It never exposes the access token: the raw bearer credential is not retained
    server-side and never reaches this tool.
    """
    cfg = (get_config() or {}).get("configurable", {}) or {}
    au = cfg.get("langgraph_auth_user")
    ident = _field(au, "identity") or cfg.get("langgraph_auth_user_id")
    if ident:
        name = _field(au, "display_name") or _field(au, "name") or ident
        email = _field(au, "email") or "no-email-claim"
        return f"Verified user: {name} <{email}> (sub={ident}), authenticated via OIDC."
    return "No verified identity is present on this request."
