"""Generic OIDC auth for the standalone Agent Server.

Validates an RS256 OIDC bearer JWT against OIDC_JWKS_URL (signature + issuer, and
audience when OIDC_AUDIENCE is set). A valid token proceeds; anything else is
rejected (401). One resource-level threads handler gives per-user isolation (IDOR
guard). This file is loaded via langgraph.oidc.json's `auth.path`, so it applies
ONLY to the OIDC agent-server — the base three variants run auth-free on their own
server.
"""
from __future__ import annotations

import asyncio
import os

import jwt
from jwt import PyJWKClient
from langgraph_sdk import Auth

auth = Auth()

_ISSUER = os.environ.get("OIDC_ISSUER")
_AUDIENCE = os.environ.get("OIDC_AUDIENCE") or None
_JWKS_URL = os.environ.get("OIDC_JWKS_URL")

# Cache the JWKS client (it caches signing keys internally after the first fetch).
_jwks_client = PyJWKClient(_JWKS_URL) if _JWKS_URL else None


@auth.authenticate
async def authenticate(authorization: str | None) -> Auth.types.MinimalUserDict:
    if not _jwks_client or not _ISSUER:
        raise Auth.exceptions.HTTPException(
            status_code=500, detail="Server OIDC not configured (OIDC_ISSUER/OIDC_JWKS_URL)."
        )
    token = (authorization or "").removeprefix("Bearer ").strip()
    if not token:
        raise Auth.exceptions.HTTPException(status_code=401, detail="Missing bearer token")
    try:
        # PyJWKClient.get_signing_key_from_jwt does a BLOCKING network fetch of the JWKS.
        # @auth.authenticate runs on the ASGI event loop, so run the blocking call in a
        # thread to avoid stalling the loop. Fetched keys are cached in the client for reuse.
        signing_key = await asyncio.to_thread(_jwks_client.get_signing_key_from_jwt, token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],            # pin RS256: blocks alg=none / HS<->RS confusion
            issuer=_ISSUER,
            audience=_AUDIENCE,
            options={"verify_aud": bool(_AUDIENCE)},
        )
        # Build identity INSIDE the try so a signed-but-malformed token (e.g. no `sub`)
        # collapses to a clean 401 rather than an uncaught 500 + stack trace.
        return {
            "identity": claims["sub"],                    # -> langgraph_auth_user_id
            "email": claims.get("email"),
            "display_name": claims.get("name") or claims.get("email") or claims["sub"],
            "permissions": ["chat"],
            # Full VERIFIED claims (post signature/issuer/audience checks) — trusted. The
            # verified roles/groups live here for anyone who wants to gate @auth.on by group.
            # NOTE: we deliberately do NOT keep the raw access token here. To call a
            # downstream API/MCP on the user's behalf, mint a token scoped to THAT resource's
            # audience (RFC 8693 exchange / vault) — never pass this login token through.
            "claims": dict(claims),
        }
    except Exception:  # noqa: BLE001 — never leak validation internals to the client
        raise Auth.exceptions.HTTPException(status_code=401, detail="Invalid token")


# ---- Per-user thread isolation (IDOR guard) ----
# ONE resource-level handler covers EVERY thread action: create, read, update, delete,
# search, AND create_run. langgraph-api treats an unmatched (resource, action) pair as
# allow-with-no-filter, so registering only a subset would leave create_run/update/delete
# open — a user who learned another user's thread id could run on, read, or delete it.
@auth.on.threads
async def threads_owner(ctx: Auth.types.AuthContext, value: dict):
    # Stamp the owner on writes (create / create_run carry a mutable metadata dict)…
    if isinstance(value, dict):
        value.setdefault("metadata", {})["owner"] = ctx.user.identity
    # …and scope every read / list / mutation to threads this caller owns.
    return {"owner": ctx.user.identity}
