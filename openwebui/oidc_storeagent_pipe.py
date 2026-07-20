"""
title: OIDC Store Report Agent (LangGraph)
id: langgraph_oidc_store_report
description: Deep agent behind Keycloak SSO. Open WebUI forwards the signed-in user's verified OAuth access token; the standalone Agent Server validates it (RS256/JWKS) and isolates the durable Store filesystem by the verified IdP sub. Messages stay stateless (Open WebUI owns chat history). One unified LangSmith trace per turn.
requirements: langsmith, langgraph-sdk, pyjwt
"""

import io
import os
import uuid

import jwt  # decode (UNVERIFIED) the forwarded token's `sub` only to locate the Store namespace
import langsmith as ls
from langgraph_sdk import get_client
from pydantic import BaseModel, Field

# Open WebUI internal modules — importable because the pipe runs in-process.
from open_webui.models.files import Files, FileForm
from open_webui.storage.provider import Storage

OUTPUT_PREFIX = "/output/"
MAX_FILE_BYTES = 5 * 1024 * 1024  # resource bound: skip absurdly large files
_CONTENT_TYPES = {
    ".md": "text/markdown", ".txt": "text/plain", ".json": "application/json",
    ".csv": "text/csv", ".html": "text/html", ".pdf": "application/pdf",
}


def _safe_name(agent_path):
    """Safe download filename from a model-chosen path (prevents traversal)."""
    base = os.path.basename(str(agent_path).strip().rstrip("/"))
    if not base or base in (".", "..") or base.startswith("."):
        return None
    if "/" in base or "\\" in base:
        return None
    return base


def _progress_desc(update):
    if not isinstance(update, dict):
        return None
    for node, upd in update.items():
        msgs = upd.get("messages") if isinstance(upd, dict) else None
        last = msgs[-1] if isinstance(msgs, list) and msgs else None
        if isinstance(last, dict):
            tool_calls = last.get("tool_calls") or []
            names = ", ".join(tc.get("name", "tool") for tc in tool_calls if isinstance(tc, dict))
            if names:
                return f"🔧 {names}"
            if "tool" in str(last.get("type", "")).lower():
                return f"✓ {last.get('name', 'tool')}"
        return f"● {node}"
    return None


class Pipe:
    class Valves(BaseModel):
        # Distinct from the base pipes' shared AGENT_SERVER_URL (which points at the no-auth base server).
        AGENT_SERVER_URL: str = Field(default=os.environ.get("OIDC_AGENT_SERVER_URL", "http://agent-server-oidc:8000"))
        AGENT_GRAPH_NAME: str = Field(default=os.environ.get("OIDC_AGENT_GRAPH_NAME", "oidc_store_report"))
        LANGSMITH_API_KEY: str = Field(default=os.environ.get("LANGSMITH_API_KEY", ""))
        LANGSMITH_PROJECT: str = Field(default=os.environ.get("LANGSMITH_PROJECT", "openwebui-langsmith-demo"))

    def __init__(self):
        self.valves = self.Valves()

    def pipes(self):
        return [{"id": "oidc-store-report", "name": "OIDC Store Report Agent (LangGraph)"}]

    async def _store_files(self, client, ns):
        """Return {path: content} for /output/ files in this conversation's Store namespace."""
        try:
            res = await client.store.search_items(ns, limit=500)
        except TypeError:
            res = await client.store.search_items(namespace_prefix=ns, limit=500)
        items = res.get("items", res) if isinstance(res, dict) else res
        out = {}
        for it in (items or []):
            key = it.get("key") if isinstance(it, dict) else None
            val = it.get("value") if isinstance(it, dict) else None
            if isinstance(key, str) and key.startswith(OUTPUT_PREFIX) and isinstance(val, dict):
                content = val.get("content")
                if isinstance(content, str):
                    out[key] = content
        return out

    def _owui_file_id(self, user_id, chat_id, path):
        # Stable OWUI file id per (OWUI user, conversation, path) → the download updates in place across turns.
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"owui-storefile:{user_id}:{chat_id}:{path}"))

    async def _owui_upsert(self, user_id, chat_id, file_id, name, data, ctype):
        # Upsert under a stable id: clear any prior copy, then write the new bytes + record.
        try:
            d = Files.delete_file_by_id(file_id)
            if hasattr(d, "__await__"):
                await d
        except Exception:
            pass
        up = Storage.upload_file(io.BytesIO(data), f"{file_id}_{name}", tags={"OpenWebUI-User-Id": user_id})
        stored_path = up[1] if isinstance(up, (list, tuple)) else up
        rec = Files.insert_new_file(
            user_id=user_id,                       # OWUI file ownership from the authenticated OWUI user only
            form_data=FileForm(id=file_id, filename=name, path=stored_path,
                               meta={"name": name, "content_type": ctype, "size": len(data), "chat_id": chat_id}),
        )
        if hasattr(rec, "__await__"):
            await rec

    async def pipe(self, body: dict, __event_emitter__=None, __metadata__: dict = None,
                   __user__: dict = None, __oauth_token__: dict = None):
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = self.valves.LANGSMITH_API_KEY
        os.environ["LANGSMITH_PROJECT"] = self.valves.LANGSMITH_PROJECT

        meta = __metadata__ or {}
        chat_id = meta.get("chat_id")
        user_id = (__user__ or {}).get("id")            # OWUI user id — used ONLY for OWUI file ownership
        messages = body.get("messages", [])

        async def status(description, done=False):
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": description, "done": done}})

        # C1: forward the signed-in user's VERIFIED OAuth token; the Agent Server validates it.
        access_token = (__oauth_token__ or {}).get("access_token")
        if not access_token:
            await status("Sign in with Keycloak to use this agent.", done=True)
            yield "This agent requires signing in via Keycloak — no OAuth token is present on this session."
            return

        # Decode WITHOUT verifying, only to locate the Store namespace = [sub, chat, fs] — the same
        # namespace the Agent Server derives from the VERIFIED token. A forged sub is harmless: the
        # run only succeeds if the server verifies the same token (a bad token → no run → no files).
        try:
            sub = jwt.decode(access_token, options={"verify_signature": False}).get("sub")
        except Exception:
            sub = None
        ns = [str(sub), str(chat_id), "fs"] if (sub and chat_id) else None

        await status("Starting the agent…")

        pre = {}
        last_desc = None
        _pipe = self.pipes()[0]  # this pipe's own model descriptor (id + display name)
        with ls.trace(
            # Root run named after the agent (legible trace list); same names as filter metadata.
            name=f"openwebui-turn · {_pipe['name']}",
            inputs={"messages": messages},
            metadata={"chat_id": chat_id, "thread_id": chat_id, "source": "open-webui",
                      "user": (__user__ or {}).get("email"),
                      "pipe": _pipe["name"], "pipe_id": _pipe["id"], "model": body.get("model")},
        ) as rt:
            # AGENT_SERVER_URL is operator-configured (never chat-derived). Forward the Bearer token
            # alongside the tracing headers so the run is authenticated + traced.
            client = get_client(
                url=self.valves.AGENT_SERVER_URL,
                headers={**rt.to_headers(), "Authorization": f"Bearer {access_token}"},
            )
            if ns:
                pre = await self._store_files(client, ns)          # snapshot before the run
            # Stateless run: OWUI owns history, so send the FULL conversation. Identity rides in the
            # verified token (NOT owui_user_id); only the non-identity conversation key is passed.
            async for event in client.runs.stream(
                None,
                self.valves.AGENT_GRAPH_NAME,
                input={"messages": messages},
                config={"configurable": {"owui_chat_id": chat_id, "thread_id": chat_id}},
                stream_mode=["messages-tuple", "updates", "values"],
            ):
                ev = event.event
                if ev == "updates":
                    desc = _progress_desc(event.data)
                    if desc and desc != last_desc:
                        last_desc = desc
                        await status(desc)
                elif ev and ev.startswith("messages"):
                    data = event.data
                    if isinstance(data, list) and data:
                        chunk = data[0]
                        if isinstance(chunk, dict) and "tool" not in str(chunk.get("type", "")).lower():
                            content = chunk.get("content")
                            if isinstance(content, str) and content:
                                yield content
            post = await self._store_files(client, ns) if ns else {}

        # Mirror files CREATED/CHANGED this turn into OWUI; remove copies for files the agent deleted.
        attachments = []
        if ns:
            for path, content in post.items():
                if content == pre.get(path):                       # unchanged this turn → skip
                    continue
                name = _safe_name(path)
                if not name or not user_id:
                    continue
                data = content.encode("utf-8")
                if len(data) > MAX_FILE_BYTES:
                    await status(f"Skipped {name} (>5MB)")
                    continue
                ctype = _CONTENT_TYPES.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
                file_id = self._owui_file_id(user_id, chat_id, path)
                try:
                    await self._owui_upsert(user_id, chat_id, file_id, name, data, ctype)
                    attachments.append({"type": "file", "id": file_id, "url": file_id, "name": name,
                                        "size": len(data), "content_type": ctype})
                except Exception:
                    await status(f"Could not attach {name}")
            for path in pre:                                       # deletions → drop the OWUI copy
                if path not in post:
                    try:
                        d = Files.delete_file_by_id(self._owui_file_id(user_id, chat_id, path))
                        if hasattr(d, "__await__"):
                            await d
                    except Exception:
                        pass

        if attachments and __event_emitter__:
            await __event_emitter__({"type": "files", "data": {"files": attachments}})
            await status(f"Updated {len(attachments)} file(s)", done=True)
        else:
            await status("Done", done=True)
