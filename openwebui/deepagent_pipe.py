"""
title: Deep Report Agent (LangGraph)
id: langgraph_deep_report
description: Runs a LangGraph deep agent that writes a report file, streams its progress as status updates, then returns the file as a downloadable attachment — with one unified LangSmith trace per turn.
requirements: langsmith, langgraph-sdk
"""

import io
import os
import uuid

import langsmith as ls
from langgraph_sdk import get_client
from pydantic import BaseModel, Field

# Open WebUI internal modules — importable because the pipe runs in-process.
from open_webui.models.files import Files, FileForm
from open_webui.storage.provider import Storage

# Only files the agent writes under this prefix are surfaced to the user.
OUTPUT_PREFIX = "/output/"
_CONTENT_TYPES = {
    ".md": "text/markdown", ".txt": "text/plain", ".json": "application/json",
    ".csv": "text/csv", ".html": "text/html", ".pdf": "application/pdf",
}


def _safe_name(agent_path):
    """Derive a safe download filename from a model-chosen path (prevents traversal)."""
    base = os.path.basename(str(agent_path).strip().rstrip("/"))
    if not base or base in (".", "..") or base.startswith("."):
        return None
    if "/" in base or "\\" in base:
        return None
    return base


def _progress_desc(update):
    """Turn a LangGraph `updates` event ({node: {...}}) into a short status line."""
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


def _file_content(v):
    """Deep Agents' StateBackend stores each file as {"content": str, ...}; return the content."""
    if isinstance(v, dict):
        v = v.get("content", "")
    return v if isinstance(v, (str, bytes, bytearray)) else ""


class Pipe:
    class Valves(BaseModel):
        AGENT_SERVER_URL: str = Field(default=os.environ.get("AGENT_SERVER_URL", "http://agent-server:8000"))
        AGENT_GRAPH_NAME: str = Field(default=os.environ.get("DEEP_AGENT_GRAPH_NAME", "deep_report"))
        LANGSMITH_API_KEY: str = Field(default=os.environ.get("LANGSMITH_API_KEY", ""))
        LANGSMITH_PROJECT: str = Field(default=os.environ.get("LANGSMITH_PROJECT", "openwebui-langsmith-demo"))

    def __init__(self):
        self.valves = self.Valves()

    def pipes(self):
        return [{"id": "deep-report", "name": "Deep Report Agent (LangGraph)"}]

    async def pipe(self, body: dict, __event_emitter__=None, __metadata__: dict = None, __user__: dict = None):
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = self.valves.LANGSMITH_API_KEY
        os.environ["LANGSMITH_PROJECT"] = self.valves.LANGSMITH_PROJECT

        meta = __metadata__ or {}
        chat_id = meta.get("chat_id")
        messages = body.get("messages", [])
        user_id = (__user__ or {}).get("id")
        # Persistent per-conversation thread, scoped to the AUTHENTICATED user (not the chat id alone)
        # so one user can never address another user's agent state (IDOR). Falls back to a stateless
        # run only if we lack a chat/user id (e.g. a raw API call).
        thread_id = (
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"openwebui:{user_id}:{chat_id}"))
            if (chat_id and user_id) else None
        )
        # On a persistent thread the checkpoint already holds prior turns → send only the new message.
        run_input = {"messages": messages[-1:] if thread_id else messages}

        async def status(description, done=False):
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": description, "done": done}})

        await status("Starting the deep agent…")

        final_state = {}
        last_desc = None
        _pipe = self.pipes()[0]  # this pipe's own model descriptor (id + display name)
        with ls.trace(
            # Root run named after the agent (legible trace list); same names as filter metadata.
            name=f"openwebui-turn · {_pipe['name']}",
            inputs={"messages": messages},
            metadata={"chat_id": chat_id, "thread_id": thread_id or chat_id, "source": "open-webui",
                      "user": (__user__ or {}).get("email"),
                      "pipe": _pipe["name"], "pipe_id": _pipe["id"], "model": body.get("model")},
        ) as rt:
            # AGENT_SERVER_URL is operator-configured (never chat-derived); only trace context
            # travels to that trusted internal endpoint.
            client = get_client(url=self.valves.AGENT_SERVER_URL, headers=rt.to_headers())
            pre_files = {}
            if thread_id:
                # Idempotent: reuse the same thread across turns so the agent's files (StateBackend →
                # Postgres checkpoint) persist and follow-ups can read/edit the existing report.
                await client.threads.create(thread_id=thread_id, if_exists="do_nothing")
                # Snapshot files BEFORE this run so we can attach only what changed this turn.
                try:
                    pre = await client.threads.get_state(thread_id)
                    pre_files = (pre.get("values", {}) or {}).get("files", {}) or {}
                except Exception:
                    pre_files = {}
            async for event in client.runs.stream(
                thread_id,
                self.valves.AGENT_GRAPH_NAME,
                input=run_input,
                config={"configurable": {"thread_id": thread_id}} if thread_id else None,
                stream_mode=["messages-tuple", "updates", "values"],
            ):
                ev = event.event
                if ev == "values" and isinstance(event.data, dict):
                    final_state = event.data                        # last "values" == final state
                elif ev == "updates":
                    desc = _progress_desc(event.data)               # live progress (tool calls / nodes)
                    if desc and desc != last_desc:
                        last_desc = desc
                        await status(desc)
                elif ev and ev.startswith("messages"):
                    data = event.data
                    if isinstance(data, list) and data:
                        chunk = data[0]
                        if isinstance(chunk, dict) and "tool" not in str(chunk.get("type", "")).lower():
                            content = chunk.get("content")          # stream assistant text only
                            if isinstance(content, str) and content:
                                yield content

        # Surface files the agent wrote under /output/ as downloadable attachments.
        files = final_state.get("files", {}) or {}
        attachments = []
        for path, content in files.items():
            if not isinstance(path, str) or not path.startswith(OUTPUT_PREFIX):
                continue
            name = _safe_name(path)
            if not name or not user_id:                             # ownership requires an authenticated user
                continue
            new_content = _file_content(content)
            # Only attach files CREATED or CHANGED this turn. The persistent thread keeps prior files,
            # so without this diff every turn would re-attach unchanged reports.
            if new_content == _file_content(pre_files.get(path)):
                continue
            if isinstance(new_content, str):
                data = new_content.encode("utf-8")
            elif isinstance(new_content, (bytes, bytearray)):
                data = bytes(new_content)
            else:
                continue
            if not data:
                continue
            file_id = str(uuid.uuid4())
            ctype = _CONTENT_TYPES.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
            # Storage name = generated id + safe basename; the raw agent path is never used.
            up = Storage.upload_file(io.BytesIO(data), f"{file_id}_{name}", tags={"OpenWebUI-User-Id": user_id})
            stored_path = up[1] if isinstance(up, (list, tuple)) else up
            # Files.insert_new_file is sync in current Open WebUI; await only if it returns an awaitable.
            rec = Files.insert_new_file(
                user_id=user_id,                                    # ownership from the authenticated user only
                form_data=FileForm(id=file_id, filename=name, path=stored_path,
                                   meta={"name": name, "content_type": ctype, "size": len(data)}),
            )
            if hasattr(rec, "__await__"):
                await rec
            # `id` is the field the UI reads to build /api/v1/files/{id}/content (FileItemModal uses item.id).
            attachments.append({"type": "file", "id": file_id, "url": file_id, "name": name,
                                "size": len(data), "content_type": ctype})

        if attachments and __event_emitter__:
            await __event_emitter__({"type": "files", "data": {"files": attachments}})
            await status(f"Report ready — {attachments[0]['name']}", done=True)
        else:
            await status("Done", done=True)
