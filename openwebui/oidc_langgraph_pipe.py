"""
title: OIDC Identity Agent (plain LangGraph)
id: langgraph_oidc_identity
description: A plain hand-authored LangGraph agent (NOT a deep agent) on the SAME Keycloak-protected Agent Server. Open WebUI forwards the signed-in user's verified OAuth access token; the server validates it (RS256/JWKS) and injects the verified identity, which the agent's shared `whoami` tool reports. Shows that OIDC identity is a server concern shared across agent types. One unified LangSmith trace per turn.
requirements: langsmith, langgraph-sdk
"""

import os

import langsmith as ls
from langgraph_sdk import get_client
from pydantic import BaseModel, Field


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
        # Same auth-protected OIDC server as the deep-agent variant (shared OIDC_AGENT_SERVER_URL).
        AGENT_SERVER_URL: str = Field(default=os.environ.get("OIDC_AGENT_SERVER_URL", "http://agent-server-oidc:8000"))
        # DISTINCT env from the store pipe's OIDC_AGENT_GRAPH_NAME so the two can't collide.
        AGENT_GRAPH_NAME: str = Field(default=os.environ.get("OIDC_LANGGRAPH_GRAPH_NAME", "oidc_langgraph_whoami"))
        LANGSMITH_API_KEY: str = Field(default=os.environ.get("LANGSMITH_API_KEY", ""))
        LANGSMITH_PROJECT: str = Field(default=os.environ.get("LANGSMITH_PROJECT", "openwebui-langsmith-demo"))

    def __init__(self):
        self.valves = self.Valves()

    def pipes(self):
        return [{"id": "oidc-identity", "name": "OIDC Identity Agent (plain LangGraph)"}]

    async def pipe(self, body: dict, __event_emitter__=None, __metadata__: dict = None,
                   __user__: dict = None, __oauth_token__: dict = None):
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = self.valves.LANGSMITH_API_KEY
        os.environ["LANGSMITH_PROJECT"] = self.valves.LANGSMITH_PROJECT

        meta = __metadata__ or {}
        chat_id = meta.get("chat_id")
        messages = body.get("messages", [])

        async def status(description, done=False):
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": description, "done": done}})

        # C1: forward the signed-in user's VERIFIED OAuth token; the Agent Server validates it.
        # This agent writes no files, so — unlike the Store pipe — this pipe never decodes the
        # token (no Store namespace to locate here) and carries no jwt dependency.
        access_token = (__oauth_token__ or {}).get("access_token")
        if not access_token:
            await status("Sign in with Keycloak to use this agent.", done=True)
            yield "This agent requires signing in via Keycloak — no OAuth token is present on this session."
            return

        await status("Starting the agent…")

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
            # Operator-configured server URL (never chat-derived). Forward the Bearer token
            # alongside the tracing headers so the run is authenticated + traced. The token is
            # never logged and never placed in the message stream.
            client = get_client(
                url=self.valves.AGENT_SERVER_URL,
                headers={**rt.to_headers(), "Authorization": f"Bearer {access_token}"},
            )
            # Stateless run (thread_id None): Open WebUI owns history, so send the FULL
            # conversation each turn. Identity rides in the verified token, not the payload.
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

        await status("Done", done=True)
