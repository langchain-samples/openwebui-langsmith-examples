"""
title: Docs Q&A Agent (LangGraph)
id: langgraph_docs_qa
description: LangChain-ecosystem documentation Q&A agent (plain LangGraph). Each turn is one unified LangSmith trace and is auto-scored by the project's online evaluators.
requirements: langsmith, langgraph-sdk
"""

import os

import langsmith as ls
from langgraph_sdk import get_client
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        # Reuses the same base Agent Server as the other pipes (operator-configured, never
        # from chat input). Only the graph name differs — a DISTINCT env so it doesn't pick
        # up the base pipe's AGENT_GRAPH_NAME ("agent").
        AGENT_SERVER_URL: str = Field(
            default=os.environ.get("AGENT_SERVER_URL", "http://agent-server:8000")
        )
        AGENT_GRAPH_NAME: str = Field(
            default=os.environ.get("DOCS_AGENT_GRAPH_NAME", "docs_qa")
        )
        LANGSMITH_API_KEY: str = Field(default=os.environ.get("LANGSMITH_API_KEY", ""))
        LANGSMITH_PROJECT: str = Field(
            default=os.environ.get("LANGSMITH_PROJECT", "openwebui-langsmith-demo")
        )

    def __init__(self):
        self.valves = self.Valves()

    def pipes(self):
        return [{"id": "docs-qa", "name": "Docs Q&A Agent (LangGraph)"}]

    async def pipe(self, body: dict, __metadata__: dict = None, __user__: dict = None):
        # Trace from inside Open WebUI's process so the turn roots a LangSmith run.
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = self.valves.LANGSMITH_API_KEY
        os.environ["LANGSMITH_PROJECT"] = self.valves.LANGSMITH_PROJECT

        meta = __metadata__ or {}
        chat_id = meta.get("chat_id")
        messages = body.get("messages", [])
        _pipe = self.pipes()[0]  # this pipe's own model descriptor (id + display name)

        with ls.trace(
            # Name the root run after the agent so the trace list / Threads view is legible
            # without drilling in; metadata below carries the same names as filter attributes.
            name=f"openwebui-turn · {_pipe['name']}",
            inputs={"messages": messages},
            metadata={
                "chat_id": chat_id,
                "thread_id": chat_id,
                "source": "open-webui",
                "user": (__user__ or {}).get("email"),
                "agent": "docs_qa",
                "pipe": _pipe["name"],        # filterable: agent display name
                "pipe_id": _pipe["id"],       # filterable: short pipe id
                "model": body.get("model"),   # OWUI's selected manifold model id
            },
        ) as rt:
            # AGENT_SERVER_URL is operator config (env/Valves), never chat input; to_headers()
            # carries `langsmith-trace` context that must only reach the trusted Agent Server.
            client = get_client(
                url=self.valves.AGENT_SERVER_URL,
                headers=rt.to_headers(),
            )
            # Accumulate the streamed answer so the ROOT `openwebui-turn` run carries the
            # final text as a clean `output` string. LangSmith online evaluators fire on the
            # root run, so this is what they score — for OWUI chats AND for SDK-seeded turns
            # (seeding/seed.py opens the same root run shape).
            answer_parts = []
            async for event in client.runs.stream(
                None,
                self.valves.AGENT_GRAPH_NAME,
                input={"messages": messages},
                config={"configurable": {"thread_id": chat_id}},
                stream_mode="messages-tuple",
            ):
                if event.event and event.event.startswith("messages"):
                    data = event.data
                    chunk = data[0] if isinstance(data, list) and data else None
                    if isinstance(chunk, dict):
                        content = chunk.get("content")
                        if isinstance(content, str) and content:
                            answer_parts.append(content)
                            yield content
            rt.end(outputs={"output": "".join(answer_parts)})
