"""
title: Weather Agent (LangGraph)
id: langgraph_weather_agent
description: Routes the chat to a standalone LangGraph Agent Server, opening a LangSmith parent run so the agent's full trace nests under each Open WebUI turn.
requirements: langsmith, langgraph-sdk
"""

import os

import langsmith as ls
from langgraph_sdk import get_client
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        AGENT_SERVER_URL: str = Field(
            default=os.environ.get("AGENT_SERVER_URL", "http://agent-server:8000")
        )
        AGENT_GRAPH_NAME: str = Field(
            default=os.environ.get("AGENT_GRAPH_NAME", "agent")
        )
        LANGSMITH_API_KEY: str = Field(default=os.environ.get("LANGSMITH_API_KEY", ""))
        LANGSMITH_PROJECT: str = Field(
            default=os.environ.get("LANGSMITH_PROJECT", "openwebui-langsmith-demo")
        )

    def __init__(self):
        self.valves = self.Valves()

    def pipes(self):
        return [{"id": "weather-agent", "name": "Weather Agent (LangGraph)"}]

    async def pipe(self, body: dict, __metadata__: dict = None, __user__: dict = None):
        # Ensure the LangSmith SDK traces from inside Open WebUI's process.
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
                "pipe": _pipe["name"],        # filterable: agent display name
                "pipe_id": _pipe["id"],       # filterable: short pipe id
                "model": body.get("model"),   # OWUI's selected manifold model id
            },
        ) as rt:
            # AGENT_SERVER_URL is operator-configured (env/Valves), never derived from chat
            # input, and must point at the trusted internal Agent Server — to_headers()
            # carries `langsmith-trace` context that should only reach that trusted endpoint.
            client = get_client(
                url=self.valves.AGENT_SERVER_URL,
                headers=rt.to_headers(),  # carries `langsmith-trace` → agent nests under this run
            )
            async for event in client.runs.stream(
                None,
                self.valves.AGENT_GRAPH_NAME,
                input={"messages": messages},
                config={"configurable": {"thread_id": chat_id}},
                stream_mode="messages-tuple",
            ):
                # messages-tuple → event.data = [message_chunk, metadata]
                if event.event and event.event.startswith("messages"):
                    data = event.data
                    chunk = data[0] if isinstance(data, list) and data else None
                    if isinstance(chunk, dict):
                        content = chunk.get("content")
                        if isinstance(content, str) and content:
                            yield content
