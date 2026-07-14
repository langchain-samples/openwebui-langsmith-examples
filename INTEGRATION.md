# Integrating Open WebUI with a LangGraph deployment for unified LangSmith tracing

A guide for describing, to an existing customer, exactly what changes to wire **Open WebUI** (the
chat front-end) to a **LangGraph agent deployment** so that every chat turn produces **one unified
LangSmith trace** — the front-end turn as the root, the agent's full graph (LLM → tool → LLM, with
token counts) nested beneath, grouped into LangSmith **Threads** by conversation.

This is the **native distributed tracing** path. It gives real agent observability (prompts,
completions, tool calls, tokens) — not just HTTP/latency spans.

---

## The whole integration in two changes

For a customer who already runs Open WebUI and already has a LangGraph deployment, the integration
is small and additive:

| Side | Change | Touches |
|---|---|---|
| **Open WebUI** | Add **one Pipe function** (a single Python file) that registers as a selectable model, opens a LangSmith parent run, and calls the deployment via `langgraph_sdk`. | A new Function (DB-stored). **No fork or source change to Open WebUI.** |
| **LangGraph** | Wrap the exported graph in a **context-manager factory** that applies the inbound `langsmith-trace` context, and point `langgraph.json` at it. Set tracing env vars. | One small wrapper around the existing graph + `langgraph.json` + env. **No business-logic change.** |

Everything else (the agent's tools, prompts, model, persistence) stays exactly as it is.

---

## Architecture

```
                  ┌─────────────────────────────────────────┐
                  │             LangSmith                    │
                  │   ONE unified trace  +  Threads          │
                  └────────────────▲─────────────────────────┘
                                   │  native tracing
              langsmith-trace      │  (pipe roots the run, agent nests)
                  header           │
   ┌────────────┐   via            ┌──┴───────────────┐
   │ Open WebUI │  langgraph_sdk   │ LangGraph deploy │  (Cloud or self-hosted)
   │  + Pipe    ├─────────────────►│  your agent      │
   └─────┬──────┘                  └──────────────────┘
         ▲
         │  (one-time) register the Pipe as a Function
   ┌─────┴───┐
   │  admin  │
   └─────────┘
```

**Flow per turn:**

1. The Pipe (in-process in Open WebUI) opens a LangSmith parent run `openwebui-turn`, stamped with
   `chat_id`/`user`, and reads `get_current_run_tree().to_headers()`.
2. It calls the LangGraph deployment through `langgraph_sdk`, passing those headers — so the request
   carries the `langsmith-trace` (+ `baggage`) context.
3. The deployment's graph factory reads `config["configurable"]["langsmith-trace"]` and applies it
   with `ls.tracing_context(parent=…)`, so every node/LLM/tool span nests under the caller's run.
4. LangSmith reconstructs one trace and groups conversations into Threads by `chat_id`.

---

## Open WebUI side — the Pipe function

### What it is and where it runs

A **Pipe function** is Open WebUI's idiomatic way to add a custom backend as a selectable "model."
It is a single Python file that runs **in-process** inside Open WebUI. It is stored in Open WebUI's
database (registered via the Admin UI or the admin API) — you do **not** modify or fork Open WebUI.

It has first-class access to the chat context (`__chat_id__`, `__user__`, `__metadata__`), which is
what lets it stamp meaningful metadata on the LangSmith run.

### The code

```python
"""
title: Weather Agent (LangGraph)
id: langgraph_weather_agent
description: Routes the chat to a LangGraph deployment, opening a LangSmith parent run so the agent's full trace nests under each Open WebUI turn.
requirements: langsmith, langgraph-sdk
"""

import os

import langsmith as ls
from langgraph_sdk import get_client
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        AGENT_SERVER_URL: str = Field(default=os.environ.get("AGENT_SERVER_URL", "http://agent-server:8000"))
        AGENT_GRAPH_NAME: str = Field(default=os.environ.get("AGENT_GRAPH_NAME", "agent"))
        LANGSMITH_API_KEY: str = Field(default=os.environ.get("LANGSMITH_API_KEY", ""))
        LANGSMITH_PROJECT: str = Field(default=os.environ.get("LANGSMITH_PROJECT", "openwebui-langsmith-demo"))

    def __init__(self):
        self.valves = self.Valves()

    def pipes(self):
        # Each entry shows up as a selectable model in the Open WebUI model picker.
        return [{"id": "weather-agent", "name": "Weather Agent (LangGraph)"}]

    async def pipe(self, body: dict, __metadata__: dict = None, __user__: dict = None):
        # Make the LangSmith SDK trace from inside Open WebUI's process.
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = self.valves.LANGSMITH_API_KEY
        os.environ["LANGSMITH_PROJECT"] = self.valves.LANGSMITH_PROJECT

        meta = __metadata__ or {}
        chat_id = meta.get("chat_id")
        messages = body.get("messages", [])

        # 1) Open the parent run for this Open WebUI turn.
        with ls.trace(
            name="openwebui-turn",
            inputs={"messages": messages},
            metadata={"chat_id": chat_id, "thread_id": chat_id, "source": "open-webui",
                      "user": (__user__ or {}).get("email")},
        ) as rt:
            # 2) Propagate trace context to the trusted internal deployment.
            #    AGENT_SERVER_URL is operator-configured (never from chat input).
            client = get_client(url=self.valves.AGENT_SERVER_URL, headers=rt.to_headers())

            # 3) Stream the agent's tokens back to the UI.
            async for event in client.runs.stream(
                None,                                  # threadless run
                self.valves.AGENT_GRAPH_NAME,          # assistant / graph id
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
                            yield content
```

**Key points to explain to a customer:**

- The `requirements:` frontmatter (`langsmith`, `langgraph-sdk`) is **pip-installed automatically**
  by Open WebUI at function load (the `ENABLE_PIP_INSTALL_FRONTMATTER_REQUIREMENTS` setting, on by
  default). No image rebuild.
- `ls.trace(...)` opens the parent run; `rt.to_headers()` serializes the `langsmith-trace` context;
  `get_client(headers=...)` attaches it to every request the SDK makes. That single header is the
  entire cross-process link.
- For a **LangGraph Platform (Cloud)** deployment, point `AGENT_SERVER_URL` at the deployment URL and
  add `api_key=...` to `get_client(...)`. For a **self-hosted** server, point it at the internal URL.
- Streaming uses `stream_mode="messages-tuple"`. If token extraction doesn't match a given Open WebUI
  / SDK version, fall back to `stream_mode="values"` and yield the final message text on the last event.

### How the Pipe gets installed (provisioning)

Functions live in Open WebUI's DB, so register the file one of two ways:

- **Manual (simplest):** Admin Panel → Functions → **+ New Function** → paste the file → save → toggle active.
- **Automated (CI / Compose):** call the admin API. Authenticate, then create + activate:

  ```
  POST /api/v1/auths/signin        {email, password}            -> { token }
  POST /api/v1/functions/create    {id, name, content, meta}    (Bearer token)   # content = the .py source
  POST /api/v1/functions/id/{id}/toggle                          (Bearer token)   # activate it
  ```

  (The demo's `openwebui/seed_function.py` does exactly this with the Python stdlib — see that file
  for a copy-pasteable reference.)

### Configuration

The Pipe reads its config from env (with `Valves` as the override surface in the UI):

| Var | Purpose |
|---|---|
| `AGENT_SERVER_URL` | The LangGraph deployment URL (operator-configured; never from chat input) |
| `AGENT_GRAPH_NAME` | The graph / assistant id to invoke (matches `langgraph.json`) |
| `LANGSMITH_API_KEY` | LangSmith key the Pipe traces with |
| `LANGSMITH_PROJECT` | Destination project |

---

## LangGraph side — the trace-context factory

### The one required change

LangGraph deployments emit native LangSmith traces already (with `LANGSMITH_TRACING=true`). To make
the agent's runs **nest under the caller's run** instead of starting their own top-level trace, the
graph must **opt in** to the inbound distributed-trace context.

The standalone/Platform server forwards the inbound `langsmith-trace` header into
`config["configurable"]["langsmith-trace"]` automatically, but the graph has to apply it. You do that
by exporting the graph as an **async context-manager factory** instead of a bare compiled graph.

**Before** — a typical export (your existing agent):

```python
# my_agent.py
from langchain.agents import create_agent
graph = create_agent(model=..., tools=[...], system_prompt="...")   # langgraph.json -> ./my_agent.py:graph
```

**After** — wrap it in a factory that applies the inbound context:

```python
# my_agent.py
import contextlib
import langsmith as ls
from langchain.agents import create_agent

_agent = create_agent(model=..., tools=[...], system_prompt="...")   # unchanged

@contextlib.asynccontextmanager
async def graph(config):
    configurable = (config or {}).get("configurable", {})
    with ls.tracing_context(
        parent=configurable.get("langsmith-trace"),       # nest under the Open WebUI turn
        project_name=configurable.get("langsmith-project"),
        metadata=configurable.get("langsmith-metadata"),
        tags=configurable.get("langsmith-tags"),
    ):
        yield _agent
```

The agent itself (`_agent`) is unchanged — tools, prompt, model, persistence all stay the same. The
factory is a thin wrapper that reads four `configurable` keys and applies them.

### `langgraph.json`

Point the graph entry at the factory (same key name the Pipe's `AGENT_GRAPH_NAME` uses):

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./my_agent.py:graph"
  }
}
```

### Environment variables (the deployment)

| Var | Purpose |
|---|---|
| `LANGSMITH_TRACING=true` | Enable native tracing (auto-on when a LangSmith key is present) |
| `LANGSMITH_API_KEY` | Trace destination key (same project family as the Pipe) |
| `LANGSMITH_PROJECT` | Project name |
| *(self-hosted standalone only)* `LANGGRAPH_CLOUD_LICENSE_KEY` **or** an entitled `LANGSMITH_API_KEY` | Licensing — see note below |
| *(self-hosted standalone only)* `DATABASE_URI`, `REDIS_URI` | Postgres + Redis backends |

> **Licensing note (so customers aren't blocked):** a self-hosted standalone Agent Server accepts
> *either* a `LANGGRAPH_CLOUD_LICENSE_KEY` (enterprise license JWT) *or* an **entitled** `LANGSMITH_API_KEY`
> validated against the LangSmith control plane (`LANGSMITH_CONTROL_PLANE_API_KEY` defaults to
> `LANGSMITH_API_KEY`). Enterprise-SaaS orgs have licensing waived; an entitled non-enterprise key boots
> the server in "lite mode" (Plus features like crons gated). A PAT or service key both work — entitlement,
> not key type, decides. LangGraph Platform **Cloud** deployments need no license key at all.

### Alternative: `RemoteGraph(distributed_tracing=True)`

Instead of the raw SDK client + `to_headers()`, the Pipe can use:

```python
from langgraph.pregel.remote import RemoteGraph
remote = RemoteGraph(AGENT_GRAPH_NAME, url=AGENT_SERVER_URL, api_key=..., distributed_tracing=True)
# ... within `with ls.trace(...)`:  async for chunk in remote.astream({"messages": messages}, ...)
```

`distributed_tracing=True` auto-propagates the `langsmith-trace`/`baggage` headers from the current
run tree. Functionally equivalent to the explicit `to_headers()` approach; pick whichever your team
prefers. (`RemoteGraph` lives in the `langgraph` package, so add it to the Pipe's `requirements:`.)

---

## All the touch points — checklist

**Open WebUI side**
- [ ] Add the Pipe function file (new — no core/source change).
- [ ] Register + activate it (Admin UI paste, or admin API: signin → functions/create → toggle).
- [ ] Set `AGENT_SERVER_URL`, `AGENT_GRAPH_NAME`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` (env or Valves).
- [ ] Ensure `ENABLE_PIP_INSTALL_FRONTMATTER_REQUIREMENTS` is enabled (default), so `langsmith` + `langgraph-sdk` install on load.

**LangGraph side**
- [ ] Wrap the exported graph in the `graph(config)` context-manager factory (apply `langsmith-trace`).
- [ ] Update `langgraph.json` to point at the factory; confirm the graph id matches `AGENT_GRAPH_NAME`.
- [ ] Set `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` + `LANGSMITH_PROJECT`.
- [ ] (Self-hosted standalone) provide a license key *or* an entitled LangSmith key; set `DATABASE_URI` + `REDIS_URI`.
- [ ] Ensure the deployment is reachable from Open WebUI on the internal network.

**Nothing changes here**
- ✗ No fork or patch of Open WebUI source.
- ✗ No change to the agent's tools/prompt/model/persistence.
- ✗ No custom LangSmith SDK build; `langsmith` + `langgraph-sdk` are ordinary pip deps on the Open WebUI side only.

---

## What the customer sees in LangSmith

One trace per turn:

```
openwebui-turn                         RUN     (chat_id · user · thread_id)
└─ agent                               GRAPH
   ├─ call_model                       LLM
   ├─ get_weather                      TOOL
   └─ call_model                       LLM     (+ token counts)
```

Plus the **Threads** view: each Open WebUI conversation is one thread, keyed by `chat_id`.

---

## Security / trust boundary (mention to customers)

- The deployment **trusts inbound `langsmith-trace` / `baggage` headers** to nest runs. Keep it on an
  internal network; do **not** expose it to untrusted callers. If a public edge sits in front, strip
  those headers there.
- `AGENT_SERVER_URL` is **operator-configured** — never derived from chat input. This avoids letting a
  user steer where trace context (and requests) are sent.
- All secrets (`LANGSMITH_API_KEY`, license key, model keys) come from environment / secret stores,
  never hardcoded or baked into images.

---

## Reference implementation

A complete, runnable example of everything above lives in this repository: the Pipe
(`openwebui/langgraph_pipe.py`), the agent + factory (`agent/graph.py`, `agent/langgraph.json`), the
seed provisioner (`openwebui/seed_function.py`), and the Compose stack (`docker-compose.yaml`). See
`README.md` to run it end-to-end.
