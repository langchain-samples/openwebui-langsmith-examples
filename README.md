# Open WebUI → LangGraph Agent Server — LangSmith Tracing Demo

Chat in Open WebUI, have each turn handled by a LangGraph tool-calling agent running on a
standalone Agent Server, and get **one rich, unified LangSmith trace** for the whole interaction —
rooted at the Open WebUI turn, with the agent graph nested beneath it (LLM → tool → LLM, token
counts), grouped into LangSmith **Threads** by conversation.

This is **native distributed tracing**: the Open WebUI *pipe* opens a LangSmith parent run and
propagates the `langsmith-trace` header to the Agent Server, so the agent's spans nest under the
caller's run automatically. It's the path that gives real agent observability — prompts,
completions, tool calls, and tokens — as opposed to infrastructure-only spans.

> *This demo uses **native** distributed tracing (full LLM / tool / token spans). Open WebUI's
> built-in OpenTelemetry export can add infrastructure-only spans alongside it — not the focus here.*

**Run it now →** see the **[Quickstart](#quickstart)** below — **(A)** the base tracing demo, or
**(B)** the **OIDC auth flow** (Keycloak SSO forwarding each signed-in user's verified identity to
the agent). Both are copy-paste.

---

## Quickstart

Two paths. Do the **base demo** first (unified tracing); the **custom auth** overlay builds on it.
The sections after this one explain each piece in depth — this is the copy-paste happy path.

**Prerequisites (both paths):** Docker + Docker Compose, the LangGraph CLI
(`uv tool install langgraph-cli`), and a filled `.env`:

```bash
cp .env.example .env
# then set LANGSMITH_API_KEY, OPENAI_API_KEY, OPENAI_BASE_URL
# (+ LANGGRAPH_CLOUD_LICENSE_KEY unless your LangSmith org is entitled — see Prerequisites)
```

### A. Base demo — unified LangSmith tracing

```bash
# 1. Build the agent image
cd agent && langgraph build -t openwebui-langsmith-agent . && cd ..
#    if that errors (newer Docker/CLI): 
#    cd agent && langgraph dockerfile Dockerfile.generated -c langgraph.json \
#      && docker build -t openwebui-langsmith-agent -f Dockerfile.generated . && cd ..

# 2. Bring the stack up (backends → server → UI → one-shot seed)
docker compose up -d langgraph-redis langgraph-postgres agent-server
docker compose up -d open-webui
docker compose up seed          # registers the 4 pipe models; ends with "SEED OK"
```

Open **http://localhost:8088**, sign in with the admin from your `.env`
(`WEBUI_ADMIN_EMAIL` / `WEBUI_ADMIN_PASSWORD`), pick **"Weather Agent (LangGraph)"**, and ask
*"what's the weather in Paris?"*. Each turn is **one unified trace** in the LangSmith project
`openwebui-langsmith-demo`. (First model load pip-installs `langsmith`/`langgraph-sdk` in the
container — a few seconds.)

### B. Custom auth (OIDC) — Keycloak SSO → verified identity to the agent

The **OIDC overlay** SSO's Open WebUI to a bundled Keycloak and forwards each signed-in user's
**verified OAuth access token** to a dedicated, auth-protected Agent Server, which validates it
(RS256/JWKS) and injects the identity. **Identity is enforced by the server, not the pipe — and the
access token never reaches the model** (tools read only the server-verified identity).

**Step 1's `/etc/hosts` line is required, not optional:** your browser gets redirected to Keycloak at
`http://keycloak:8080` and must resolve that name to your machine; the containers reach Keycloak by
the *same* name over Docker's network, so the token issuer (`iss`) stays consistent across both
channels. (Undo later with `sudo sed -i '' '/127.0.0.1 keycloak/d' /etc/hosts` on macOS.)

```bash
# 1. Add the hosts entry so the browser can follow Keycloak's SSO redirect (run once, needs sudo):
echo "127.0.0.1 keycloak" | sudo tee -a /etc/hosts

# 2. Bring up base + overlay together (builds the auth-protected server, adds Keycloak + SSO env,
#    seeds the 2 OIDC pipes):
docker compose -f docker-compose.yaml -f docker-compose.oidc.yaml --env-file .env up -d --build

# 3. Wait for the OIDC seed to finish:
docker compose -f docker-compose.yaml -f docker-compose.oidc.yaml logs -f seed-oidc   # "SEED OK"
```

**Log in through auth, not the admin form:** open **http://localhost:8088** → **"Sign in with
Keycloak"** → **`alice`** / **`password`** (or **`bob`** / **`password`**). Then pick an OIDC model:

- **OIDC Identity Agent (plain LangGraph)** → ask **"who am I?"** → replies with the *verified*
  identity (`Alice Example <alice@example.com>`, `sub=…`), visible as a `whoami` tool call in the
  LangSmith trace.
- **OIDC Store Report Agent (LangGraph)** → ask it to write a report → the file is isolated to
  alice's verified `sub`. Sign in as `bob` in a separate/incognito window to see a different,
  isolated namespace.

> **Dev-only:** Keycloak runs `start-dev` over HTTP with an ephemeral realm and placeholder
> credentials (`admin`/`admin`, client secret `openwebui-secret`). Not for production. Full design,
> the token-validation flow, and extension seams (on-behalf-of tokens, group/role authz) are in the
> **OIDC (Keycloak / C1) variant** section below.

### Teardown

```bash
docker compose down -v                                                    # base demo
docker compose -f docker-compose.yaml -f docker-compose.oidc.yaml down -v # if you ran the overlay
```

---

## Architecture

```
                  ┌─────────────────────────────────────────┐
                  │             LangSmith Cloud              │
                  │   api.smith.langchain.com                │
                  │   ONE unified trace  +  Threads          │
                  └────────────────▲─────────────────────────┘
                                   │  native tracing
              langsmith-trace      │  (pipe roots the run, agent nests)
                  header           │
   ┌────────────┐   via            ┌──┴───────────┐
   │ open-webui │  langgraph_sdk   │ agent-server │  (standalone, licensed)
   │  + pipe    ├─────────────────►│  tool agent  │
   └─────┬──────┘                  └──┬────────┬──┘
         ▲                            │        │
         │ seed (one-shot          ┌──▼──┐  ┌──▼───┐
   ┌─────┴───┐  registers pipe)    │ pg  │  │redis │
   │  seed   │                     └─────┘  └──────┘
   └─────────┘
```

Five services: `open-webui`, `agent-server`, `langgraph-postgres`, `langgraph-redis`, and `seed`
(one-shot provisioner). Open WebUI runs on port `8088`; the Agent Server on `8123`.

---

## The models you get

The `seed` step registers each agent as a **selectable model** in the Open WebUI model picker. The
**base** stack (`docker-compose.yaml`) provisions four; the **OIDC overlay** (opt-in, below) adds
two more on a separate auth-protected server. Every model maps to one graph in `agent/` and one
pipe in `openwebui/` — they are additive, so you can ignore the ones you don't need.

| Model (in the picker) | What it demonstrates | Graph / pipe |
|---|---|---|
| **Weather Agent (LangGraph)** | The flagship unified-tracing story — a tool-calling agent (`get_weather`) whose full graph nests under the Open WebUI turn. **Start here.** | `agent/graph.py` · `openwebui/langgraph_pipe.py` |
| **Deep Report Agent (LangGraph)** | A deep agent that writes a report file and returns it as a **downloadable attachment** in the chat. | `agent/deep_agent.py` · `openwebui/deepagent_pipe.py` |
| **Store Report Agent (LangGraph)** | A deep agent with a **durable per-conversation Store filesystem** — messages stay stateless while files persist and are mirrored back into Open WebUI. | `agent/store_agent.py` · `openwebui/storeagent_pipe.py` |
| **Docs Q&A Agent (LangGraph)** | A plain `StateGraph` answering LangChain-ecosystem questions via two doc-lookup tools; its turns are **auto-scored by the LangSmith online evaluators** (see the evals layer below). | `agent/docs_agent.py` · `openwebui/docs_pipe.py` |
| *OIDC* **OIDC Identity Agent (plain LangGraph)** | Minimal `StateGraph` whose only tool is `whoami` — proves the verified-identity plumbing needs no deepagents machinery. | `agent/oidc_langgraph_agent.py` · `openwebui/oidc_langgraph_pipe.py` |
| *OIDC* **OIDC Store Report Agent (LangGraph)** | Like Store Report, but isolates each user's Store files by the **verified IdP `sub`**. | `agent/oidc_store_agent.py` · `openwebui/oidc_storeagent_pipe.py` |

The rest of this README walks the **Weather Agent** end-to-end (it is the clearest tracing demo);
the **Docs Q&A Agent** anchors the *LangSmith evals* section, and the two *OIDC* models the *OIDC
variant* section.

---

## Prerequisites

- **Docker + Docker Compose** (Docker Desktop or equivalent)
- **A LangSmith API key** (`LANGSMITH_API_KEY`) — sign up at
  [smith.langchain.com](https://smith.langchain.com). This is what the demo traces to.
- **A license for the standalone Agent Server** — set `LANGGRAPH_CLOUD_LICENSE_KEY`, *or* leave it
  blank if your LangSmith org is entitled to run the standalone server. If the server won't start,
  this is the setting to check with your LangChain contact.
- **OpenAI gateway credentials** — `OPENAI_API_KEY` and `OPENAI_BASE_URL` pointing at the gateway
  that serves `gpt-5-mini` (the model is configured as `openai:gpt-5-mini`)
- **LangGraph CLI** — installed on the host to build the agent image:
  ```bash
  uv tool install langgraph-cli
  ```

---

## Setup

### 1. Configure environment

```bash
cp .env.example .env
```

Open `.env` and fill in every placeholder:

| Variable | What to set |
|---|---|
| `LANGSMITH_API_KEY` | Your LangSmith Cloud key (`lsv2_pt_...`) |
| `LANGGRAPH_CLOUD_LICENSE_KEY` | Your standalone Agent Server license key |
| `OPENAI_API_KEY` | Gateway API key |
| `OPENAI_BASE_URL` | Gateway base URL (e.g. `https://your-gateway.example.com/v1`) |
| `WEBUI_ADMIN_EMAIL` | Admin email the seed step creates |
| `WEBUI_ADMIN_PASSWORD` | Admin password (change from the default) |

Everything else has working defaults and can be left as-is for a first run.

### 2. Build the Agent Server image

```bash
cd agent
langgraph build -t openwebui-langsmith-agent .
cd ..
```

This runs `langgraph build` against `agent/langgraph.json`, producing a local Docker image named
`openwebui-langsmith-agent`. The image is referenced by `docker-compose.yaml`; it is never pushed
to a registry.

> **If `langgraph build` errors** (e.g. `docker buildx build ... requires 1 argument`, seen with
> newer Docker + `langgraph-cli` combinations), generate the Dockerfile and build it yourself — the
> result is the same image:
> ```bash
> cd agent
> langgraph dockerfile Dockerfile.generated -c langgraph.json
> docker build -t openwebui-langsmith-agent -f Dockerfile.generated .
> cd ..
> ```

---

## Run

Bring up the stack in three steps so each layer is healthy before the next starts.

**Step 1 — Agent Server and its backends:**

```bash
docker compose up -d langgraph-redis langgraph-postgres agent-server
```

Wait until the agent server is ready (watch logs or poll health):

```bash
docker compose logs -f agent-server   # look for "server ready" — Ctrl-C when up
curl -s localhost:8123/ok             # expected: {"ok":true}
```

**Step 2 — Open WebUI:**

```bash
docker compose up -d open-webui
```

Wait for it to be reachable:

```bash
curl -s -o /dev/null -w "%{http_code}\n" localhost:8088/health   # expected: 200
```

**Step 3 — Seed the pipe function (one-shot):**

```bash
docker compose up seed
docker compose logs seed   # expected: ends with "SEED OK"
```

The seed container authenticates as the admin user, registers the `langgraph_pipe.py` pipe
function via the Open WebUI admin API, and toggles it active. It exits 0 on success and is safe
to re-run (a "function already exists" response is treated as success).

---

## Use it — and see the unified trace

1. Open [http://localhost:8088](http://localhost:8088) and sign in with the admin credentials from
   your `.env`.
2. In the model picker at the top of the chat, select **Weather Agent (LangGraph)**.
   (On first load, Open WebUI pip-installs `langsmith` and `langgraph-sdk` inside the container —
   this takes a few seconds; the UI shows a spinner.)
3. Send a message: `what's the weather in Paris?`
4. The reply streams back ("It's always sunny in Paris, 22°C." paraphrased by the model).

**In LangSmith** ([smith.langchain.com](https://smith.langchain.com)), open project
`openwebui-langsmith-demo`:

- You will see **one unified trace** rooted at **`openwebui-turn`**, with the agent graph nested
  beneath it: an LLM call, the `get_weather` tool call, and a final LLM response with token counts.
- Under **Threads**, the conversation is grouped by the Open WebUI `chat_id` — each new conversation
  is a separate thread.

### How the trace is stitched

1. The **pipe** (in-process in Open WebUI) opens a LangSmith parent run named `openwebui-turn`,
   stamped with `chat_id`/`user` metadata, and takes `get_current_run_tree().to_headers()`.
2. It calls the Agent Server via `langgraph_sdk` with those headers, so the request carries the
   `langsmith-trace` (and `baggage`) context.
3. The Agent Server's graph is exported as a context-manager **factory** that reads
   `config["configurable"]["langsmith-trace"]` and applies it with `ls.tracing_context(parent=...)`,
   so every node/LLM/tool span nests under the caller's run.
4. Result: one trace in LangSmith, front-end turn + full agent graph, plus Threads grouping.

---

## Connector note — why a pipe function

Open WebUI offers three integration mechanisms. This demo uses a **Pipe function** rather than an
OpenAI-compatible shim or a Pipelines sidecar:

- A shim needs an extra container to translate OpenAI SSE ↔ LangGraph streaming, and conversation
  context has to be reconstructed from headers. It adds complexity without adding capability here.
- Pipelines is an older external sidecar (filter-based) that is not applicable to this use case.
- The **Pipe function** runs in-process inside Open WebUI. It receives `__chat_id__`, `__user__`,
  and `__metadata__` directly (no reconstruction needed), calls the Agent Server via `langgraph_sdk`,
  and roots the LangSmith parent run. It is the idiomatic way to wire a custom/agentic backend.

For a full walkthrough of the Pipe approach — the code, the two provisioning paths (Admin UI vs.
admin API), and the LangGraph-side trace-context factory — see **`INTEGRATION.md`** in this folder.

---

## Security

**Secrets:** All secrets (`LANGSMITH_API_KEY`, `LANGGRAPH_CLOUD_LICENSE_KEY`, `OPENAI_API_KEY`,
`WEBUI_ADMIN_PASSWORD`) live only in the gitignored `.env` file and are passed into containers via
`${VAR}` interpolation. They are never hardcoded in `docker-compose.yaml`, never baked into images,
and never appear in source files. Do not commit `.env`.

**Trust boundary:** The Agent Server trusts inbound `langsmith-trace` and `baggage` headers — it
uses them to nest its runs under the caller's LangSmith trace. This means:

- The `agent-server` container must stay on the internal Compose network and must **not** be
  exposed to untrusted callers. The published port (`8123`) is for local demo use only; remove or
  firewall it before deploying in any shared environment.
- If you put a public edge (reverse proxy, load balancer) in front of this stack, strip
  `langsmith-trace` and `baggage` headers at that edge so external callers cannot inject trace
  context.
- `AGENT_SERVER_URL` and `OPEN_WEBUI_URL` are operator-configured environment variables. They are
  never derived from chat input — the pipe reads them from `Valves` (env-backed config), not from
  messages. Do not change the pipe to accept these from user input.

---

## Fallbacks

**If the seed step fails** (the `seed` container exits non-zero or the pipe doesn't appear as a
model), register the pipe manually:

1. Open [http://localhost:8088](http://localhost:8088) and sign in.
2. Go to **Admin Panel → Functions → + New Function**.
3. Paste the full contents of `openwebui/langgraph_pipe.py` into the editor.
4. Save and toggle the function active. It should appear as **Weather Agent (LangGraph)** in the
   model picker.

**If tokens don't stream** (the chat reply is blank or shows an error), the `stream_mode="messages-tuple"`
event extraction may not match your Open WebUI version. Edit `openwebui/langgraph_pipe.py` and
switch to `stream_mode="values"`, then yield only the final message's text content on the last
event. Re-seed: `docker compose up seed --force-recreate`.

**If the agent graph fails to nest** (the agent appears as a separate top-level trace in LangSmith
rather than nested under `openwebui-turn`), the async context-manager graph factory may not be
loading correctly in the server. Switch `agent/langgraph.json` to point at a bare compiled graph
(`./graph.py:compiled`, where `compiled = _agent`) and rebuild:
`cd agent && langgraph build -t openwebui-langsmith-agent . && cd ..`
Then restart: `docker compose up -d --force-recreate agent-server`. Distributed nesting then relies
on the server forwarding `langsmith-trace` into `configurable` automatically.

---

## LangSmith evals — online evaluators, datasets, experiments, Prompt Hub

An **additive** layer that turns this demo into a LangSmith *evals* teaching guide. It adds a
fourth base model — **"Docs Q&A Agent (LangGraph)"**, a plain `StateGraph` that answers
LangChain-ecosystem questions using two doc-lookup tools — plus a `seeding/` toolkit that
populates a workspace to teach all four evals concepts on that one agent. The base three agents
and the OIDC variant are untouched (new files: `agent/docs_agent.py`, `openwebui/docs_pipe.py`,
`seeding/`, plus one graph line in `agent/langgraph.json` and one pipe in `seed_function.py`).

**What it teaches (one coherent arc):**

- **Prompt Hub** — the agent's system prompt is a *managed* prompt (`openwebui-docs-qa`) with two
  tagged versions: `:baseline` (weak — "answer from memory") and `:production` (grounded — "always call
  a tool, cite docs.langchain.com, stay in scope"). The deployed agent **pulls `:production` at
  runtime** (`agent/docs_agent.py`); experiments pull each version.
- **Online evaluators** — every trace (from OWUI chats *and* from SDK-seeded turns) is scored
  live on the root `openwebui-turn` run: a deterministic code check (`no_stale_docs`) + two
  LLM-judges (`scope_adherence`, `factual_accuracy`).
- **Datasets** — a versioned dataset of curated Q&A (assertions + references), tagged `baseline`.
- **Offline evals / experiments** — `evaluate()` each prompt version → a before/after delta.

**Run it** (from `seeding/`; needs only `LANGSMITH_API_KEY` + the gateway for everything except
`traces`/`project`, which drive the running Agent Server at `LANGGRAPH_URL`):

```bash
cd seeding
uv venv && source .venv/bin/activate && uv pip install -r requirements.txt
python seed.py all      # prompts → secret → project → rules → traces → dataset → experiments
```

The `traces` step **drives the deployed `docs_qa` graph via the LangGraph client SDK**, so seeded
traces and real OWUI chats land in the same project and are scored by the same online evaluators.
See `seeding/README.md` for the per-step commands and the license/no-license split.

**What you'll see:** the before/after experiment makes the prompt-version lever concrete — the
grounded `:production` prompt scores higher than `:baseline` on the grounding and scope checks
(e.g. `docs_domain_ok` 0.0→1.0, `grounded_in_tools` 0.625→1.0, `assertions_pass_rate` 0.5→0.875),
while a fact the model already knows (`factual_min_python`) stays flat. The three online evaluators
score live turns from both Open WebUI and the SDK seeder the same way.

## OIDC (Keycloak / C1) variant — real end-user identity to the agent

An **opt-in overlay** adds **two** models on a *dedicated, auth-protected* Agent Server, both
demonstrating the **C1 pattern**: Open WebUI is SSO'd to a bundled **Keycloak**, and each pipe
forwards the signed-in user's **verified OAuth access token** to the server, which validates it
(RS256/JWKS) and injects the verified identity. Together they make the key point that **OIDC
identity is a server concern, shared across agent types** — the same `auth.py` and the same
`whoami` tool serve both:

- **"OIDC Store Report Agent (LangGraph)"** — a deepagents agent that *also* isolates each user's
  durable Store files by the **verified IdP `sub`**.
- **"OIDC Identity Agent (plain LangGraph)"** — a minimal hand-authored `StateGraph` (no
  deepagents, no `create_agent`) whose only tool is the shared `whoami`. Same token, same auth,
  different agent style.

Identity and isolation are enforced by the Agent Server, not the pipe.

The base three variants are untouched — this is purely additive (`docker-compose.oidc.yaml`,
`keycloak/`, `agent/{auth.py,identity_tools.py,oidc_store_agent.py,oidc_langgraph_agent.py,langgraph.oidc.json,Dockerfile.oidc}`,
`openwebui/{oidc_storeagent_pipe.py,oidc_langgraph_pipe.py,seed_oidc.py}`, plus an additive `pyjwt` line).

**One host step (browser SSO only):** so the browser can follow Keycloak's redirect at the same
hostname the containers use, add one line to `/etc/hosts`:

```
127.0.0.1 keycloak
```

**Run (builds + starts everything in one command):**

```bash
docker compose -f docker-compose.yaml -f docker-compose.oidc.yaml --env-file .env up -d --build
```

This adds Keycloak (realm `openwebui`, users `alice`/`bob`, password `password`), a compose-built
`agent-server-oidc` (its own Postgres/Redis, port 8124), and OIDC SSO env on Open WebUI.

**Use it:** open http://localhost:8088 → **Sign in with Keycloak** → log in as `alice` /
`password`. Both OIDC agents appear in the model picker; the identity story is identical for each
because it lives in the server.

- **Identity context (simplest proof) — either agent:** ask **"who am I?"**. The agent calls the
  shared read-only `whoami` tool and replies with the *verified* identity — e.g.
  `Verified user: Alice Example <alice@corp.example> (sub=…), authenticated via OIDC` — visible as
  a tool call in the LangSmith trace. Logging in as `bob` returns bob's identity instead. The tool
  reads only the server-verified `langgraph_auth_user` config; the access token never reaches the
  model.
- **Smallest version — the plain LangGraph agent:** **"OIDC Identity Agent (plain LangGraph)"** is
  a bare `StateGraph` (model → tools → model) whose only tool is `whoami`. It proves the identity
  plumbing needs none of the deepagents machinery — same token, same `auth.py`, same tool.
- **Store isolation — the deep agent:** with **"OIDC Store Report Agent (LangGraph)"**, ask it to
  write a report. The file is attached for download; a second conversation or a different user
  (`bob`) gets a separate, isolated Store namespace.

**How it works:** OWUI injects the user's token into the pipe as `__oauth_token__`; the pipe
forwards it as `Authorization: Bearer …`; `agent/auth.py` (`langgraph_sdk.Auth`) validates it and
a single `@auth.on.threads` handler enforces per-user thread ownership (IDOR guard) for **every**
graph on the server — so both agents inherit it automatically (identity is a server concern). The
shared `whoami` tool (`agent/identity_tools.py`) and the deep agent's Store namespace both read the
server-injected, verified `sub` (never a client-supplied value); the plain LangGraph agent keeps no
files — it's just the identity + tool loop.

**DEV-ONLY caveats:**
- Keycloak runs `start-dev` over HTTP with a bootstrap admin and an **ephemeral** realm. Not for production. (If Keycloak is recreated, user `sub`s regenerate, so previously-stored files become orphaned under the old namespace.)
- The overlay sets `DEFAULT_USER_ROLE=user` and `BYPASS_MODEL_ACCESS_CONTROL=true` so OIDC-provisioned users are immediately usable and can see the pipe models. In production you'd keep approval/role-mapping and per-model access control.
- **Downstream on-behalf-of tokens** and **group/role authorization** are documented as extension seams in `agent/oidc_store_agent.py` (decision tree + "mint inside a business tool, never expose the token to the model"), not built.

## Teardown

Stop all services and remove volumes. Include the overlay file if you ran the OIDC variant:

```bash
# base demo
docker compose down -v
# or, if you brought up the OIDC overlay:
docker compose -f docker-compose.yaml -f docker-compose.oidc.yaml down -v
```

This removes the Postgres and Open WebUI data volumes (and the OIDC variant's own Postgres volume).
Re-running will start from a clean state (you will need to re-run the seed step).
