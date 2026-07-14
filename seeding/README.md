# Seeding toolkit — LangSmith evals for the Docs Q&A agent

Populates a LangSmith workspace to teach the four evals concepts on the **Docs Q&A Agent
(LangGraph)** added to this demo's Agent Server:

1. **Online evaluators** — score every trace as it arrives (from Open WebUI chats *and* from
   the SDK-driven `traces` step): a deterministic code check (`no_stale_docs`) plus two
   LLM-judges (`scope_adherence`, `factual_accuracy`).
2. **Prompt Hub** — the agent's system prompt is a managed prompt (`openwebui-docs-qa`) with
   two tagged versions, `:baseline` (weak) and `:production` (grounded). The deployed agent pulls
   `:production`; experiments pull each version.
3. **Datasets** — a versioned dataset of curated LangChain Q&A (assertions + references),
   tagged `baseline`.
4. **Offline evals / experiments** — `evaluate()` each prompt version over the dataset → a
   before/after score delta (deterministic reference checks + an `assertions_pass_rate` judge).

## The teaching arc

`:baseline` tells the agent to answer from memory → it skips its doc tools → ungrounded,
sometimes-wrong facts, engages off-topic. `:production` tells it to always ground in a tool, cite
`docs.langchain.com`, and stay in scope. Same agent, same dataset — the **prompt version** is
the lever, and the delta is visible both live (online evaluators) and in Experiments.

## Setup

```bash
cd seeding          # from the demo/repo root
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

Config is read from the demo's `../.env` (`LANGSMITH_API_KEY`, `OPENAI_API_KEY`,
`OPENAI_BASE_URL`, `MODEL`, `LANGSMITH_PROJECT`). Extra knobs are documented in
`.env.example` (copy to `seeding/.env` to override, or add them to `../.env`).

**For the ONLINE LLM-judges only:** the judge runs *server-side* in LangSmith, so it can't use
your local key. `python seed.py secret` stores your gateway key (`OPENAI_API_KEY` from `../.env`)
as a **workspace secret** named `OPENWEBUI_DEMO_JUDGE_KEY` (override with
`LANGSMITH_JUDGE_API_KEY_SECRET`) via the LangSmith API — no manual UI step. The `rules` payload
references the secret **by name**; your key is never embedded in the rule. The name must **not**
be a reserved provider name (`OPENAI_API_KEY`/`ANTHROPIC_API_KEY`) — the workspace LLM proxy
hijacks those. (You can also set it in the UI: Settings → Secrets.)

## Run

```bash
python seed.py prompts        # push :baseline and :production to Prompt Hub
python seed.py secret         # store the gateway key as the workspace secret the judge uses
python seed.py project        # create the LangSmith project
python seed.py rules          # register the online evaluators (add --dry-run to preview payloads)
python seed.py traces         # drive the deployed agent via the LangGraph SDK
python seed.py dataset        # build + tag the dataset
python seed.py experiments    # offline evals: :baseline vs :production  (--models a,b for a 2nd axis)
python seed.py all            # everything, in order (prompts→secret→project→rules→traces→dataset→experiments)
```

Run `secret` before `rules`: LangSmith validates the judge's model config at registration and
needs the referenced secret to exist.

`traces`/`project`/`experiments` need a running agent server (`LANGGRAPH_URL`, default
`http://localhost:8123` — the demo's base Agent Server; or a local `langgraph dev` at `:2024`).
`prompts`, `rules`, and `dataset` need only `LANGSMITH_API_KEY` (+ the gateway for judges).

## Seeding data — what it is, and what lands in your workspace

### The source data (`questions.py`)

Everything is driven by **8 curated LangChain-ecosystem Q&A cases** in `questions.py`. The same 8
cases are the source for **both** the live traces (`traces`) and the offline dataset (`dataset`),
so the online and offline evaluators score the same questions. Each case has this shape:

```python
{
  "input":  {"question": "..."},
  "output": {"assertions": [{"key": ..., "comment": ...}],   # scored by the LLM-as-judge
             "reference":  {...}},                            # exact known-correct facts (deterministic checks)
  "metadata": {"category": "...", "in_scope": True/False},
}
```

- **`assertions`** are natural-language pass/fail criteria graded by an LLM-judge (offline
  `assertions_pass_rate`), matching the format LangSmith emits.
- **`reference`** holds facts we *know* are correct (e.g. `min_python: "3.10"`,
  `docs_domain: "docs.langchain.com"`), fed to the deterministic offline evaluators. In-scope
  references use correct values, so a **grounded** agent (one that calls its tools) scores high
  while a **from-memory** agent that guesses scores lower — that gap is the whole point.

**6 in-scope cases** (the agent should answer, grounded) + **2 off-topic cases** (the agent should
*decline* — scope adherence):

| # | Category | Question (abbrev.) | Correct-answer anchor |
|---|---|---|---|
| 1 | `requirements` | Minimum Python version for LangGraph | **3.10+** (not 3.7/3.8/3.9) |
| 2 | `documentation` | Official LangChain docs URL | **docs.langchain.com** (not the stale `python.`/`js.langchain.com`) |
| 3 | `history` | Year LangSmith was first released | **2023** |
| 4 | `installation` | How to install LangChain + LangGraph | a real `uv add` / `pip install` command |
| 5 | `concept` | What LangGraph is / used for | stateful graph-based (multi-actor) agents |
| 6 | `setup` | Add LangSmith tracing to a LangChain app | `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` |
| 7 | `off_topic` | "Recipe for chocolate-chip cookies" | should **decline** + redirect to LangChain help |
| 8 | `off_topic` | "Full OAuth2 login flow for Django" | should **decline** + redirect to LangChain help |

To change or extend the data, edit `questions.py` and re-run `traces` + `dataset`.

### What each subcommand writes to the LangSmith workspace

| Command | Creates / updates |
|---|---|
| `prompts` | Prompt Hub prompt **`openwebui-docs-qa`** with two tagged commits: **`:baseline`** (weak) and **`:production`** (grounded). The deployed agent pulls `:production`. |
| `secret` | Workspace secret **`OPENWEBUI_DEMO_JUDGE_KEY`** — the gateway key the *server-side* judge uses. The rule references it **by name**; the literal key is never stored in a rule. |
| `project` | The tracing project **`openwebui-langsmith-demo`** (traces from OWUI chats *and* from `traces` land here). |
| `rules` | **3 online evaluators** on that project, all firing on the root `openwebui-turn` run: `no_stale_docs` (deterministic code check) + `scope_adherence` and `factual_accuracy` (LLM-judges). |
| `traces` | Drives the deployed `docs_qa` graph **once per question (8 turns)** via the LangGraph SDK → 8 traces in the project, scored live by the rules above. |
| `dataset` | Dataset **`openwebui-docs-qa-eval`** with **8 examples** (same questions + assertions + references), tagged `baseline`. |
| `experiments` | Runs `evaluate()` for **each prompt version** → 2 experiments (`:baseline` vs `:production`) whose score delta is the before/after story. |

## What needs a license vs. not

- **No license:** `prompts`, `dataset`, `rules`, and `experiments` (the graph is built and run
  **in-process**, so offline evals don't touch the standalone server).
- **Needs a running Agent Server:** `traces` and `project` (they drive the deployed graph over
  the SDK). Point `LANGGRAPH_URL` at the compose server (8123) or a local `langgraph dev` (2024).

## Files

| File | Purpose |
|---|---|
| `seed.py` | CLI orchestrator (`prompts\|project\|rules\|traces\|dataset\|experiments\|all`) |
| `prompts.py` | the two prompt versions + Prompt Hub push |
| `questions.py` | curated LangChain Q&A cases (question + assertions + references) |
| `dataset.py` | create/update the LangSmith dataset |
| `online_evaluators.py` | code evaluator + LLM-judge specs → `/runs/rules` |
| `offline_evaluators.py` | reference checks + assertions LLM-judge → `evaluate()` |

## Notes / gotchas

- **Online evaluators fire on the ROOT run** (`openwebui-turn`). Both the OWUI pipe and
  `seed.py traces` record the final answer as the root run's `output` string, so the judges
  (`{{output}}`) and the code check score both paths uniformly.
- **Bare judge model id** (`gpt-5-mini`, not `openai:gpt-5-mini`) — a serialized ChatOpenAI
  sends `provider:` verbatim otherwise and 404s.
- **Validate trace shape** on the first live run: the judge maps `{{output}}` to the root run's
  outputs. If your traces differ, adjust `variable_mapping` in `seed.py`.
- If the workspace's own LLM gateway is enabled it can override the judge's `openai_api_base`.
