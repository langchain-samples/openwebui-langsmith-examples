"""Seed a LangSmith workspace to teach the four evals concepts on the doc-Q&A LangGraph agent.

Subcommands (run from `seeding/`):
    python seed.py prompts       # push both system-prompt versions to Prompt Hub (:baseline, :prod)
    python seed.py project       # create the LangSmith project (send one trace)
    python seed.py rules         # register ONLINE evaluators (code + LLM-judge) on the project
    python seed.py traces        # drive the deployed agent via the LangGraph SDK to populate traces
    python seed.py dataset       # build the eval dataset from curated Q&A + tag 'baseline'
    python seed.py experiments   # offline evals: evaluate() each prompt version -> before/after
    python seed.py all           # prompts -> project -> rules -> traces -> dataset -> experiments

Flags: rules supports --dry-run, --replace, --sampling-rate; experiments supports --models,
--prompt-versions, --concurrency; traces/dataset support --limit/--name.

Config comes from the demo's .env (../.env). See README.md.
"""

import argparse
import inspect
import json
import os
import re
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                  # sibling modules (prompts, questions, ...)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "agent")))  # docs_agent.build_graph

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(HERE, "..", ".env"))          # demo .env (real keys)
    load_dotenv(os.path.join(HERE, ".env"), override=True)  # optional seeding overrides
except Exception:
    pass

# Tracing must be on so ls.trace() posts the root run; project pins where runs land.
os.environ.setdefault("LANGSMITH_TRACING", "true")
PROJECT = os.environ.setdefault("LANGSMITH_PROJECT", "openwebui-langsmith-demo")
LANGGRAPH_URL = os.environ.get("LANGGRAPH_URL", "http://localhost:8123")
GRAPH_NAME = os.environ.get("DOCS_AGENT_GRAPH_NAME", "docs_qa")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
MODEL = os.environ.get("MODEL", "openai:gpt-5-mini")
WORKSPACE_ID = os.environ.get("LANGSMITH_WORKSPACE_ID", "").strip()

import prompts as prompts_mod
import questions as questions_mod
import online_evaluators as online
import offline_evaluators as offline
from dataset import DATASET_NAME, create_or_update_dataset

ROOT_FILTER = "eq(is_root, true)"  # online evaluators score root (openwebui-turn) runs only


# ── clients ─────────────────────────────────────────────────────────────────────

def _ls_client():
    if not os.environ.get("LANGSMITH_API_KEY"):
        raise SystemExit("LANGSMITH_API_KEY not set (put it in ../.env)")
    from langsmith import Client

    return Client()


def _lg_headers(rt):
    return rt.to_headers()


# ── driving the agent (traces) ────────────────────────────────────────────────

def _final_text_from_dicts(state: dict) -> str:
    """Extract the last assistant message text from a runs.wait() result (messages are dicts)."""
    for m in reversed((state or {}).get("messages") or []):
        if not isinstance(m, dict):
            continue
        if m.get("type") == "ai" or m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                return c
            if isinstance(c, list):
                txt = "".join(b.get("text", "") for b in c if isinstance(b, dict))
                if txt.strip():
                    return txt
    return ""


def _drive_one(question: str, *, metadata=None):
    """Drive ONE turn through the deployed agent via the LangGraph SDK, wrapped in the same
    `openwebui-turn` root run the OWUI pipe opens — so seeded and chat traces score identically."""
    import langsmith as ls
    from langgraph_sdk import get_sync_client

    inputs = {"messages": [{"role": "user", "content": question}]}
    with ls.trace(name="openwebui-turn", inputs=inputs,
                  metadata={"source": "seed", **(metadata or {})}) as rt:
        client = get_sync_client(url=LANGGRAPH_URL, headers=_lg_headers(rt))  # nest under this run
        state = client.runs.wait(None, GRAPH_NAME, input=inputs)
        answer = _final_text_from_dicts(state)
        rt.end(outputs={"output": answer})
    return answer


def cmd_project(args):
    print(f"[project] ensuring '{PROJECT}' exists (sending one trace via {LANGGRAPH_URL})...")
    ans = _drive_one("What is LangGraph?", metadata={"phase": "project-bootstrap"})
    print(f"  ok — sample answer: {ans[:90]!r}")


def cmd_traces(args):
    cases = questions_mod.QUESTIONS[: args.limit] if args.limit else questions_mod.QUESTIONS
    print(f"[traces] driving {len(cases)} turns through '{GRAPH_NAME}' at {LANGGRAPH_URL}...")
    for i, c in enumerate(cases, 1):
        q = c["input"]["question"]
        print(f"  [{i}/{len(cases)}] {q[:70]}")
        try:
            ans = _drive_one(q, metadata={"category": c["metadata"].get("category")})
            print(f"       -> {ans[:80].replace(chr(10), ' ')}")
        except Exception as e:  # noqa: BLE001
            print(f"       ERROR: {e}")
    print("  done — traces are scored by the online evaluators as they arrive.")


# ── online evaluators (POST /runs/rules) ────────────────────────────────────────

def _project_id(client, name: str) -> str:
    for p in client.list_projects():
        if p.name == name:
            return str(p.id)
    raise SystemExit(f"project '{name}' not found — run `project` or `traces` first")


def _perform_eval_source(fn) -> str:
    """Source of a code-evaluator function, renamed to `perform_eval` (single-fn upload)."""
    src = inspect.getsource(fn)
    return re.sub(r"def\s+\w+\s*\(", "def perform_eval(", src, count=1)


def _judge_model_json() -> dict:
    """Serialized ChatOpenAI for the SERVER-SIDE online judge.

    Base URL is embedded (a URL, not a secret). The API key is a workspace-secret REFERENCE by
    name — never the literal key, since this config is stored in LangSmith. Model id is bare.
    """
    model = os.environ.get("LANGSMITH_JUDGE_MODEL", MODEL)
    if model.startswith("openai:"):
        model = model.split(":", 1)[1]  # bare id — serialized ChatOpenAI 404s on a "provider:" prefix
    secret_name = os.environ.get("LANGSMITH_JUDGE_API_KEY_SECRET", "OPENWEBUI_DEMO_JUDGE_KEY")
    kwargs = {
        "model": model,
        # workspace-secret ref (resolved server-side); the literal key is never sent
        "openai_api_key": {"id": [secret_name], "lc": 1, "type": "secret"},
    }
    if OPENAI_BASE_URL:
        kwargs["openai_api_base"] = OPENAI_BASE_URL
    return {"lc": 1, "type": "constructor",
            "id": ["langchain", "chat_models", "openai", "ChatOpenAI"], "kwargs": kwargs}


def _code_rule_payload(fn, project_id, rate):
    return {
        "display_name": fn.__name__,
        "session_id": project_id,
        "sampling_rate": rate,
        "filter": ROOT_FILTER,
        "is_enabled": True,
        "code_evaluators": [{"code": _perform_eval_source(fn), "language": "python"}],
    }


def _judge_rule_payload(judge, project_id, rate, model_json):
    key = judge["feedback_key"]
    return {
        "display_name": key,
        "session_id": project_id,
        "sampling_rate": rate,
        "filter": ROOT_FILTER,
        "is_enabled": True,
        "evaluators": [{"structured": {
            "prompt": [["system", judge["system_prompt"]], ["human", "Agent response: {{output}}"]],
            "template_format": "mustache",
            "variable_mapping": {"output": "output"},
            "model": model_json,
            "schema": {
                "title": "score_run",
                "type": "object",
                "properties": {key: {"type": "integer", "minimum": 0, "maximum": 1,
                                     "description": "1 = pass, 0 = fail"}},
                "required": [key],
            },
        }}],
    }


def _headers():
    h = {"Content-Type": "application/json"}
    if WORKSPACE_ID:  # only needed if the key's default workspace differs from the target
        h["X-Tenant-Id"] = WORKSPACE_ID
    return h


def cmd_rules(args):
    if args.dry_run:
        print("[rules] --dry-run — payloads that WOULD be POSTed to /runs/rules:\n")
        for fn in online.CODE_EVALUATORS:
            print(json.dumps(_code_rule_payload(fn, "<project_id>", args.sampling_rate), indent=2)[:1200])
            print()
        mj = _judge_model_json()
        for judge in online.LLM_JUDGES:
            p = _judge_rule_payload(judge, "<project_id>", args.sampling_rate, mj)
            print(json.dumps(p, indent=2)[:1400])
            print()
        print("(dry-run: the judge key is a workspace-secret reference, never the literal key)")
        return

    client = _ls_client()
    project_id = _project_id(client, PROJECT)
    our_names = {fn.__name__ for fn in online.CODE_EVALUATORS} | {j["feedback_key"] for j in online.LLM_JUDGES}

    if args.replace:
        resp = client.request_with_retries("GET", f"/runs/rules?session_id={project_id}")
        if resp.status_code == 200:
            for rule in resp.json():
                if rule.get("display_name") in our_names:
                    client.request_with_retries("DELETE", f"/runs/rules/{rule['id']}")
                    print(f"  deleted existing rule {rule.get('display_name')}")

    model_json = _judge_model_json()
    rules = ([_code_rule_payload(fn, project_id, args.sampling_rate) for fn in online.CODE_EVALUATORS]
             + [_judge_rule_payload(j, project_id, args.sampling_rate, model_json) for j in online.LLM_JUDGES])
    print(f"[rules] registering {len(rules)} online evaluators on '{PROJECT}' (sampling {args.sampling_rate})...")
    for p in rules:
        # Register each rule independently — a judge that fails workspace-secret validation must
        # not prevent the code evaluators (which need no secret) from registering.
        try:
            resp = client.request_with_retries("POST", "/runs/rules", data=json.dumps(p), headers=_headers())
            ok = getattr(resp, "status_code", 0) in (200, 201)
            print(f"  {'✅' if ok else '❌'} {p['display_name']}" + ("" if ok else f": {resp.status_code} {resp.text[:200]}"))
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            hint = ""
            if "api_key" in msg or "secret" in msg.lower():
                hint = (f"  → store the gateway key as workspace secret "
                        f"'{os.environ.get('LANGSMITH_JUDGE_API_KEY_SECRET', 'OPENWEBUI_DEMO_JUDGE_KEY')}' "
                        f"(LangSmith → Settings → Secrets), then re-run. See README.")
            print(f"  ❌ {p['display_name']}: {msg[:180]}")
            if hint:
                print(hint)


# ── dataset ──────────────────────────────────────────────────────────────────────

def cmd_dataset(args):
    client = _ls_client()
    print(f"[dataset] building '{DATASET_NAME}'...")
    create_or_update_dataset(client)
    client.update_dataset_tag(dataset_name=DATASET_NAME, as_of=datetime.now(timezone.utc), tag="baseline")
    print("  tagged version 'baseline'.")


# ── experiments (offline evals) ──────────────────────────────────────────────────

def _agent_model(model_id):
    from langchain.chat_models import init_chat_model

    kwargs = {}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    if OPENAI_API_KEY:
        kwargs["api_key"] = OPENAI_API_KEY
    return init_chat_model(model_id, **kwargs)


def _make_target(graph):
    from langchain_core.messages import AIMessage, ToolMessage

    def target(inputs: dict) -> dict:
        q = inputs.get("question") or ""
        state = graph.invoke({"messages": [{"role": "user", "content": q}]})
        msgs = state["messages"]
        output = next((m.content for m in reversed(msgs)
                       if isinstance(m, AIMessage) and isinstance(m.content, str) and m.content.strip()), "")
        tools = [m.name for m in msgs if isinstance(m, ToolMessage)]
        return {"output": output, "tools_called": tools}

    return target


def cmd_experiments(args):
    from langsmith import evaluate

    from docs_agent import build_graph  # sibling agent package (sys.path set above)

    client = _ls_client()
    versions = args.prompt_versions.split(",") if args.prompt_versions else ["baseline", "production"]
    models = args.models.split(",") if args.models else [MODEL]
    judge_model = _agent_model(os.environ.get("OFFLINE_JUDGE_MODEL", MODEL))
    assertions_judge = offline.create_assertions_judge(judge_model)
    evaluators = offline.REFERENCE_EVALUATORS + [assertions_judge]

    print(f"[experiments] versions={versions} models={models} dataset='{DATASET_NAME}'")
    for tag in versions:
        template = client.pull_prompt(f"{prompts_mod.PROMPT_NAME}:{tag}")
        for model_id in models:
            label = model_id.split(":")[-1]
            graph = build_graph(_agent_model(model_id), template)
            prefix = f"docs-qa-{tag}-{label}"
            print(f"  → prompt :{tag}  model {model_id}  experiment '{prefix}-...'")
            evaluate(
                _make_target(graph),
                data=DATASET_NAME,
                evaluators=evaluators,
                experiment_prefix=prefix,
                max_concurrency=args.concurrency,
                metadata={"prompt_version": tag, "model": model_id},
            )
    print("  done — compare :baseline vs :prod in the Experiments view.")


# ── prompts ──────────────────────────────────────────────────────────────────────

def cmd_prompts(args):
    if args.dry_run:
        prompts_mod.push_all(None, dry_run=True)
        return
    client = _ls_client()
    print("[prompts] pushing prompt versions to Prompt Hub...")
    prompts_mod.push_all(client)


def cmd_secret(args):
    """Store the gateway key as the workspace secret the SERVER-SIDE online judge references.

    This is what lets the online LLM-judges run: the rule payload references the key by this
    name, and LangSmith resolves it from the workspace secret store (the literal key is never
    in the rule). Keeps the demo fully SDK-driven — no manual UI step.
    """
    name = os.environ.get("LANGSMITH_JUDGE_API_KEY_SECRET", "OPENWEBUI_DEMO_JUDGE_KEY")
    if name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        raise SystemExit(f"refusing reserved secret name '{name}' — the workspace LLM proxy hijacks it")
    if not OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY not set in ../.env — nothing to store")
    client = _ls_client()
    try:
        client.request_with_retries("POST", "/workspaces/current/secrets",
                                    json=[{"key": name, "value": OPENAI_API_KEY}])
        print(f"  ✅ stored workspace secret '{name}' for the online judge (value not shown)")
    except Exception as e:  # noqa: BLE001
        print(f"  ❌ could not store secret '{name}': {str(e)[:200]}")


def cmd_all(args):
    cmd_prompts(args)
    cmd_secret(args)
    cmd_project(args)
    cmd_rules(args)
    cmd_traces(args)
    cmd_dataset(args)
    cmd_experiments(args)
    print("\n[all] done.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("prompts"); sp.set_defaults(func=cmd_prompts)
    sp.add_argument("--dry-run", action="store_true")

    sub.add_parser("project").set_defaults(func=cmd_project)
    sub.add_parser("secret").set_defaults(func=cmd_secret)

    st = sub.add_parser("traces"); st.set_defaults(func=cmd_traces)
    st.add_argument("--limit", type=int, default=0)

    sr = sub.add_parser("rules"); sr.set_defaults(func=cmd_rules)
    sr.add_argument("--dry-run", action="store_true")
    sr.add_argument("--replace", action="store_true")
    sr.add_argument("--sampling-rate", type=float, default=1.0)

    sd = sub.add_parser("dataset"); sd.set_defaults(func=cmd_dataset)
    sd.add_argument("--name", default=None)

    se = sub.add_parser("experiments"); se.set_defaults(func=cmd_experiments)
    se.add_argument("--models", default=None, help="comma-separated model ids (default: MODEL)")
    se.add_argument("--prompt-versions", default=None, help="comma-separated tags (default: baseline,prod)")
    se.add_argument("--concurrency", type=int, default=4)

    sa = sub.add_parser("all"); sa.set_defaults(func=cmd_all)
    sa.add_argument("--dry-run", action="store_true")
    sa.add_argument("--replace", action="store_true")
    sa.add_argument("--sampling-rate", type=float, default=1.0)
    sa.add_argument("--limit", type=int, default=0)
    sa.add_argument("--models", default=None)
    sa.add_argument("--prompt-versions", default=None)
    sa.add_argument("--concurrency", type=int, default=4)
    sa.add_argument("--name", default=None)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
