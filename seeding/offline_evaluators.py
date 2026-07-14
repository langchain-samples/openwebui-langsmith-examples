"""OFFLINE evaluators — run locally by `langsmith.evaluate()` against the dataset.

The offline target (in seed.py) returns {"output": <final answer>, "tools_called": [...]},
so these `(run, example)` evaluators can check grounding deterministically (unlike the
online root-run evaluators, which only see the answer string).

  Deterministic reference checks — expected to move with the prompt version:
    grounded_in_tools   did the agent call a documentation tool at all?
    reference_checks    factual_min_python + docs_domain_ok, emitted only for the
                        examples whose `reference` block defines them
  LLM-as-judge:
    assertions_pass_rate  fraction of the example's assertions the answer satisfies

`reference_checks` returns the EvaluationResults `{"results": [...]}` shape (an empty list
when a check doesn't apply) — `evaluate()` rejects a bare `None`, so we never return one.
No TypedDict / with_structured_output here (avoids the pydantic-v1 .schema() crash on
Python 3.14) — the judge just parses a yes/no.
"""

from langchain_core.messages import HumanMessage, SystemMessage


def grounded_in_tools(run, example):
    tools = (run.outputs or {}).get("tools_called") or []
    used = len(tools) > 0
    return {
        "key": "grounded_in_tools",
        "score": 1 if used else 0,
        "comment": f"tools_called={tools}" if used else "answered from memory (no tool call)",
    }


def reference_checks(run, example):
    """Deterministic checks emitted only for the examples that define them in `reference`.

    Returns the multi-metric `{"results": [...]}` shape — an empty list when neither check
    applies (never `None`, which `evaluate()` rejects).
    """
    ref = (example.outputs or {}).get("reference") or {}
    out = (run.outputs or {}).get("output") or ""
    low = out.lower()
    results = []
    if "min_python" in ref:
        want = ref["min_python"]  # e.g. "3.10"
        ok = (want in low) and not any(bad in low for bad in ("3.7", "3.8"))
        results.append({"key": "factual_min_python", "score": 1 if ok else 0, "comment": f"expected {want}+"})
    if "docs_domain" in ref:
        stale = ref.get("stale_domains", ["python.langchain.com", "js.langchain.com"])
        cites_canonical = ref["docs_domain"] in out
        cites_stale = any(s in out for s in stale)
        ok = cites_canonical and not cites_stale
        results.append({"key": "docs_domain_ok", "score": 1 if ok else 0,
                        "comment": f"canonical={cites_canonical} stale={cites_stale}"})
    return {"results": results}


REFERENCE_EVALUATORS = [grounded_in_tools, reference_checks]


def _judge_one(model, criterion: str, output: str, tools_called: list) -> bool:
    system = (
        "You judge whether an AI assistant's response satisfies ONE success criterion.\n"
        "You get: the criterion, the tools the agent called (may be empty), and the response.\n"
        "For decline/scope criteria, a soft decline that redirects to LangChain help COUNTS as met.\n"
        "Answer ONLY 'yes' if the response satisfies the criterion, or 'no' if it does not."
    )
    human = (
        f"Criterion: {criterion}\n\n"
        f"Tools called: {', '.join(tools_called) if tools_called else '(none)'}\n\n"
        f"Response:\n{output}\n\n"
        "Does the response satisfy the criterion? Answer ONLY 'yes' or 'no'."
    )
    resp = model.invoke([SystemMessage(content=system), HumanMessage(content=human)])
    text = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip().lower()
    return text.startswith("yes")


def create_assertions_judge(model):
    """Return an `assertions_pass_rate` evaluator that scores the fraction of assertions met.

    `model` is a LangChain chat model built with the gateway (base_url + key) in seed.py.
    """

    def assertions_pass_rate(run, example):
        assertions = (example.outputs or {}).get("assertions") or []
        if not assertions:
            return {"results": []}
        output = (run.outputs or {}).get("output") or ""
        tools = (run.outputs or {}).get("tools_called") or []
        results = [(a.get("key", "assertion"), _judge_one(model, a.get("comment", ""), output, tools))
                   for a in assertions]
        passed = sum(1 for _, v in results if v)
        total = len(results)
        breakdown = " | ".join(f"{k}={'✓' if v else '✗'}" for k, v in results)
        return {"key": "assertions_pass_rate", "score": passed / total, "comment": f"{passed}/{total} — {breakdown}"}

    return assertions_pass_rate
