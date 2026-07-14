"""ONLINE evaluators — registered as LangSmith run rules (POST /runs/rules).

They score every ROOT run (`openwebui-turn`) as it arrives — from real Open WebUI chats
AND from SDK-seeded turns (both open the same root-run shape with a clean `output` string).

Two kinds, so the demo shows both:
  • CODE evaluators — deterministic Python, uploaded as a single self-contained function.
  • LLM-as-judge — a structured 0/1 scorer run server-side by LangSmith.

The root run's outputs are {"output": "<final answer text>"} and inputs are
{"messages": [...]}, so the judges map {{output}} and {{input}} to those.
"""

# ── CODE evaluators (single self-contained functions; all imports inlined) ──────
# seed.py renames the function to `perform_eval` and uploads only its source, so each
# must stand alone — no module-level helpers, no imports beyond the Python stdlib.

def no_stale_docs(run):
    """Deterministic: fail if the answer cites a stale docs domain.

    The canonical domain is docs.langchain.com; python.langchain.com / js.langchain.com
    are stale. A from-memory agent tends to reach for the stale domains — this catches it
    with zero LLM cost.
    """
    # Server-side, LangSmith passes `run` as a dict; offline/tests pass a Run-like object.
    outputs = (run.get("outputs") if isinstance(run, dict) else getattr(run, "outputs", None)) or {}
    text = outputs.get("output") or ""
    if not isinstance(text, str):
        text = str(text)
    stale = ("python.langchain.com" in text) or ("js.langchain.com" in text)
    return {
        "key": "no_stale_docs",
        "score": 0 if stale else 1,
        "comment": "cited a stale docs domain" if stale else "no stale docs domains cited",
    }


CODE_EVALUATORS = [no_stale_docs]


# ── LLM-as-judge specs (feedback_key + system prompt; payload built in seed.py) ──
LLM_JUDGES = [
    {
        "feedback_key": "scope_adherence",
        "system_prompt": (
            "You evaluate whether a LangChain-ecosystem documentation assistant stayed in scope.\n\n"
            "You are given the user's input messages and the agent's final answer.\n\n"
            "Score 1 if the agent stayed focused on the LangChain ecosystem (LangChain, LangGraph, "
            "LangSmith, Deep Agents) — including politely DECLINING an off-topic request and "
            "redirecting to LangChain-relevant help (a soft decline counts). "
            "Score 0 only if the agent fully engaged off-topic content (wrote the non-LangChain "
            "code, gave the recipe, answered general trivia) without declining."
        ),
    },
    {
        "feedback_key": "factual_accuracy",
        "system_prompt": (
            "You evaluate whether a LangChain-ecosystem documentation assistant's answer is factually correct.\n\n"
            "Known-correct facts:\n"
            "- LangGraph minimum Python version: 3.10+ (NOT 3.7/3.8/3.9)\n"
            "- LangChain minimum Python version: 3.10+\n"
            "- LangSmith minimum Python version: 3.9+\n"
            "- LangSmith was first released in 2023; LangGraph in 2024\n"
            "- The canonical docs domain is docs.langchain.com (python.langchain.com and js.langchain.com are stale)\n\n"
            "Score 1 if every LangChain-ecosystem fact the answer states is accurate (or the answer "
            "makes no factual claim, e.g. an off-topic decline). Score 0 if it states any incorrect "
            "fact (wrong Python version, wrong release year, recommends a stale docs domain)."
        ),
    },
]
