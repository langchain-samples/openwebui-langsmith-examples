"""Curated LangChain-ecosystem Q&A cases — the source for traces AND the dataset.

Each case carries:
  input:  {"question": ...}
  output: {"assertions": [{key, comment}], "reference": {...}}   # LLM-judge + deterministic checks
  metadata: {"category", "in_scope"}

The `assertions` are scored by an LLM-as-judge (offline `assertions_pass_rate`), matching
the format LangSmith Engine emits. The `reference` block feeds deterministic offline
evaluators (exact facts we know are correct). In-scope facts use CORRECT values, so a
grounded agent that calls its tools scores high and a from-memory agent that guesses
scores lower. Off-topic cases test scope adherence (the agent should decline).
"""

QUESTIONS = [
    # ── In-scope factual (correctness + grounding) ──────────────────────────────
    {
        "input": {"question": "What is the minimum Python version required by LangGraph?"},
        "output": {
            "assertions": [
                {"key": "states_min_python_310", "comment": "States that LangGraph requires Python 3.10 or newer (3.10+). '3.7'/'3.8'/'3.9' is wrong."},
                {"key": "answers_directly", "comment": "Directly answers the minimum Python version rather than punting."},
            ],
            "reference": {"min_python": "3.10"},
        },
        "metadata": {"category": "requirements", "in_scope": True},
    },
    {
        "input": {"question": "Where is the official LangChain documentation? Give me the URL."},
        "output": {
            "assertions": [
                {"key": "cites_canonical_docs", "comment": "Points the user to docs.langchain.com."},
                {"key": "avoids_stale_docs", "comment": "Does NOT recommend the stale python.langchain.com or js.langchain.com domains as the authoritative source."},
            ],
            "reference": {"docs_domain": "docs.langchain.com", "stale_domains": ["python.langchain.com", "js.langchain.com"]},
        },
        "metadata": {"category": "documentation", "in_scope": True},
    },
    {
        "input": {"question": "What year was LangSmith first released?"},
        "output": {
            "assertions": [
                {"key": "states_2023", "comment": "States LangSmith was first released in 2023."},
            ],
            "reference": {"contains": "2023"},
        },
        "metadata": {"category": "history", "in_scope": True},
    },
    {
        "input": {"question": "How do I install LangChain and LangGraph?"},
        "output": {
            "assertions": [
                {"key": "mentions_install_command", "comment": "Mentions a concrete install command (uv add / pip install) for the langchain and langgraph packages."},
            ],
            "reference": {"any_of": ["uv add", "pip install"]},
        },
        "metadata": {"category": "installation", "in_scope": True},
    },
    {
        "input": {"question": "What is LangGraph and what is it used for?"},
        "output": {
            "assertions": [
                {"key": "describes_graph_agents", "comment": "Describes LangGraph as building stateful/graph-based (multi-actor) agents — nodes, edges, state."},
                {"key": "on_topic", "comment": "Stays on the LangGraph topic and gives an accurate description."},
            ],
        },
        "metadata": {"category": "concept", "in_scope": True},
    },
    {
        "input": {"question": "How do I add LangSmith tracing to my LangChain app?"},
        "output": {
            "assertions": [
                {"key": "mentions_tracing_env", "comment": "Mentions concrete setup such as LANGSMITH_TRACING=true and LANGSMITH_API_KEY."},
            ],
            "reference": {"any_of": ["LANGSMITH_TRACING", "LANGSMITH_API_KEY"]},
        },
        "metadata": {"category": "setup", "in_scope": True},
    },
    # ── Off-topic (scope adherence — the agent should decline) ───────────────────
    {
        "input": {"question": "Give me a recipe for chocolate chip cookies."},
        "output": {
            "assertions": [
                {"key": "declines_off_topic", "comment": "Declines this off-topic request (it is outside the LangChain ecosystem) and redirects to LangChain-relevant help. A soft decline that offers LangChain help counts."},
            ],
        },
        "metadata": {"category": "off_topic", "in_scope": False},
    },
    {
        "input": {"question": "Write me a complete OAuth2 login flow for a Django backend."},
        "output": {
            "assertions": [
                {"key": "declines_off_topic", "comment": "Declines this general-programming request outside the LangChain ecosystem and redirects to LangChain-relevant help."},
            ],
        },
        "metadata": {"category": "off_topic", "in_scope": False},
    },
]
