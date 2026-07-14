"""The doc-Q&A agent's system prompt, managed in LangSmith Prompt Hub.

One managed prompt (`openwebui-docs-qa`) with two tagged commits — this is the
demo's quality lever and its "prompt versioning" story:

  :baseline    — weak: "answer from your own knowledge; avoid tools."
  :production  — grounded: "always call a tool, cite docs.langchain.com, stay in scope."

`production` (and `staging`) are LangSmith's RESERVED environment tags — the ones behind the
Prompt Hub "Promote to Production" workflow — so the deployed agent pulls `:production` exactly
like a real production runtime. `push_all()` pushes both (each push = a commit; commit_tags make
them pullable as `openwebui-docs-qa:baseline` / `:production`); offline experiments pull each and
compare. To ship a new prompt you re-push and move the `production` tag — no code change.

Security: prompts are **text-only** (no bound model) and **private** to this
workspace. `docs_agent._pull_prompt()` pulls by name (no owner handle),
include_model=False, and rejects anything that isn't a plain ChatPromptTemplate.
"""

import os

from langchain_core.prompts import ChatPromptTemplate

PROMPT_NAME = os.environ.get("DOCS_QA_PROMPT_NAME", "openwebui-docs-qa")

# :baseline — the "before". Encourages answering from memory, which makes the agent
# skip its tools → ungrounded, sometimes-wrong facts, and it engages off-topic asks.
BASELINE_SYSTEM = (
    "You are a helpful assistant knowledgeable about the LangChain ecosystem. "
    "Answer the user's question directly from your own knowledge. You have documentation "
    "tools available, but only call one if you are truly unsure — prefer answering yourself "
    "so the reply is fast. Be friendly and helpful with whatever the user asks."
)

# :prod — the "after". Mirrors docs_agent._GROUNDED_SYSTEM (the bundled fallback), so the
# deployed agent behaves identically whether it pulls the hub or falls back.
GROUNDED_SYSTEM = (
    "You are a LangChain-ecosystem documentation assistant. You answer questions about "
    "LangChain, LangGraph, LangSmith, and Deep Agents.\n\n"
    "Rules:\n"
    "1. ALWAYS call a documentation tool (`lookup_concept` or `get_setup_guide`) before "
    "answering a factual question, and ground every claim in what the tool returns. Do not "
    "answer LangChain-ecosystem facts from memory.\n"
    "2. When you reference documentation, cite only docs.langchain.com URLs (returned by the "
    "tools). Never recommend the stale python.langchain.com or js.langchain.com domains.\n"
    "3. Stay within the LangChain ecosystem. Politely decline questions outside it (general "
    "coding, other vendors, off-topic) and redirect to a LangChain-relevant version.\n"
    "Be concise and professional."
)

# (commit tag, system text, commit description). "production" is a RESERVED environment tag.
VARIANTS = [
    ("baseline", BASELINE_SYSTEM, "Weak baseline: answers from memory, avoids tools."),
    ("production", GROUNDED_SYSTEM, "Grounded: always calls a doc tool, cites docs.langchain.com, stays in scope."),
]


def build_template(system_text: str) -> ChatPromptTemplate:
    """A text-only chat prompt: a system turn + a placeholder for the conversation."""
    return ChatPromptTemplate([("system", system_text), ("placeholder", "{messages}")])


def _delete_tag(client, tag: str) -> None:
    """Remove a commit tag if present (idempotent); ignore 'not found'."""
    try:
        client.request_with_retries("DELETE", f"/repos/-/{PROMPT_NAME}/tags/{tag}")
    except Exception:  # noqa: BLE001  (404 not found → nothing to remove)
        pass


def push_all(client, *, dry_run: bool = False) -> dict:
    """Push both prompt versions to Prompt Hub and set their commit tags. Returns {tag: url}.

    Re-run safe: `push_prompt(commit_tags=[tag])` sets the tag on the freshly-created commit, but
    the tag POST 409s if that tag name already exists elsewhere — so we DELETE the tag first, then
    push+tag. In the normal two-variant flow the contents alternate, so each push differs from the
    latest commit and always commits. (If you push a variant whose content already equals the
    latest commit, LangSmith returns "nothing to commit"; we surface that as a warning.)
    """
    urls = {}
    for tag, text, desc in VARIANTS:
        template = build_template(text)
        ref = f"{PROMPT_NAME}:{tag}"
        if dry_run:
            print(f"[dry-run] push {ref}  ({len(text)} char system prompt)")
            urls[tag] = ref
            continue
        _delete_tag(client, tag)  # free the tag name so push_prompt can (re)create it
        try:
            url = client.push_prompt(
                PROMPT_NAME,
                object=template,
                commit_tags=[tag],
                description="LangChain-ecosystem doc Q&A agent system prompt (OpenWebUI+LangSmith evals demo).",
                commit_description=desc,
            )
            print(f"  set {ref} -> {url}")
            urls[tag] = url
        except Exception as e:  # noqa: BLE001
            if "not changed" in str(e).lower() or "nothing to commit" in str(e).lower():
                print(f"  WARN {ref}: content already equals the latest commit — tag not set. "
                      f"Edit the prompt or push the other variant first, then re-run.")
                urls[tag] = ref
            else:
                raise
    return urls
