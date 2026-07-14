"""LangSmith dataset management for the doc-Q&A evals demo.

Builds a versioned dataset from the curated cases in `questions.py`. Examples use the
`{input:{question}, output:{assertions:[...], reference:{...}}}` shape so the same
offline evaluators score every example uniformly (and so LangSmith Engine-proposed
examples would slot in alongside the seeds).
"""

import os

from questions import QUESTIONS

DATASET_NAME = os.environ.get("DOCS_QA_DATASET", "openwebui-docs-qa-eval")
_DESCRIPTION = (
    "OpenWebUI + LangSmith evals demo — LangChain-ecosystem doc Q&A. Examples: "
    "{input:{question}, output:{assertions:[{key,comment}], reference:{...}}}. Scored by "
    "an assertions LLM-judge plus deterministic reference checks (see seeding/offline_evaluators.py)."
)


def create_or_update_dataset(client) -> str:
    """Idempotently create-or-update the dataset with the curated examples. Returns the dataset id."""
    existing = list(client.list_datasets(dataset_name=DATASET_NAME))
    if existing:
        dataset = existing[0]
        print(f"  dataset '{DATASET_NAME}' exists ({dataset.id}); clearing + re-uploading examples")
        old = list(client.list_examples(dataset_id=dataset.id))
        if old:
            client.delete_examples(example_ids=[e.id for e in old])
    else:
        dataset = client.create_dataset(dataset_name=DATASET_NAME, description=_DESCRIPTION)
        print(f"  created dataset '{DATASET_NAME}' ({dataset.id})")

    client.create_examples(
        dataset_id=dataset.id,
        inputs=[c["input"] for c in QUESTIONS],
        outputs=[c["output"] for c in QUESTIONS],
        metadata=[c.get("metadata", {}) for c in QUESTIONS],
    )
    print(f"  uploaded {len(QUESTIONS)} examples")
    return str(dataset.id)
